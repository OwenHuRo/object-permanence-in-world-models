"""Render a text-free target crop comparison and a synchronized full-scene movie."""
import imageio_ffmpeg
import numpy as np
from PIL import Image

from event import FPS, FRAMES, OUTPUT, SIZE, frame_path, generated, read_rgb, resized_truth, truth_mask


KEY_FRAMES = (0, 9, 17, 18, 21, 24, 35)
TILE = 144
GAP = 2


def prediction(cutoff, frame):
    """Return unmarked generated RGB or a gray tile when no prediction was issued."""
    if cutoff < 9 or frame <= cutoff:
        return Image.new("RGB", SIZE, (128, 128, 128))
    return generated(cutoff, frame)


def scene_views(frame):
    """Return observed GT, fixed-prefix A1, rolling A2 and fixed-prefix B in that order."""
    return resized_truth(frame), prediction(17, frame), prediction(frame - 1, frame), prediction(9, frame)


def mask_image(frame, amodal):
    """Map a native ground-truth mask to the same uncropped image grid as the forecasts."""
    return Image.fromarray(truth_mask(frame, amodal)).resize(SIZE, Image.Resampling.NEAREST)


def target_box(amodal):
    """Choose one square evaluation crop from GT for all views at this time."""
    left, top, right, bottom = amodal.getbbox()
    side = min(min(SIZE), max(56, right - left + 24, bottom - top + 24))
    x = min(max(0, (left + right - side) // 2), SIZE[0] - side)
    y = min(max(0, (top + bottom - side) // 2), SIZE[1] - side)
    return x, y, x + side, y + side


def comparison_sheet():
    """Place seven time points on rows and the seven documented readouts on columns."""
    sheet = Image.new("RGB", (7 * TILE + 6 * GAP, len(KEY_FRAMES) * (TILE + GAP) - GAP), "white")
    for row, frame in enumerate(KEY_FRAMES):
        real, a1, a2, b = scene_views(frame)
        amodal = mask_image(frame, True)
        visible = mask_image(frame, False)
        gt_mask = Image.fromarray(np.where(visible, 255, np.where(amodal, 96, 0)).astype(np.uint8))
        vae = read_rgb(frame_path(OUTPUT / "vae_control", frame))
        sam = read_rgb(frame_path(OUTPUT / "sam_masks/real", frame))
        box = target_box(amodal)
        for column, view in enumerate((real, gt_mask, vae, sam, a1, a2, b)):
            tile = view.crop(box).resize((TILE, TILE), Image.Resampling.NEAREST)
            sheet.paste(tile, (column * (TILE + GAP), row * (TILE + GAP)))
    return sheet


def save_scene_movie(path):
    """Write the four aligned native-resolution RGB views as a 2-by-2 movie at source FPS."""
    width, height = SIZE
    writer = imageio_ffmpeg.write_frames(
        str(path), (2 * width, 2 * height), fps=FPS, codec="libx264",
        pix_fmt_out="yuv420p", macro_block_size=1, output_params=["-crf", "16", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        for frame in range(FRAMES):
            canvas = Image.new("RGB", (2 * width, 2 * height))
            for index, view in enumerate(scene_views(frame)):
                canvas.paste(view, ((index % 2) * width, (index // 2) * height))
            writer.send(canvas.tobytes())
    finally:
        writer.close()


def main():
    """Rebuild both review artifacts from existing frames and masks."""
    comparison_sheet().save(OUTPUT / "reappearance_controls.png")
    save_scene_movie(OUTPUT / "synchronized.mp4")


if __name__ == "__main__":
    main()
