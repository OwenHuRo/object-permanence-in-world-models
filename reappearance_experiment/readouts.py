"""Run the GT-only codec control and the first-frame-prompted SAM 2.1 readout."""
import argparse
import gc

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan
from PIL import Image
from transformers import Sam2VideoModel, Sam2VideoProcessor

from event import FRAMES, MODEL_FRAMES, OBJECT, OUTPUT, SAM, SIZE, WEIGHTS, frame_path, generated, resized_truth, truth_mask, write_json


def stream(cutoff=None, stop=FRAMES):
    """Assemble an evaluation clip with a real prefix followed by this rollout's predictions."""
    return [resized_truth(i) if cutoff is None or i <= cutoff else generated(cutoff, i) for i in range(stop)]


def track(processor, model, images, destination, keep):
    """Propagate only the real frame-zero query forward and save binary visible masks."""
    destination.mkdir(parents=True, exist_ok=True)
    query = Image.fromarray(truth_mask(0)).resize(SIZE, Image.Resampling.NEAREST)
    session = processor.init_video_session(
        video=np.stack(images), inference_device="cuda", processing_device="cpu",
        video_storage_device="cpu", dtype=torch.float32,
    )
    processor.add_inputs_to_inference_session(
        inference_session=session, frame_idx=0, obj_ids=OBJECT, input_masks=np.array(query, dtype=bool)
    )
    saved = []
    for output in model.propagate_in_video_iterator(inference_session=session, start_frame_idx=0):
        index = output.frame_idx
        if index in keep:
            logits = F.interpolate(output.pred_masks.float(), size=SIZE[::-1], mode="bilinear", align_corners=False)
            mask = (logits[0, 0] > 0).to(torch.uint8).cpu().numpy() * 255
            Image.fromarray(mask).save(frame_path(destination, index))
            saved.append(index)
    if saved != list(keep):
        raise ValueError(f"Missing SAM frame(s): saved {saved}, expected {list(keep)}")


def track_videos(controls):
    """Track the real clip or each generated clip with its own true observation history."""
    processor = Sam2VideoProcessor.from_pretrained(SAM, local_files_only=True)
    model = Sam2VideoModel.from_pretrained(SAM, local_files_only=True).eval().to("cuda")
    folder = OUTPUT / "sam_masks"
    if controls:
        track(processor, model, stream(), folder / "real", range(FRAMES))
        return
    for cutoff, name in [(9, "b_after_09"), (17, "a_after_17")]:
        track(processor, model, stream(cutoff), folder / name, range(FRAMES))
    for frame in range(10, FRAMES):
        if frame in (10, 18):
            anchor = "b_after_09" if frame == 10 else "a_after_17"
            folder.joinpath("rolling").mkdir(exist_ok=True)
            frame_path(folder / "rolling", frame).write_bytes(frame_path(folder / anchor, frame).read_bytes())
        else:
            track(processor, model, stream(frame - 1, frame + 1), folder / "rolling", [frame])
    write_json(folder / "readout.json", {
        "checkpoint": "facebook/sam2.1-hiera-small", "transformers_model": type(model).__name__,
        "revision": (SAM / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],
        "query_frame": 0, "object_index": OBJECT, "input": "visible GT mask, once",
        "propagation": "forward", "mask_threshold_logit": 0, "size_width_height": SIZE,
        "rolling": "Each readout uses the real prefix through t-1 followed by one predicted frame.",
    })


def save_controls():
    """Archive real-frame visibility and reconstruct the evaluation clip with the frozen Wan VAE."""
    folder = OUTPUT / "vae_control"
    folder.mkdir(parents=True, exist_ok=True)
    images = stream()
    padded = images + [images[-1]] * (MODEL_FRAMES - FRAMES)
    pixels = torch.from_numpy(np.stack(padded)).permute(3, 0, 1, 2).unsqueeze(0)
    vae = AutoencoderKLWan.from_pretrained(WEIGHTS / "vae", torch_dtype=torch.bfloat16).eval().to("cuda")
    pixels = pixels.to("cuda", dtype=vae.dtype) / 127.5 - 1
    encoded = vae.encode(pixels).latent_dist.mode()
    decoded = vae.decode(encoded).sample[0].permute(1, 2, 3, 0)
    frames = ((decoded.float() + 1) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
    visibility = []
    for frame in range(FRAMES):
        Image.fromarray(frames[frame]).save(frame_path(folder, frame))
        visible = int(truth_mask(frame).sum())
        amodal = int(truth_mask(frame, amodal=True).sum())
        visibility.append({"frame": frame, "visible_pixels": visible, "amodal_pixels": amodal})
    if [v["frame"] for v in visibility if not v["visible_pixels"]] != list(range(10, 18)):
        raise ValueError("Target visibility does not match the specified event.")
    write_json(folder / "control.json", {
        "use": "GT-only diagnostic, isolated from model conditioning", "native_size": [480, 360],
        "model_size": SIZE, "padding": "repeat frame 35 once", "posterior": "mode",
        "visibility_native": visibility,
    })


@torch.inference_mode()
def main():
    """Run independent GT controls before generation or the generated-video readouts afterward."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    if args.control:
        save_controls()
        gc.collect()
        torch.cuda.empty_cache()
    track_videos(args.control)
    print("Saved requested controls and masks." if args.control else "Saved generated-video masks.", flush=True)


if __name__ == "__main__":
    main()
