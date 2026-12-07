"""Generate prefix-conditioned Wan forecasts and record spatial DiT activations."""
import argparse
import gc
import json
import time
from unittest.mock import patch

import diffusers
import numpy as np
import torch
from diffusers import WanVACEPipeline
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import T5TokenizerFast, UMT5EncoderModel

from event import (
    BLOCK, FRAMES, MODEL_FRAMES, OUTPUT, PROMPT, SEED, SIZE, STEPS, WEIGHTS,
    conditions_digest, expected_frames, forecast_settings, frame_path, make_conditions, rgb, run_dir, write_json,
)


def encode_text():
    """Encode fixed positive and empty negative prompts before loading the visual models."""
    encoder = UMT5EncoderModel.from_pretrained(
        WEIGHTS / "text_encoder", dtype=torch.bfloat16, device_map={"": "cuda"}
    ).eval()
    tokenizer = T5TokenizerFast.from_pretrained(WEIGHTS / "tokenizer")
    text_pipe = WanVACEPipeline(tokenizer, encoder, None, None, None)
    return text_pipe.encode_prompt(PROMPT, "", device=torch.device("cuda"), max_sequence_length=512)


def load_pipeline():
    """Load frozen local components, releasing the text encoder before visual inference."""
    prompts = encode_text()
    gc.collect()
    torch.cuda.empty_cache()
    pipe = WanVACEPipeline.from_pretrained(
        WEIGHTS, torch_dtype=torch.bfloat16, text_encoder=None, local_files_only=True
    ).to("cuda")
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.set_progress_bar_config(disable=True)
    return pipe, prompts


def generate(pipe, prompts, cutoff, source=rgb):
    """Return predicted RGB, normalized final latents and conditional mid-step tokens."""
    images, masks = make_conditions(cutoff, source)
    state = {"step": 0}
    captured = {}

    def capture_block(module, inputs, output):
        """Keep the positive-prompt invocation at the fixed middle solver step."""
        if state["step"] == STEPS // 2 and "tokens" not in captured:
            captured["tokens"] = output.detach().cpu().contiguous()

    def finish_step(pipeline, step, timestep, tensors):
        """Retain solver time and the normalized latent that will enter the decoding path."""
        if step == STEPS // 2:
            captured["timestep"] = float(timestep)
        if step == STEPS - 1:
            captured["latent"] = tensors["latents"].detach().cpu().contiguous()
        state["step"] = step + 1
        return tensors

    hook = pipe.transformer.blocks[BLOCK].register_forward_hook(capture_block)
    try:
        with patch.object(pipe, "encode_prompt", return_value=prompts):
            result = pipe(
                video=images, mask=masks, prompt=PROMPT, negative_prompt="",
                width=SIZE[0], height=SIZE[1], num_frames=MODEL_FRAMES,
                num_inference_steps=STEPS, guidance_scale=5.0, conditioning_scale=1.0,
                generator=torch.Generator(device="cpu").manual_seed(SEED),
                output_type="pil", callback_on_step_end=finish_step,
            ).frames[0]
    finally:
        hook.remove()
    grid = (MODEL_FRAMES // 4 + 1, SIZE[1] // 16, SIZE[0] // 16)
    flat = captured.pop("tokens")
    if flat.shape[1] != np.prod(grid) or len(result) != MODEL_FRAMES:
        raise RuntimeError(f"Unexpected layout: {flat.shape}, {grid}, {len(result)}")
    captured["tokens"] = flat.reshape(*grid, flat.shape[-1])
    return result, captured, conditions_digest(images, masks)


def publish(cutoff, frames, captured, digest, elapsed):
    """Write usable native tensors, original forecast frames, and their temporal provenance."""
    folder = run_dir(cutoff)
    folder.mkdir(parents=True, exist_ok=True)
    indices = expected_frames(cutoff)
    for index in indices:
        frames[index].save(frame_path(folder, index))
    tensors = {"final_latent": captured["latent"], "dit_tokens": captured["tokens"]}
    save_file(tensors, str(folder / "features.safetensors"))

    write_json(folder / "run.json", {
        **forecast_settings(),
        "diffusers": diffusers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "last_observed_frame": cutoff, "observed_frames": list(range(cutoff + 1)), "archived_frames": indices,
        "synthetic_padding_frames": [36], "scheduler_timestep": captured["timestep"],
        "dit_token_branch": "positive, before this block's VACE residual addition",
        "final_latent_branch": "CFG-combined final scheduler output",
        "input_sha256": digest, "elapsed_seconds": round(elapsed, 2),
        "final_latent_axes": "batch,channel,time,y,x (normalized, before VAE decode)",
        "dit_token_axes": "time,y,x,channel (main transformer block output)",
        "shapes": {key: list(value.shape) for key, value in tensors.items()},
        "temporal_bins_including_padding": [[0, 0]] + [[i, i + 3] for i in range(1, MODEL_FRAMES, 4)],
        "temporal_note": "Bins index the latent grid. DiT self-attention mixes all generated positions.",
    })


def finished(cutoff):
    """Check all required products and the fixed configuration before resuming a forecast."""
    folder = run_dir(cutoff)
    manifest = folder / "run.json"
    if not manifest.exists():
        return False
    record = json.loads(manifest.read_text())
    return (
        record["last_observed_frame"] == cutoff and record["archived_frames"] == expected_frames(cutoff)
        and all(record.get(key) == value for key, value in forecast_settings().items())
        and record.get("input_sha256") == conditions_digest(*make_conditions(cutoff))
        and (folder / "features.safetensors").is_file()
        and all(frame_path(folder, i).is_file() for i in expected_frames(cutoff))
    )


def verify_withheld_future(pipe, prompts, cutoff):
    """Rerun after replacing every held-out source frame by a magenta decoy."""
    calls = []

    def altered_source(index):
        """Supply a radically different future and track all reads in this replay."""
        calls.append(index)
        return rgb(index) if index <= cutoff else Image.new("RGB", (480, 360), "magenta")

    frames, features, digest = generate(pipe, prompts, cutoff, altered_source)
    folder = run_dir(cutoff)
    original = load_file(str(folder / "features.safetensors"))
    same_rgb = all(np.array_equal(frames[i], Image.open(frame_path(folder, i))) for i in expected_frames(cutoff))
    checks = {
        "prefix_only_reads": calls == list(range(cutoff + 1)),
        "identical_conditioning": digest == json.loads((folder / "run.json").read_text())["input_sha256"],
        "identical_archived_rgb": same_rgb,
        "identical_final_latent": torch.equal(features["latent"], original["final_latent"]),
        "identical_dit_tokens": torch.equal(features["tokens"], original["dit_tokens"]),
    }
    write_json(folder / "withheld_future_check.json", checks)
    if not all(checks.values()):
        raise RuntimeError(f"Future-replacement replay failed at {cutoff}: {checks}")


@torch.inference_mode()
def main():
    """Run anchor forecasts first and resume the rolling predictions from completed cutoffs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", nargs="+", type=int, default=[9, 17] + [i for i in range(10, 35) if i != 17])
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    pipe, prompts = load_pipeline()
    for cutoff in args.cutoffs:
        if not finished(cutoff):
            print(f"Starting forecast after {cutoff:02d}", flush=True)
            started = time.monotonic()
            frames, captured, digest = generate(pipe, prompts, cutoff)
            publish(cutoff, frames, captured, digest, time.monotonic() - started)
            print(f"Saved forecast after {cutoff:02d} in {time.monotonic() - started:.1f}s", flush=True)
    if args.verify:
        for cutoff in (9, 17):
            verify_withheld_future(pipe, prompts, cutoff)
            print(f"Verified withheld future after {cutoff:02d}", flush=True)


if __name__ == "__main__":
    main()
