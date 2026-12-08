"""Execute every stage of the full paired DINO-Foresight experiment on the selected GPU."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
import torchvision

from vjepa1_permanence.features import exclusive_lock, save_json
from .model import ENCODER_REV, PCA, ROOT, SOURCE_REV, STAGE, WEIGHTS, WEIGHTS_REV


def environment():
    """Record the live interpreter, GPU and immutable assets used by the formal process."""
    device = torch.cuda.get_device_properties(0)
    if Path(sys.prefix).name != "occluded_wm" or "5070 Ti" not in device.name:
        raise RuntimeError(f"Unexpected interpreter or GPU: {sys.prefix}, {device.name}")
    return dict(python=sys.version, executable=sys.executable, system=platform.release(),
                torch=str(torch.__version__), torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
                gpu=device.name, gpu_total_mib=device.total_memory / 2**20,
                source_revision=SOURCE_REV, dinov2_revision=ENCODER_REV, release_revision=WEIGHTS_REV,
                weights_sha256=WEIGHTS, pca_sha256=PCA, extra_dependency="project-local einops 0.8.1",
                pretrained_resolution=[224, 448], precision="FP32 encoder and targets, BF16 predictor autocast",
                raw_offsets=[2, 6, 10, 14, 18], microbatch=1, accumulation_steps=8, effective_batch=8)


def execute_phase(phase, mode=None, seed=0):
    """Run one real formal stage with the same device and environment as the main entry point."""
    from .data import build_caches
    from .model import FrameEncoder, Predictor
    from .readouts import build_controls, build_teacher
    from .training import run_arm
    torch.set_num_threads(4)
    if phase == "cache":
        build_caches(FrameEncoder())
    elif phase == "teacher":
        build_teacher()
    elif phase == "arm":
        teacher = build_teacher()
        teacher.zero_grad(set_to_none=True)
        run_arm(mode, seed, teacher)
    elif phase == "controls":
        model = Predictor().requires_grad_(False)
        model.enable_sdpa()
        build_controls(model, build_teacher())


def logged(label, arguments):
    """Execute a formal stage synchronously, retaining stdout, stderr and elapsed time."""
    directory = STAGE / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    stamp = datetime.now(timezone.utc).isoformat()
    print(f"{stamp} Starting {label}", flush=True)
    with (directory / (label + ".log")).open("a") as stream:
        print(f"{stamp} {arguments}", file=stream, flush=True)
        subprocess.run([sys.executable, "-u", *arguments], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f"Finished {label} in {time.monotonic() - started:.1f}s", flush=True)


def run_formal():
    """Run the full corpus, three paired seeds, controls and final technical acceptance."""
    module = ["-m", "dino_foresight_permanence.run"]
    with exclusive_lock(STAGE / ".formal.lock"):
        save_json(STAGE / "environment.json", environment())
        for phase in ("cache", "teacher"):
            logged(phase, [*module, "--phase", phase])
        for seed in (0, 1, 2):
            for mode in ("none", "vanilla", "perm", "perm_all"):
                logged(f"{mode}_s{seed}", [*module, "--phase", "arm", "--mode", mode, "--seed", str(seed)])
        logged("controls", [*module, "--phase", "controls"])
        logged("analysis", [str(STAGE.parent / "analysis/summarize.py")])
        save_json(STAGE / "stage_complete.json", dict(completed_utc=datetime.now(timezone.utc).isoformat(),
                                                       arms=4, seeds=[0, 1, 2], environment=environment()))


def main():
    """Dispatch the reproducible full run or one stage used by its recovery-aware supervisor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "cache", "teacher", "arm", "controls"], default="all")
    parser.add_argument("--mode", choices=["none", "vanilla", "perm", "perm_all"])
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    if args.phase == "arm" and args.mode is None:
        parser.error("--phase arm requires --mode")
    if args.phase == "all":
        run_formal()
    else:
        environment()
        execute_phase(args.phase, args.mode, args.seed)


if __name__ == "__main__":
    main()
