# Kubric 03670 · object 19

Brisk iced tea carton, 36 frames at 12 fps, zero-based frame indices. The target is fully hidden in frames 10–17, first reappears in frame 18 and first exceeds 50% visibility in frame 24. Wan2.1-VACE-1.3B generated each forecast at 384 × 288 with seed 42 and 20 denoising steps.

| Condition | Observed RGB | Forecast |
| --- | --- | --- |
| A1 | Frames 0–17 | One continuation through frame 35 |
| A2 | Frames 0 through `t-1` | Frame `t`, repeated for frames 10–35 |
| B | Frames 0–9 | One continuation through frame 35 |

## Read the results

[Target crops](../outputs/scn03670_obj19_wan_vace/reappearance_controls.png) · [Full-scene video](../outputs/scn03670_obj19_wan_vace/synchronized.mp4)

- **PNG rows**, top to bottom, show frames **0, 9, 17, 18, 21, 24, 35**. Columns run **real RGB, GT mask, Wan VAE reconstruction of the real clip, SAM 2.1 visible mask on the real clip, A1, A2, B**. All columns in a row use the same crop around the target's amodal GT. GT masks use white for visible pixels and dark gray for the hidden part. A black SAM mask is empty. The initial SAM mask is supplied at frame 0.
- **MP4 quadrants** are **GT | A1** on top and **A2 | B** below. Each quadrant shows the full scene. In both files a solid mid-gray prediction panel means the target frame belongs to the observed prefix for that condition.
- In this event both continuations miss the recognizable yellow-blue carton at its true location in frame 24. A2 produces a similar outline after observing frame 23. SAM yields empty masks on the real clip throughout reappearance.

## Reproduce

Run from the repository root in the WSL Conda environment `occluded_wm`. The original run used Python 3.11, PyTorch 2.7.1+cu128, torchvision 0.22.1, diffusers 0.35.2 and transformers 4.57.3. The scripts also use accelerate, safetensors, sentencepiece, ftfy, protobuf, scipy, NumPy, Pillow and imageio-ffmpeg. The run used a 16 GB RTX 5070 Ti.

Extract the `kubcon_v10_scn03670/frames_p0_v0` directory from the [TCOW validation data](https://tcow.cs.columbia.edu/#datasets) under `~/datasets/tcow/kubric_random/val/`. Keep its original RGB, segmentation and divided-segmentation PNGs.

```bash
conda activate occluded_wm
hf download Wan-AI/Wan2.1-VACE-1.3B-diffusers --revision ec4d2cb062b548996b179d493fdd05340de702a1 --local-dir models/Wan2.1-VACE-1.3B
hf download facebook/sam2.1-hiera-small --revision ee5bba1d82bb8749febdf90f45e84b687142ba03 --local-dir models/SAM2.1-small --include '*.json' 'model.safetensors'
python reappearance_experiment/forecast.py --verify
python reappearance_experiment/readouts.py --control
python reappearance_experiment/readouts.py
python reappearance_experiment/visualize_event.py
python reappearance_experiment/verify_output.py
```

To rebuild the two visuals from existing predictions and masks, run only `visualize_event.py`. Raw RGB and features live in `outputs/scn03670_obj19_wan_vace/forecasts/after_XX/`. Here `XX` is the last observed frame. Each `run.json` records the checkpoint, input frames, feature shapes and temporal bins. `features.safetensors` contains the final video latent and intermediate DiT tokens. The two anchor directories also contain the withheld-future replay checks.
