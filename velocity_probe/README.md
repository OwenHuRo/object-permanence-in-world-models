# Does the predictor track a hidden object's motion?

Perm-all localizes moving hidden targets far better than Vanilla ([occlusion_motion_analysis](../occlusion_motion_analysis/README.md)), but that result does not say how the predictor represents velocity. This experiment asks a narrower question: **at hidden time steps, do predictor features carry the object's current motion, beyond what its position and its last-seen state already give?**

Status: code only. Nothing has been run on real V-JEPA 2 features yet.

## Design

* **Rows.** Hidden future tokens (visible fraction < 0.2, in frame) of the Kubric target clips that `exp_finetune.py` uses. The probe is fit on train clips and scored on val clips.
* **Features.** The predictor forecasts tokens 4–7 from context tokens 0–3 without seeing the future (`predict_noleak`). Each token's 16 × 16 map is pooled per target in three ways:
  * `pred_gt` uses the true amodal occupancy, which leaks position.
  * `pred_probe` uses the run's own location probe, queried with the token-0 target feature. It uses no ground truth at hidden times.
  * `pred_mean` uses the plain spatial mean.
* **Targets** come from the Kubric scene metadata (`vel_meta.py`). That metadata stores per-frame 3D positions and simulator velocities for every object, plus the camera pose. **The camera moves in most scenes, by up to about 6 m,** so world-frame velocity would mix in ego-motion. Targets are expressed in the camera axes of each token:
  * `vel_obj` (primary) is the object's own velocity, rotated into the camera frame.
  * `vel_app` is the apparent 3D velocity relative to the moving camera.
  * `vel_img` is the image-plane velocity, clipped to ±1 image size per second.
  * `cam_vel` is the camera's own velocity, as an ego-motion control.
  * `pos_cam` is the object position, as a reference.
* **Controls.**
  * *Oracle control.* A linear model on ground truth: position now and at last sight, last-seen velocities, mean velocity since last sight, and camera velocity now and at last sight. "Last sight" means the last context token the predictor actually saw with visibility ≥ 0.2.
  * *Partial R².* Fit after partialling the control out of both the target and the features (Frisch–Waugh). It is above 0 only if the features carry motion that position and the last-seen state do not explain. `partial_ctx` also adds a cross-fitted probe on the last-seen context encoder token, which tests whether the predictor does more than copy what the encoder saw.
  * *Baselines.* Copy the last-seen velocity (constant in the world frame); a ridge probe on context encoder features; the frozen pre-trained predictor; and shuffled train targets.
* **Subsets.** `moving` (speed > 0.2 m/s at the token), `still`, `changed` (velocity changed by > 0.5 m/s since last sight, for example falls and bounces), and occlusion age 0, 1, 2 and 3+.
* **Statistics.** Ridge alpha is chosen by scene-grouped 5-fold CV on train. The table reports seed means with 95% scene-bootstrap intervals, and paired differences against Vanilla.

## Run it (AWS, after `aws/setup.sh`)

```bash
cd ~/repo/vjepa_permanence/code               # $CODE from aws/setup.sh; copy the four vel_* files here if the instance has an older checkout
SEEDS=0,1 STOP_WHEN_DONE=1 bash vel_aws.sh --probes ~/perm/results/teacher_probes.pt   # tmux session "velprobe"; log in results/logs/velocity_probe.log
```

The script fetches metadata, trains Vanilla and Perm-all for each seed if their `predictor.pt` is missing, extracts features, and writes the report. Perm (hidden-only) runs from the λ sweep are included automatically when their `predictor.pt` is on the instance. Cost on a g5.xlarge: about 20 min per missing fine-tune plus a few minutes per extraction. Four fine-tunes come to roughly 1.5 h, or about $1.50.

To re-run the analysis on a laptop (NumPy and Matplotlib only), copy down `results/velocity_probe/feats_*.npz` and `data/kubric_meta/`, then run:

```bash
ROOT=/path/with/both python vjepa_permanence/code/vel_probe.py
```

## Outputs (`$ROOT/results/velocity_probe/report/`)

* `summary.md` and `summary.csv`: R², partial R² (with CI), partial R² beyond the context readout, and the paired difference from Vanilla, for each target, pooling, subset and model.
* `velocity_probe.png`: three panels against occlusion age. They show R² of `vel_obj` (with context-encoder and copy baselines), partial R² over the oracle control, and partial R² over control plus context readout.
* `results.json`: everything, including per-run numbers and the shuffled-label control.

## Reading the result

* **Partial R² above 0 for Perm-all and near 0 for Vanilla, on `moving` and `changed`,** means the permanence loss makes the predictor carry the hidden object's current motion. That is the mechanistic story.
* **Similar partial R² for both** means motion is encoded either way. Perm-all's gain would then come from reading out location, not from better dynamics.
* **High plain R² with partial R² near 0** means velocity is only decodable through position and the last-seen state. This is the confound the controls exist to catch.

`pos_cam` and `cam_vel` are inside the control, so their partial R² is 0 by construction. Use their plain R² only.

## Files

`vjepa_permanence/code/`:

* `vel_meta.py`: fetches the metadata.
* `vel_extract.py`: extracts pooled features.
* `vel_probe.py`: runs the probes and controls and makes the figure.
* `vel_aws.sh`: drives the whole run on AWS.

The probe was checked on real Kubric metadata (120 val scenes) with planted synthetic features. A run whose features encode velocity got partial R² 0.85, and one that encodes only position got 0.00. The full pipeline also ran end to end with the tiny CPU smoke model from `make_smoke_data.py`.
