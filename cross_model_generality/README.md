# Cross-model generality of permanence supervision on Kubric

We test whether the permanence loss used with V-JEPA 2 also improves hidden-object localization in V-JEPA 1 and DINO-Foresight on TCOW Kubric. With hidden-only permanence supervision, the fresh probe's hidden hit rate rose from **0.151 to 0.293** on V-JEPA 1 and from **0.122 to 0.261** on DINO-Foresight. Both models also had higher feature prediction error on continuously visible targets after adding this loss. The two experiments share target clips and a last observation time. They score different forecast horizons.

## Results for the report

Hit rates are fractions. Each predictor row gives the mean ± sample SD across the three fresh probe fits (seeds 0, 1 and 2). Clean loss is the mean native forecast error on 89 continuously visible target clips. Copy-last-mask is deterministic and produces only a mask. The CSV includes the unrounded values, the SDs for prediction loss, visible hit, IoU and a separate loss over the full validation manifest. [Combined table](table4_summary.csv) · [V-JEPA 1 per seed](../vjepa1_permanence/results/table4_seeds.csv) · [DINO-Foresight per seed](../dino_foresight_permanence/results/table4_seeds.csv)

| Model | Predictor | λ | Hidden hit (v < 0.2) ↑ | Strictly hidden hit (v < 0.05) ↑ | Clean prediction loss ↓ |
|---|---|---:|---:|---:|---:|
| V-JEPA 1 ViT-L/16 | No fine-tune | 0 | 0.153 ± 0.021 | 0.096 ± 0.012 | 0.5703 |
| | Vanilla | 0 | 0.151 ± 0.016 | 0.075 ± 0.007 | 0.5387 |
| | Permanence, hidden only | 1 | 0.293 ± 0.009 | 0.192 ± 0.012 | 0.5808 |
| | Permanence, all valid | 1 | 0.361 ± 0.012 | 0.276 ± 0.022 | 0.5801 |
| | Copy-last-mask | — | 0.115 | 0.082 | — |
| DINO-Foresight lowres | No fine-tune | 0 | 0.156 ± 0.054 | 0.088 ± 0.040 | 0.6914 |
| | Vanilla | 0 | 0.122 ± 0.019 | 0.053 ± 0.026 | 0.5963 |
| | Permanence, hidden only | 1 | 0.261 ± 0.051 | 0.228 ± 0.030 | 0.6664 |
| | Permanence, all valid | 1 | 0.222 ± 0.010 | 0.132 ± 0.026 | 0.6777 |
| | Copy-last-mask | — | 0.100 | 0.079 | — |

Relative to vanilla, hidden-only supervision gained **14.22 percentage points** on hidden targets for V-JEPA 1 (paired scene-bootstrap 95% interval 8.28 to 20.93) and **13.89 points** for DINO-Foresight (7.47 to 20.19). Strictly hidden gains were **11.64** and **17.54** points, respectively. [V-JEPA 1 contrasts](../vjepa1_permanence/results/audit/paired_by_scene.csv) · [DINO-Foresight contrasts](../dino_foresight_permanence/results/audit/paired_by_scene.csv)

![Hidden hit rates across the three fine-tuning conditions and clean prediction error relative to vanilla](figs/permanence_results.png)

## What the probe measures

The encoder stays frozen throughout. Vanilla fine-tunes the pretrained predictor on its native feature prediction loss. The two permanence variants add a location loss (weighted binary cross-entropy plus Dice) through a frozen, query-conditioned teacher probe fitted on visible encoder features. The hidden-only variant applies this extra loss to valid future targets with visibility below 0.2. The all-valid variant applies it to every valid future target. The three fine-tuning conditions use the same initial predictor, effective batch size of eight, four epochs (604 optimizer updates), and paired batch orders within each seed.

**Every reported predictor hit rate comes from a fresh readout.** After each run, we initialize a new query-conditioned probe and fit it on the corresponding model's observed and forecast training features, using only valid, visible target times (v > 0.8). This includes three independent fits on the unmodified predictor. On validation, the first observation identifies the queried object. A hit means the highest-scoring patch on the common 16 × 16 grid has ground-truth amodal target occupancy above 0.25. Strictly hidden targets are a subset of hidden targets. The separate mask IoU uses a 64 × 64 grid and a threshold calibrated on visible training examples. [Probe implementation](code/vjepa1_permanence/probes.py) · [DINO readouts](code/dino_foresight_permanence/readouts.py)

## Which clips were used

| Set | TCOW Kubric Random scene IDs, inclusive | Target clips | Distinct scenes |
|---|---|---:|---:|
| Train | 0000–0999 and 3000–3599 | 1,210 (720 + 490) | 733 |
| Validation | 3600–3799 | 152 | 100 |
| Clean validation | Qualifying scenes within the same validation manifest | 89 | 89 |

Both experiments use the same ordered target IDs. Our training split includes the additional 0000–0999 shard from the team's second preprocessing job. The V-JEPA 2 handoff specified 3000–3599. The two team preprocessing jobs wrote to the same train directory, and the published results omit individual training IDs, so exact training-set identity with V-JEPA 2 is unverified. On validation, all V-JEPA 1 tubelet visibility and validity arrays match the published V-JEPA 2 arrays in order. [Train manifest](manifests/train.csv) · [Validation manifest](manifests/val.csv) · [Training audit](../vjepa1_permanence/results/audit/kubric_training_audit.json) · [Validation audit](../vjepa1_permanence/results/audit/kubric_validation_audit.json) · [Team preprocessing jobs](../vjepa_permanence/code/prep2.sbatch)

**Clean selection.** Within each retained validation scene, we consider candidate object windows separately. A target must have positive amodal area and visible fraction above 0.8 on **every raw frame** from the window start s through s+30 inclusive. The initial two sampled frames also have to satisfy the shared size filter (at least two patch-equivalents of target area). Among qualifying objects we take the smallest instance ID, then its earliest eligible window. A clean clip can therefore have a different target or start frame from the occlusion clip in the same scene. We average native feature error across all future slots of those 89 clips, yielding 356 tubelets for V-JEPA 1 and 89 frames for DINO. The CSV's full-validation loss uses all 608 and 152 forecast slots, respectively. [Clean manifest](manifests/clean_val.csv) · [Window selection](code/outputs/vjepa1_permanence/analysis/kubric_manifest.py)

## How DINO-Foresight fits the JEPA protocol

V-JEPA 1 groups two sampled frames into each tubelet. It observes four tubelets and forecasts the next four in one pass. The released low-resolution DINO-Foresight predictor takes five **single-frame** feature grids, with four observed slots and one masked target. To keep this interface and the same last observation time, we take **the last frame of each of the first five JEPA tubelets**. Frame numbers below are offsets from the same zero-based clip start s. Adjacent frames in the sampled JEPA clip are two raw frames apart.

| JEPA tubelet (raw offsets) | DINO frame | Role in DINO |
|---|---:|---|
| (0, 2) | s+2 | First observation and target-object query |
| (4, 6) | s+6 | Second observation |
| (8, 10) | s+10 | Third observation |
| (12, 14) | s+14 | Fourth and last observation |
| (16, 18) | s+18 | Masked slot to forecast. Real RGB supplies the feature target and evaluation labels. |
| (20, 22), (24, 26), (28, 30) | — | Additional V-JEPA 1 forecasts |

Taking the right endpoint gives DINO the latest image in each observed block. Its single forecast ends at the same timestamp as JEPA's first future block, four raw frames after the last observation. Scoring the later blocks with DINO would require a different forecast protocol. We keep the original clip list even when visibility changes inside the first tubelet. At the DINO query frame, 78 training and 10 validation targets have visibility at or below 0.8. Their amodal query masks are nonempty. In a recorded input check, replacing the masked future features changed the prediction by exactly zero. [Frame selection](code/dino_foresight_permanence/data.py) · [Future replacement check](../dino_foresight_permanence/results/audit/boundary.json)

| Adaptation | Implementation and reason |
|---|---|
| Visibility and target masks | DINO uses the GT visibility, positive amodal area and masks of the selected **individual frame**. JEPA averages visibility within the two-frame tubelet and requires positive area in both frames. This keeps each label attached to the time its model predicts. |
| Image and patch grid | DINO resizes the full image to the released 224 × 448 input, giving a 16 × 32 native grid. V-JEPA 1 uses 224 × 224 and 14 × 14. Each model trains on its own grid. Ground truth and readout scores are mapped into shared normalized image coordinates for the 16 × 16 hit and 64 × 64 IoU metrics. |
| Native objective | DINO retains the released DINOv2 ViT-B/14-reg frame encoder, its four feature layers, the 1,152-dimensional PCA projection and SmoothL1 (β = 0.1). V-JEPA 1 uses latent L1. Keeping each native loss makes vanilla the appropriate control for adding permanence supervision. Compare loss changes within each model. |
| GPU implementation | DINO processes one clip per microbatch and accumulates eight clips per optimizer update to fit the released predictor in memory. It uses PyTorch scaled dot-product attention. On the recorded FP32 test clip, the maximum absolute prediction difference from the upstream attention implementation was 1.84 × 10⁻⁵. |
| Copy-last-mask | DINO copies the latest valid, visible GT mask among its four observations. V-JEPA 1 follows the team's oracle, updating the last visible GT mask whenever a tubelet is visible, including during the forecast window. A later hidden tubelet can therefore use a newly revealed mask in the JEPA baseline. |

In the full validation manifest V-JEPA 1 scores **279 hidden / 146 strictly hidden** future tubelets, and DINO scores **60 / 38** target frames. Even at the closest horizon, the JEPA tubelet (16, 18) has 63 hidden targets and DINO frame 18 has 60, with 55 in common. Use each model's gain over its own vanilla row when comparing the effect of supervision across families. [Cohort counts](../dino_foresight_permanence/results/audit/cohort_counts.csv) · [Model and release settings](code/dino_foresight_permanence/model.py)

## Rebuild the table

From the team repository root, run the following in the WSL Conda environment `occluded_wm`. Only Python and NumPy are needed to aggregate the published scores.

```bash
conda activate occluded_wm
python cross_model_generality/build_tables.py
```

The script checks run artifact hashes and clip order, and writes the combined table, both model tables, per-seed CSVs and the corresponding summary fields in each run's JSON. The model result folders follow the team's `ft_<mode>_lam1.0[_sN]` naming, with no suffix for seed 0. The effective λ is recorded in `args.lam`. Each `tokens.npz` contains per-target scores, visibility and validity. Use `fresh_hit` and `fresh_iou` for the table. Each `clean_tokens.npz` contains the sustained-visible cohort. Shared manifest paths are relative to the compact Kubric dataset root. [Table builder](build_tables.py) · [V-JEPA 1 results](../vjepa1_permanence/results) · [DINO-Foresight results](../dino_foresight_permanence/results) · [Training source and original environment](code/README.md)
