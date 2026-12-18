# Does permanence supervision help when the hidden object moves?

A high hit rate on hidden objects could come from remembering where stationary objects were last seen. We separated moving targets from stationary ones in TCOW Kubric Random and measured localization throughout each occlusion. **Moving targets benefit from permanence supervision, but they remain much harder to locate.** On the V-JEPA 1 holdout, Perm-all hits 30.28% of moving targets and 71.49% of stationary targets.

## Moving targets on unseen scenes

We regrouped the [team's V-JEPA 2 validation scores](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/9bebf67b37c4a6f049f03129a3a49a84fc84929c/vjepa_permanence/results) and evaluated the existing [V-JEPA 1 predictors and probes](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/0ffe385fe842098a76100f662cca279cefe672f1/cross_model_generality) on two additional sets. We kept the original training and calibration unchanged. Each row below uses exactly the same moving target times for every method.

| Model | Split | Moving times | Copy | Vanilla | Perm | Perm-all |
|---|---|---:|---:|---:|---:|---:|
| V-JEPA 2 | Validation | 236 | 4.66% | 14.55% | 24.58% | **27.54%** |
| V-JEPA 1 | Validation | 236 | 4.66% | 12.43% | 25.00% | **29.24%** |
| V-JEPA 1 | Holdout | 2,471 | 6.52% | 9.38% | 22.65% | **30.28%** |
| V-JEPA 1 | Official Test | 296 | 5.07% | 8.11% | 19.93% | **28.27%** |

Vanilla fine-tunes the predictor on feature prediction alone. Perm adds location supervision at hidden times and Perm-all applies it at all valid future times. All three use a fresh probe trained on visible examples. Copy carries forward the last visible ground-truth mask and can update it when the object reappears in the forecast window.

Perm-all improves on Vanilla by **20.91 percentage points on the holdout** and **20.16 on Test**. All three seeds improve on both splits. Even against Perm, the gains are 7.64 and 8.33 points. This shows better localization on moving targets without identifying how the predictor represents velocity.

Across the three seeds, moving targets account for 1,550 of the 1,939 net extra hits over Vanilla on the holdout (80%) and 179 of 202 on Test (89%). They also account for most hidden times. On stationary holdout targets, Copy still gives a higher mask IoU than Perm-all (32.74% vs 20.26%). A correct peak can coexist with a poor outline.

## Why the pooled age curve drops

![Perm-all Hit by occlusion age for all, stationary and moving targets. The counts below each plot show the change in sample composition.](results/age.png)

On V-JEPA 2, pooled Hit falls from 39.64% at age 0 to 21.43% at age 5. Within Move, the decline is smaller, from 28.21% to 21.43%. Stationary targets account for 22 of 74 observations at age 0 and none of 14 at age 5. The pooled curve reflects this shift in composition.

To keep the targets the same, we [matched 104 moving events](results/matched.csv) observed at both ages 0 and 3 on the V-JEPA 1 holdout. Perm-all Hit falls from 44.23% to 33.65%. The later target is also farther into the forecast, so the drop cannot establish a memory lifetime. At ages 4, 5 and 6, only 9, 2 and 0 stationary observations remain.

## What if no target pixels are visible?

The usual Hidden threshold allows a small visible fragment. As a separate validation check, we restricted scoring to zero visible pixels in both sampled frames for JEPA, or in the scored frame for DINO-Foresight.

| Model | Times | Vanilla | Perm | Perm-all | Perm − Vanilla, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| V-JEPA 2 | 100 | 5.33% | 16.67% | 26.67% | +11.33 [5.05, 18.04] |
| V-JEPA 1 | 100 | 2.67% | 17.33% | 24.67% | +14.67 [5.24, 26.85] |
| DINO-Foresight | 25 | 1.33% | 14.67% | 4.00% | +13.33 [6.94, 19.75] |

On V-JEPA 2, Perm-all gains 10 points over Perm at zero visibility. Both reach 37.99% on the remaining 179 hidden times. DINO-Foresight favors hidden-only supervision and forecasts a single frame, so comparisons should stay within each model. This exploratory check concerns the scored frames only. [Paired scene intervals](results/visibility_effects.csv) use 10,000 bootstrap draws with the fitted seeds held constant.

## Does Perm-all beat simple physics?

Copy is a static guess, so it understates what a moving target's history gives away for free. A constant-velocity baseline slides the last visible amodal mask along the image-plane velocity of its centroid, fitted over the last two (CV-2) or three (CV-3) visible tokens, and is otherwise scored exactly like Copy. With zero velocity it reproduces the archived Copy Hit on all 558 validation rows.

| Validation, Move (236 times) | Copy | CV-2 | CV-3 | Vanilla | Perm | Perm-all |
|---|---:|---:|---:|---:|---:|---:|
| V-JEPA 2 | 4.66% | 8.90% | 6.36% | 14.55% | 24.58% | **27.54%** |
| V-JEPA 1 | 4.66% | 8.90% | 6.36% | 12.43% | 25.00% | **29.24%** |

Constant velocity beats Copy by 4.2 points [0.4, 9.1] but Perm-all still leads CV-2 by 18.6 [9.9, 27.6] on V-JEPA 2 and 20.3 [10.8, 30.1] on V-JEPA 1 (95% scene bootstrap). In 79 of the 236 times only one visible token precedes the occlusion, so CV equals Copy; on the other 157, CV-2 reaches 13.38% against 7.01% for Copy. CV-2 hits nothing from occlusion age 4 on, while Perm-all stays above 21%. The [full table](results/constant_velocity_validation.csv) breaks results down by age and by the length of the hidden run within the clip, for every motion group.

The masks are not in the repository. From the repository root:

```bash
python occlusion_motion_analysis/constant_velocity.py fetch --split Validation
python occlusion_motion_analysis/constant_velocity.py score --split Validation
```

`fetch` reads only the needed segmentation PNGs from the public TCOW zip with range requests (about 6 MB for validation) into `~/datasets/tcow/kubric_random/cv_masks/`.

## How the evaluation works

| V-JEPA 1 split | Scene IDs (inclusive) | Scenes | Clips | Hidden times |
|---|---|---:|---:|---:|
| Training | 0000–0999, 3000–3599 | 733 | 1,210 | — |
| Validation | 3600–3799 | 100 | 152 | 279 |
| Holdout | 1000–2999 | 720 | 1,160 | 2,937 |
| Official Test | 3800–3999 | 84 | 133 | 336 |

- **Scoring.** The four future pairs end 4, 8, 12 and 16 raw frames after the last input. A Hit requires more than 25% amodal target occupancy in the highest-scoring cell of a 16 × 16 grid. We average over target times within a run, then over paired seeds 0–2. The [full table](results/by_age.csv) includes amodal mask IoU, single-run controls, both frozen readouts and counts by forecast horizon. Rates in CSV files are fractions. Blank scores indicate missing support or an unavailable metric.
- **Age.** A valid pair is Hidden when mean visibility is below 20%. Age starts at zero on the first sampled hidden pair and resets at a break. Each step spans four raw frames at 12 fps. Strict filters to visibility below 5% using the same clock.
- **Motion.** We use the 3D center trajectory from the last valid nonhidden anchor through the scoring frame. Maximum displacement is measured in object diameters and peak path speed in diameters per second over up to three raw-frame intervals. Still requires displacement ≤ 0.05 and speed ≤ 0.20. Move requires displacement > 0.05 and either speed > 0.20 or displacement > 0.10. Five borderline validation cases were reviewed as Still. The 24 unresolved holdout and 3 unresolved Test times contribute only to Mixed. Unresolved contact subtypes remain in Move. These labels are used only for analysis.
- **Event coverage.** The main prefix label uses observations through the scoring time and includes truncated occlusions. The overlapping complete-event view requires an unambiguous, fully observed event. Its motion label covers the entire event. We keep these views separate.

## Rebuild the tables and figure

From the repository root, use Python 3.11 with NumPy and Matplotlib. No model weights or videos are needed for this analysis.

```bash
python occlusion_motion_analysis/rebuild.py
```

The [script](rebuild.py) checks the [clip manifest](data/clips.csv) for scene overlap, reconstructs the prefix motion groups from [per-time measurements and scores](data/forecasts.csv.gz), and rebuilds the figure and three tables. [Visibility records](data/visibility.csv) include the three seed-level Hit values for each tuned method. Frame indices are absolute and zero-based. The V-JEPA 1 training manifest is available for overlap checks. The original V-JEPA 2 per-clip training list was unavailable.
