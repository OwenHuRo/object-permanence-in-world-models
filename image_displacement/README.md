# How far did the hidden object move in the image?

Our [motion analysis](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/bb2b4496aad32cb7ff75b8fddbee456648f5e598/occlusion_motion_analysis) separated moving objects from stationary ones using 3D trajectories. A ball can move in 3D and still land close to its old image position. We wanted to know how often the model finds it when copying that position is unlikely to work.

On the TCOW Kubric Random holdout, V-JEPA 1 Perm-all localized **46.20%** of moving targets within two grid cells of their last clear position and **21.93%** of those at least four cells away. In the latter group, Copy had no hits and Vanilla hit 4.86%.

## Moving targets only

Vanilla trains the predictor on feature prediction alone. Perm adds localization supervision at hidden times. Perm-all applies it at every valid future time. We use the same targets for all methods within each row.

We fixed the reference at the last valid pair in the input with over 80% target visibility. We measured the Euclidean distance from its amodal mask centroid to the true future centroid on the 16 × 16 evaluation grid. The future mask is used only for scoring and grouping. We chose the two cutoffs while exploring validation data.

| Image displacement | Holdout times | Copy | Vanilla | Perm | Perm-all |
|---|---:|---:|---:|---:|---:|
| Under 2 cells | 430 | 35.58% | 21.16% | 37.91% | 46.20% |
| 2 to under 4 | 828 | 0.97% | 9.86% | 24.28% | 34.26% |
| 4 or more | 1,213 | 0.00% | 4.86% | 16.13% | 21.93% |

On official Test, Perm-all Hit was **46.11%, 33.01% and 16.67%** across the same bands (60, 102 and 134 times). On the [team's original V-JEPA 2 validation runs](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/9bebf67b37c4a6f049f03129a3a49a84fc84929c/vjepa_permanence/results), the corresponding rates were 46.43%, 35.37% and 18.25%. The [full results](results/by_shift.csv) also include stationary targets in the rows marked `All`. On V-JEPA 2 validation, including them raises the first band from 46.43% to 58.47%.

## Does the gap persist at the same forecast horizon?

Longer forecasts give objects more time to move. We compared the three bands separately at each of the four horizons on the V-JEPA 1 holdout.

![Hit by forecast horizon for three displacement bands on the V-JEPA 1 holdout.](results/horizons.png)

We then held [both horizon and occlusion age](results/by_horizon_and_age.csv) fixed. At the first forecast step and the first hidden pair, the rates were 55.56%, 44.18% and 35.85% (78, 83 and 53 times). The far band scored below the near band in each of the 18 groups with both bands represented. The remaining four groups had no near observations. Some groups had as few as five near observations. The middle band did not always fall between them.

Camera motion also shifts the projected center. A ball that turns back can end up close to where it started. These results describe localization difficulty by image displacement. Distinguishing continued motion from a bounce or a turn requires trajectory labels.

## Rebuild the tables

Run `python rebuild.py` in this directory with Python 3.11 and Matplotlib. The [input](data/centers.csv.gz) contains the two centers, motion label, forecast horizon, occlusion age and per-seed Hit decisions. The script recomputes distances, tabulates Hit and draws the figure. CSV rates are percentages. The horizon is in raw frames.

All 1,445 evaluation clips (152 validation, 1,160 holdout and 133 Test) had eight sampled input frames, eight future frames and a clear reference in the input. Of 5,780 future pairs, 127 had invalid labels. We kept the 3,552 valid pairs below 20% visibility, including occlusions that extend past the window. The validation pairs appear once per model. Age starts at zero at the first hidden pair in a run and can start during the input.

A Hit requires more than 25% target occupancy at the highest-scoring cell. We average over target times and seeds 0–2. Copy uses one run and can refresh its mask on reappearance. The displacement reference stays fixed throughout. Several times can come from the same scene.
