# Does explicit appearance memory improve object permanence?

A moving object can be hidden before the last input frame. We asked whether putting its earlier appearance back into a forecast would make it easier to locate. We added a small module called **Fixed** after the V-JEPA predictor and tested it on TCOW Kubric Random.

On 2,471 hidden moving target times across 620 holdout scenes, **we found no consistent gain from Fixed**. With the same Mass loss, adding Fixed changed Hit by −0.35 percentage points on V-JEPA 1 and +0.31 on V-JEPA 2. Both intervals include zero.

## What stays fixed?

We update the estimated position throughout the observed video. We then use the last estimate for all four forecast steps. For example, if a patch starts at column 3 and the last reliable match is at column 5, the writer centers its contribution at column 5 for every future step.

1. Each patch in the first history grid queries the next three grids using the similarity function of a frozen probe. We downweight distant matches and update the location more when the match is strong and concentrated.
2. Each source sends a centered, normalized 1,024-dimensional appearance vector to nearby cells with Gaussian weights (σ = 0.65 native cells). A learned scalar controls the source contribution. A second scalar gates what each destination accepts.
3. The [writer](fixed_writer.py) adds the result to the predictor's projected future features. The initial residual is zero. Its 2,049 trainable parameters are shared across space and time. The writer processes the entire scene. Only the probe receives the target mask.

## Separating the writer from the loss

We crossed two changes to Perm-all. Fixed changes the forecast. [Mass](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/a86ef5cf6b2e3959a947e0fe2297f92ffdff30c6/target_probability_mass_loss) adds 0.3 times the negative log probability assigned to all target cells during training. We kept the original location loss at weight one.

| Model | Split | Perm-all | Fixed | Mass | Fixed + Mass |
|---|---|---:|---:|---:|---:|
| V-JEPA 1 | Validation | 29.24% | 30.65% | 32.20% | 33.90% |
| V-JEPA 1 | Holdout | 30.28% | 29.88% | 31.22% | 30.86% |
| V-JEPA 2 | Validation | 24.72% | 24.58% | 27.54% | 25.00% |
| V-JEPA 2 | Holdout | 30.68% | 30.73% | 31.17% | 31.49% |

The best V-JEPA 1 validation score was 33.90%. On the holdout the same combination scored below Mass alone. V-JEPA 2 showed the opposite pattern. Without Mass, Fixed changed holdout Hit by −0.40 points [−1.24, +0.43] on V-JEPA 1 and +0.05 [−0.87, +0.97] on V-JEPA 2.

![Change in Hidden Move Hit from adding Fixed to each baseline. Bars show 95% scene bootstrap intervals.](results/fixed_effect.png)

On V-JEPA 2, adding Fixed to Mass gained 19, lost 15 and gained 19 holdout hits for seeds 0, 1 and 2 respectively. The [paired estimates](results/paired.csv) give intervals of [−1.24, +0.54] points for V-JEPA 1 and [−0.66, +1.29] for V-JEPA 2. These comparisons test writing appearance at a fixed location. Other ways of retaining identity during occlusion remain open.

## Training and evaluation

We used eight sampled history frames to predict four future pairs. Each model used 1,210 training clips and three paired seeds. We froze the encoder and teacher and ran 604 AdamW updates per fit. Peak learning rates were 3e−5 for the predictor and 3e−4 for the writer. Each fit had a fresh probe trained for ten epochs on visible training examples.

We restored the V-JEPA 1 predictors and probes. We trained all four V-JEPA 2 arms from the same ViT-L/16 initialization because the earlier fitted checkpoints were unavailable. We followed the team predictor's default mask index 1 (zero-based) for all four arms. These are new V-JEPA 2 runs.

We used the [3D motion labels](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/bb2b4496aad32cb7ff75b8fddbee456648f5e598/occlusion_motion_analysis) and scored valid moving targets below 20% visibility. A Hit requires more than 25% amodal target occupancy in the highest-scoring cell on a 16 × 16 grid. Validation has 236 moving target times in 68 scenes. The separate visible check has 356 times from 89 clips sharing validation scenes. We resampled whole scenes 20,000 times with all three fitted seeds together. We had already examined this holdout. These exploratory intervals are unadjusted for multiple comparisons. We left official Test out of this comparison.

## Reproduce the results

From the repository root with Python 3.11, NumPy and Matplotlib, run

```bash
python fixed_appearance/rebuild.py
```

The [archive](data/cross_model.npz) contains Hit and IoU by model, method, seed and target time, plus scene, clip and horizon. The script rebuilds the plot, [per-seed rates](results/summary.csv) and [paired differences](results/paired.csv). CSV values are fractions. Differences use unrounded rates.

Run `python fixed_appearance/fixed_writer.py` with PyTorch for CPU checks on both grids. To use it in a training loop, initialize the writer once with the fitted teacher probe and add its parameters to the optimizer. Given four history grids and the corresponding four projected forecasts, both shaped `[B, 4, G, G, 1024]`, use

```python
from fixed_appearance.fixed_writer import FixedWriter

writer = FixedWriter(teacher, grid_size=14).to(device)
updated_forecast = writer(history, forecast)
```

Use grid size 14 for V-JEPA 1 and 16 for V-JEPA 2. The module expects the team's query probe parameters and calibrated threshold. Rebuilding the tables uses saved decisions. Training from video also requires the backbone, dataset and fitting pipeline.
