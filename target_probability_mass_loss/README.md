# Target probability mass loss for V-JEPA 1

Can a predictor localize a moving object more accurately if training rewards **all the probability assigned to the target region**? We added one loss term to the original V-JEPA 1 predictor and kept the model, data and training budget unchanged.

On the expanded Kubric holdout, Mass raises Hidden Move Hit from **30.28% to 30.62%** and mask IoU from **6.64% to 7.01%**. The Hit gain is small and its interval includes zero. We keep Perm-all as the baseline.

## Why supervise the whole target region?

Suppose three cells on an object receive probabilities of 0.18, 0.17 and 0.16. A background cell scores 0.20. The object receives 51% of the total probability, yet the highest-scoring cell misses it. This distinction motivates two training objectives and explains why a better mask can coexist with little change in Hit.

- **Perm-all** trains on latent prediction error plus weighted binary cross-entropy and Dice loss for every valid future target.
- **Rank** adds a penalty when the strongest background cell competes with the strongest target cell. It uses only these two scores.
- **Mass** adds the negative log of the spatial softmax probability assigned to all acceptable target cells. Every target cell can contribute to the gradient.

For teacher logits $z$ and the set $A$ of cells with more than 25% amodal target occupancy, the [implementation](mass_loss.py) uses

$$
L_{\mathrm{Mass}} = -\log \frac{\sum_{i\in A} \exp(z_i)}{\sum_j \exp(z_j)}, \qquad
L = L_{\mathrm{Perm\text{-}all}} + \lambda L_{\mathrm{Mass}}.
$$

We resize the teacher logits from 14 × 14 to the 16 × 16 Hit grid with bilinear interpolation. Both auxiliary losses use the same valid future times with at least one target and one non-target cell. Rank uses $\mathrm{softplus}(\max_{j\notin A}z_j - \max_{i\in A}z_i)$. The weight below applies only to the auxiliary term.

## Hidden Move Hit

| Split | Times / scenes | Perm-all | Rank 0.1 | Mass 0.1 | Mass − Perm-all, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Validation | 236 / 68 | 29.24% | 28.53% | 31.07% | +1.84 [0.00, 4.02] |
| Holdout | 2,471 / 620 | 30.28% | 29.84% | 30.62% | +0.34 [−0.36, 1.04] |
| Official Test | 296 / 76 | 28.27% | 28.27% | 29.62% | +1.35 [−1.09, 3.86] |

On the holdout, Mass improves Hit over Rank by 0.78 percentage points [0.12, 1.46]. The corresponding mask IoU gain over Perm-all is 0.375 points [0.186, 0.576]. On Test, one of three seeds loses Hit relative to Perm-all. These comparisons are exploratory, drawn from a larger set of trials and unadjusted for multiple comparisons.

![Paired Hit differences with scene intervals and the trade-off between moving and continuously visible targets](results/effects.png)

## How much weight should the loss receive?

| Mass weight | Hidden Move Hit | Hidden Move IoU | Continuously visible Hit |
|---|---:|---:|---:|
| 0 (Perm-all) | 29.24% | 6.65% | 87.08% |
| 0.1 | 31.07% | 7.05% | 86.42% |
| 0.3 | **32.20%** | 6.81% | 85.21% |
| 1.0 | 30.65% | 6.89% | 84.55% |

The validation sweep peaks at 0.3 for Hit and 0.1 for IoU. Increasing the weight also reduces Hit on 356 continuously visible times from 89 clips that share validation scenes. **Only 0.1 was evaluated on the holdout and Test.** The 0.3 result is a development finding.

## Controls and scoring

We used the [original cross-model protocol](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/0ffe385fe842098a76100f662cca279cefe672f1/cross_model_generality) with 1,210 training clips, paired seeds 0–2, four epochs and 604 AdamW updates per fit. The encoder and teacher probe stay frozen. Each run trains a fresh readout for ten epochs on visible training times only. The two external splits use the trained readouts without recalibration.

Hidden Move includes valid future pairs with mean visibility below 20% and physical translation through the scoring time. For Move, the 3D center must move more than 0.05 object diameters from its anchor and either exceed 0.20 diameters per second or reach a displacement above 0.10 diameters. Motion labels only select evaluation examples. A Hit requires the peak cell to lie in $A$. IoU measures overlap with the full amodal mask on a 64 × 64 grid. We average over times within each seed and then over seeds. The 95% intervals use 20,000 paired scene bootstrap draws, retaining all times and all three fitted seeds in each sampled scene. Differences use unrounded scores.

## Reproduce the comparison

From the repository root, use Python 3.11, NumPy and Matplotlib to rebuild the [per-seed scores](results/summary.csv), [paired differences](results/paired.csv) and figure from the [archived observations](data/scores.npz). No GPU or weights are needed. The optional second command checks the loss values, eligible cells and gradients on CPU with PyTorch.

```bash
python target_probability_mass_loss/rebuild.py
python target_probability_mass_loss/mass_loss.py --check
```

The archive identifies each observation by clip, scene and forecast horizon in raw frames. Score arrays use method × seed × target time. CSV rates and differences are fractions.

### Optional training run

Prepare the V-JEPA 1 formal caches and teacher in a separate checkout using the [training instructions at 0ffe385](https://github.com/OwenHuRo/object-permanence-in-world-models/blob/0ffe385fe842098a76100f662cca279cefe672f1/cross_model_generality/code/README.md). Set `CROSS_CODE` to the absolute path of that checkout's `cross_model_generality/code` directory. From this branch's root, run one CUDA fit with

```bash
PYTHONPATH="$CROSS_CODE" python target_probability_mass_loss/mass_loss.py \
  --stage "$CROSS_CODE/outputs/vjepa1_permanence/formal" \
  --objective mass --weight 0.1 --seed 0
```

Use seeds 0, 1 and 2 with `mass` weights 0, 0.1, 0.3 and 1.0, or `rank` at 0.1. The training command writes predictor and probe states plus validation and clean scores under `formal/mass_runs/`. The external results above are reproduced from the archived scores.
