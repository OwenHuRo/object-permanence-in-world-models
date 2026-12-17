# Target probability mass loss for V-JEPA 1 and V-JEPA 2

A forecast can place most of its probability on the right object and still put its highest peak on the background. We tested whether rewarding all acceptable target cells improves localization during occlusion. Mass changes the training loss and leaves the predictor architecture and inference cost unchanged.

## Does the gain carry over to both models?

We took the weight of 0.3 from the V-JEPA 1 validation sweep and applied it to both models. Each comparison uses the same 2,471 moving target times in 620 TCOW Kubric Random holdout scenes. Both point estimates are positive, but both 95% intervals include zero.

| Model | Split | Perm-all Hit | Mass 0.3 Hit | Change, pp [95% CI] |
|---|---|---:|---:|---:|
| V-JEPA 1 | Validation | 29.24% | 32.20% | +2.97 [−0.89, 7.23] |
| V-JEPA 1 | Holdout | 30.28% | 31.22% | +0.93 [−0.19, 2.09] |
| V-JEPA 2 | Validation | 24.72% | 27.54% | +2.82 [−0.58, 6.45] |
| V-JEPA 2 | Holdout | 30.68% | 31.17% | +0.50 [−0.67, 1.67] |

The peak and mask metrics tell different stories. At 0.3, holdout mask IoU went from 6.64% to 6.70% on V-JEPA 1 and from 9.35% to 8.98% on V-JEPA 2. On continuously visible validation clips, Hit changed by −1.87 and +0.56 points respectively. See the [per-seed results](results/cross_model.csv) and [paired comparisons](results/cross_model_paired.csv).

We restored the V-JEPA 1 fits and trained fresh V-JEPA 2 baselines and treatments from the same ViT-L/16 initialization. The earlier team checkpoints were unavailable. Both V-JEPA 2 arms used the team predictor's default mask index 1 (zero-based). We verified that changing future pixels leaves the forecast unchanged. The holdout had already been examined, so we treat these comparisons as exploratory.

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

For V-JEPA 1 we resize the 14 × 14 teacher logits to the 16 × 16 Hit grid with bilinear interpolation. V-JEPA 2 already uses a 16 × 16 grid. Both auxiliary losses use the same valid future times with at least one target and one non-target cell. Rank uses $\mathrm{softplus}(\max_{j\notin A}z_j - \max_{i\in A}z_i)$. The weight below applies only to the auxiliary term.

## V-JEPA 1 at weight 0.1

| Split | Times / scenes | Perm-all | Rank 0.1 | Mass 0.1 | Mass − Perm-all, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Validation | 236 / 68 | 29.24% | 28.53% | 31.07% | +1.84 [0.00, 4.02] |
| Holdout | 2,471 / 620 | 30.28% | 29.84% | 30.62% | +0.34 [−0.36, 1.04] |
| Official Test | 296 / 76 | 28.27% | 28.27% | 29.62% | +1.35 [−1.09, 3.86] |

On the holdout, Mass improves Hit over Rank by 0.78 percentage points [0.12, 1.46]. The corresponding mask IoU gain over Perm-all is 0.375 points [0.186, 0.576]. On Test, one of three seeds loses Hit relative to Perm-all. These comparisons are exploratory, drawn from a larger set of trials and unadjusted for multiple comparisons.

![Paired Hit differences with scene intervals and the trade-off between moving and continuously visible targets](results/effects.png)

## V-JEPA 1 validation sweep

| Mass weight | Hidden Move Hit | Hidden Move IoU | Continuously visible Hit |
|---|---:|---:|---:|
| 0 (Perm-all) | 29.24% | 6.65% | 87.08% |
| 0.1 | 31.07% | 7.05% | 86.42% |
| 0.3 | **32.20%** | 6.81% | 85.21% |
| 1.0 | 30.65% | 6.89% | 84.55% |

The validation sweep peaks at 0.3 for Hit and 0.1 for IoU. Increasing the weight also reduces Hit on 356 continuously visible times from 89 clips that share validation scenes. We subsequently evaluated 0.3 on the holdout. Only 0.1 was evaluated on official Test.

## Controls and scoring

We used the [original cross-model protocol](https://github.com/OwenHuRo/object-permanence-in-world-models/tree/0ffe385fe842098a76100f662cca279cefe672f1/cross_model_generality) with 1,210 training clips, paired seeds 0–2, four epochs and 604 AdamW updates per fit. The encoder and teacher probe stay frozen. Each run trains a fresh readout for ten epochs on visible training times only. All external scores use the trained readouts without recalibration. At 0.3, we add the mean penalty over eligible maps in a batch of eight clips to Perm-all, keeping the original location term at weight one. The V-JEPA 2 training step uses `mass_loss(logits, occupancy, valid)` from [mass_loss.py](mass_loss.py) on the four future grids.

Hidden Move includes valid future pairs with mean visibility below 20% and physical translation through the scoring time. For Move, the 3D center must move more than 0.05 object diameters from its anchor and either exceed 0.20 diameters per second or reach a displacement above 0.10 diameters. Motion labels only select evaluation examples. A Hit requires the peak cell to lie in $A$. IoU measures overlap with the full amodal mask on a 64 × 64 grid. We average over times within each seed and then over seeds. The 95% intervals use 20,000 paired scene bootstrap draws, retaining all times and all three fitted seeds in each sampled scene. Differences use unrounded scores.

## Reproduce the comparison

From the repository root, use Python 3.11, NumPy and Matplotlib to rebuild the [per-seed scores](results/summary.csv), [paired differences](results/paired.csv) and figure from the [archived observations](data/scores.npz). No GPU or weights are needed. The optional last command checks the loss values, eligible cells and gradients on CPU with PyTorch.

```bash
python target_probability_mass_loss/rebuild.py
python target_probability_mass_loss/cross_model.py
python target_probability_mass_loss/mass_loss.py --check
```

The first command rebuilds the original V-JEPA 1 comparisons. The second reads the [two-model archive](data/cross_model.npz) and rebuilds the 0.3 comparisons. Both archives identify each observation by clip, scene and forecast horizon in raw frames. Score arrays use method × seed × target time, with a leading model axis in the two-model archive. CSV rates and differences are fractions.

### Optional V-JEPA 1 training run

Prepare the V-JEPA 1 formal caches and teacher in a separate checkout using the [training instructions at 0ffe385](https://github.com/OwenHuRo/object-permanence-in-world-models/blob/0ffe385fe842098a76100f662cca279cefe672f1/cross_model_generality/code/README.md). Set `CROSS_CODE` to the absolute path of that checkout's `cross_model_generality/code` directory. From this branch's root, run one CUDA fit with

```bash
PYTHONPATH="$CROSS_CODE" python target_probability_mass_loss/mass_loss.py \
  --stage "$CROSS_CODE/outputs/vjepa1_permanence/formal" \
  --objective mass --weight 0.1 --seed 0
```

Use seeds 0, 1 and 2 with `mass` weights 0, 0.1, 0.3 and 1.0, or `rank` at 0.1. The training command writes predictor and probe states plus validation and clean scores under `formal/mass_runs/`. The external results above are reproduced from the archived scores.
