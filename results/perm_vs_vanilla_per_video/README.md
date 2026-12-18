# Where does Perm lose to Vanilla on Rubric?

**Short answer: there is no robust per-video pattern.** Most per-video differences between Perm and Vanilla are smaller than the differences between two Vanilla seeds, and none of the video features we computed predicts where Perm loses, including object size and how much of the object is hidden. The only reliable correlate is Vanilla's own score: Perm loses most where Vanilla already did well. That is largely regression to the mean.

Data: per-keyframe records in `results/perm_lambda_sweep/*/real.json` (branch `experiment/perm-lambda-sweep`), predictor-feature probe ("pred" source), 157 hidden keyframes in 83 videos (9 of the 92 videos have only reappearance frames). "Perm" means all three λ values (0.1, 0.3, 1) × 2 seeds, pooled. "Vanilla" is λ = 0 × 2 seeds. Δ = Perm − Vanilla, compared within each seed.

## 1. The per-video signal is mostly noise

| check | value |
|---|---|
| Keyframes where Vanilla seed 0 and seed 1 disagree on hit | 32% |
| Keyframes where Perm and Vanilla (same seed) disagree on hit | 9–20% |
| Mean per-video \|Vanilla s1 − Vanilla s0\| hit | 0.27 |
| Mean per-video \|Perm − Vanilla\| hit (seed-averaged) | 0.15 |
| Per-video Δhit, seed 0 vs seed 1 correlation | r = 0.19 (p = 0.08) |
| Per-video Δmass, seed 0 vs seed 1 correlation | r = 0.51 (p < 0.001) |
| Videos where Perm is worse on hit in **both** seeds | 7 of 83 (about 4 expected by chance, 95th percentile 6) |

Hit is binary, and 42 of the 83 videos have one hidden keyframe, so per-video hit rates cannot resolve the effect. Mass (the share of probability inside the occluder or container) is continuous and replicates across seeds, so the feature analysis below uses Δmass.

**Which probe does what.** Aman's `probes.pt` (passed with `--probes`) is used in two places, and it is identical in every run:
- as the frozen **teacher** in the permanence loss (`exp_finetune.py` loads its `enc` head), and
- as the **`enc` readout** in the Rubric eval, which reads frozen encoder features. Its Rubric records are bit-identical in all 8 runs (hit 0.408 everywhere), as they should be.

The Rubric number the sweep reports (and that this analysis uses) is the **`pred` readout**. It is a fresh probe that each run fits after fine-tuning (`train_probe` on that run's [encoder context + predicted] Kubric features, with `--seed` setting init and batch order), saved as the `pred` entry of that run's `probes.pt`. Its context-frame tokens 0–3 read the same frozen encoder features in every run, yet Vanilla s0 and s1 disagree on 1/3 of those hits. That disagreement comes from refitting the `pred` readout. These runs can't separate how much is the seed and how much is the different predictor features the probe was fit on. Either way, it is variation in the readout, not in the features being scored.

## 2. Features vs Δmass (keyframe level, seed-averaged)

| feature | how it was measured | videos (keyframes) per category | relation to Δmass |
|---|---|---|---|
| Occlusion length | annotated hidden span (frames), hidden keyframes per video | 1 / 2 / 3 / 4 / 5 / 6 hidden keyframes: 42 / 24 / 6 / 7 / 3 / 1 videos | ρ = −0.07, p = 0.36; no trend across 1–6 keyframes |
| Moving vs static target | copy-forward hit (does the query-frame centroid still fall in the occluder?) | still under occluder 47 (67) / not 55 (90) | ρ = −0.14, p = 0.07; if anything Perm is slightly worse when the target stays put |
| Occluder/container size | `chance` = occluder area fraction | continuous, 83 (157); tertiles 46 / 58 / 53 keyframes | ρ = −0.04, p = 0.62; flat across tertiles |
| Predicted vs context frame | `future` flag | context 37 (53) / future 78 (104) | context −0.009, future −0.017; not significant |
| Annotation kind | occl / contoccl / cont | 51 (62) / 34 (82) / 6 (13) | −0.009 / −0.018 / −0.015; Kruskal p = 0.68 |
| Source subset | Office / cup games / DAVIS+YT-VOS | 35 (69) / 14 (51) / 34 (37) | −0.021 / −0.014 / −0.001; Kruskal p = 0.71 |
| **Vanilla's own mass** | | continuous, 83 (157) | **ρ = −0.28, p < 0.001** |
| Object size | query-frame target mask area, fraction of image (median 0.6%) | continuous, 83 (157); tertiles 21 (51) / 23 (51) / 39 (55), smallest to largest | ρ = −0.08, p = 0.31; tertiles −0.005 / −0.016 / −0.021, Kruskal p = 0.23 |
| Fraction of object hidden | share of the query-frame target footprint covered by the occluder or container mask | none 44 (70) / partial 45 (57) / full 26 (30) | −0.002 / −0.027 / −0.017; Kruskal p = 0.18; ρ = −0.11, p = 0.18 |
| Occluder moved away from the target's start position | distance from the query-frame target centroid to the occluder centroid (fraction of image) | continuous, 82 (156); tertiles 31 (52) / 41 (52) / 37 (52) | ρ = +0.05, p = 0.54; tertiles −0.017 / −0.009 / −0.017 |
| Time since the target was last seen | frames from the query frame to the hidden keyframe (median 90) | continuous, 83 (157); tertiles 42 (44) / 40 (43) / 40 (70) | ρ = −0.01, p = 0.91 |
| Time until reappearance | frames from the hidden keyframe to the next annotated reappearance (only where one is annotated) | continuous, 39 (88) | ρ = −0.03, p = 0.77 |

Counts are videos, with hidden keyframes in parentheses. A video with several hidden keyframes can fall in more than one category, so per-row video counts can sum to more than 83.

The last five rows come from the Rubric masks (§4). For each of them, a bootstrap over videos (2,000 resamples, which accounts for keyframes from the same video being related) gives a 95% interval for ρ that includes 0. Averaged to one value per video, they also show no correlation (all |ρ| ≤ 0.10, p ≥ 0.40). The five consistent losers in §3 sit in the middle of every one of these ranges: small objects (0–3% of the image), 13–86% of the footprint covered, and occluders 0.12–0.25 of the image away from the start position.

A joint OLS on Δmass gives the same picture: Vanilla mass t = −4.3, occluder area t = +2.5 (once Vanilla's score is held fixed), and all other terms |t| < 2. With the seeds split so the noise is not shared, the Vanilla-score effect holds in one direction (Δmass s1 vs Vanilla s0: ρ = −0.23, p = 0.03) but not the other (ρ = −0.06, p = 0.60). So it is mostly a ceiling or regression-to-the-mean effect, not a property of the videos.

## 3. The few consistent losers

Perm is worse on hit in both seeds, and the Δmass agrees in sign:

| video | Δhit s0 / s1 | Δmass s0 / s1 |
|---|---|---|
| 10_confuse/confuse3 | −0.67 / −1.00 | −0.22 / −0.26 |
| ytvos_2019/val_1e0257109e | −1.00 / −0.67 | −0.32 / −0.33 |
| 2_teaduck/teaduck4_reveal | −0.33 / −0.50 | −0.10 / −0.14 |
| 9_bowlbox/manycont5_transfer | −0.33 / −0.33 | −0.07 / −0.05 |
| 5_bagmugduck/bagduck1_move | −0.25 / −0.08 | −0.14 / −0.08 |

Two other Office "reveal" clips (teaduck3_reveal, mugduck2_reveal) also lose on mass in both seeds. A tempting story is that Perm struggles with containers that are lifted or carried. But the clip with the largest Perm gain, pumpcookie1_reveal (+0.35), is also a "reveal". And when Office clips are split by motion words in the name (move / transfer / ball / confuse…), Perm does no worse on the motion clips than on the rest (Mann-Whitney p = 0.99). Five to seven videos out of 83 is about what chance gives, so this does not point to a mechanism.

## 4. How the mask features were computed

The Rubric data (the three TCOW zips from tcow.cs.columbia.edu, 0.54 GB unzipped) is now on the laptop at `~/datasets/tcow/rubric`. `vjepa_permanence/code/rubric_mask_features.py` reads only the masks, with no model rerun, and writes per-keyframe `object_area`, `frac_footprint_covered`, `occluder_centroid_shift`, `frames_since_query` and `frames_until_reappear` (saved here as `mask_feats.json`). All 157 hidden keyframes matched the real.json records on (video, frame, kind).

Rubric has no full-outline object masks at hidden frames. "Fraction hidden" is therefore the share of the target's query-frame footprint covered by the occluder at the hidden frame. That is accurate for a target that stays put but undercounts for one that moved, which is why 70 keyframes show 0. Likewise, "occluder moved away" measures where the occluder is, not where the hidden target is.

To make per-video conclusions possible at all, more probe seeds per predictor would do more than more predictor seeds. For example, fit 5 `pred` readouts with different seeds on each existing `predictor.pt` and average them. Alternatively, score every predictor with one fixed `pred` readout. Both need the EC2 GPU and the saved predictors. The fixed-readout option also separates the predictor's effect from the readout refit.


## Reproducing

```bash
python vjepa_permanence/code/rubric_mask_features.py --rubric ~/datasets/tcow/rubric --out results/perm_vs_vanilla_per_video/mask_feats.json   # optional; needs the Rubric data and cv2
python vjepa_permanence/code/perm_vs_vanilla_per_video.py   # numpy + scipy; prints every number above, writes per_video.csv
```

`per_video.csv` has one row per video: Δhit and Δmass for each seed, and Vanilla and Perm hit and mass.
