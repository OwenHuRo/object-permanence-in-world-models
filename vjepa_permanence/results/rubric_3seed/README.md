# Real-video (TCOW Rubric) results behind report Table 2

These are per-keyframe predictions on the 92 Rubric videos: the frozen encoder, single-chunk control and frozen predictor in `exp_real_frozen.json`, and each fine-tuned predictor (vanilla, perm, perm_all; seeds 0, 1, 2) in `exp_real_ft_<mode>_lam1.0[_s<seed>].json`. All were produced in one evaluation run (`code/colab_run.sh`, Google Colab L4, Dec 12 2026).

Rebuild Table 2 (seed means, paired differences and 95% video-bootstrap intervals) on a CPU in about a minute:

```bash
pip install numpy
python vjepa_permanence/code/real_seeds.py vjepa_permanence/results/rubric_3seed
```

The `ROW` lines are the table rows and `COPY` gives the copy-forward and chance baselines.

The older `../exp_real_*.json` files are from an earlier seed-0 evaluation and are kept for reference.
