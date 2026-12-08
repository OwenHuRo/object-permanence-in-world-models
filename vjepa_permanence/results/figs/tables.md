## Fine-tune comparison (fresh probe, future tokens, hit; mean over seeds, 95% clip-bootstrap CI)

| Predictor | seeds | visible | hidden | strictly hidden |
|---|---|---|---|---|
| No fine-tune | 1 | 0.209 [0.121, 0.307] | 0.122 [0.066, 0.185] | 0.096 [0.040, 0.164] |
| Vanilla (L_pred) | 3 | 0.374 [0.246, 0.509] | 0.168 [0.094, 0.250] | 0.091 [0.032, 0.173] |
| Ours (+perm, hidden) | 3 | 0.378 [0.204, 0.557] | 0.303 [0.175, 0.429] | 0.219 [0.088, 0.385] |
| Ablation (+perm, all) | 3 | 0.412 [0.258, 0.579] | 0.339 [0.236, 0.450] | 0.288 [0.158, 0.430] |
| *Copy last mask* | – | 0.939 [0.879, 0.989] | 0.115 [0.066, 0.173] | 0.082 [0.031, 0.149] |
| *Frozen encoder* | – | 0.480 [0.362, 0.589] | 0.140 [0.095, 0.192] | 0.055 [0.022, 0.094] |
| *Chance* | – | 0.017 [0.013, 0.021] | 0.015 [0.013, 0.017] | 0.013 [0.011, 0.015] |

## Frozen V-JEPA 2 probes (future tokens, hit)

| Readout | visible | hidden | strictly hidden |
|---|---|---|---|
| enc | 0.480 [0.362, 0.589] | 0.140 [0.095, 0.192] | 0.055 [0.022, 0.094] |
| single | 0.432 [0.312, 0.548] | 0.133 [0.085, 0.186] | 0.062 [0.018, 0.114] |
| shuf | 0.432 [0.313, 0.546] | 0.136 [0.087, 0.195] | 0.055 [0.018, 0.099] |
| pred | 0.196 [0.108, 0.289] | 0.122 [0.069, 0.188] | 0.089 [0.032, 0.159] |
| enc_probe_on_pred | 0.155 [0.088, 0.230] | 0.093 [0.045, 0.151] | 0.075 [0.030, 0.132] |
| copy | 0.939 [0.879, 0.989] | 0.115 [0.066, 0.173] | 0.082 [0.031, 0.149] |
| chance | 0.017 [0.013, 0.021] | 0.015 [0.013, 0.017] | 0.013 [0.011, 0.015] |

- ft_none_lam1.0: L_pred val before 0.5786 -> after 0.5786

- ft_perm_all_lam1.0: L_pred val before 0.5786 -> after 0.5588

- ft_perm_all_lam1.0_s1: L_pred val before 0.5785 -> after 0.5586

- ft_perm_all_lam1.0_s2: L_pred val before 0.5785 -> after 0.5585

- ft_perm_lam1.0: L_pred val before 0.5786 -> after 0.5587

- ft_perm_lam1.0_s1: L_pred val before 0.5785 -> after 0.5579

- ft_perm_lam1.0_s2: L_pred val before 0.5785 -> after 0.5573

- ft_perm_lam3.0: L_pred val before 0.5786 -> after 0.5669

- ft_vanilla_lam1.0: L_pred val before 0.5786 -> after 0.5221

- ft_vanilla_lam1.0_s1: L_pred val before 0.5785 -> after 0.5218

- ft_vanilla_lam1.0_s2: L_pred val before 0.5785 -> after 0.5219

## Real videos (TCOW rubric; hidden-snitch hit / mass, copy-forward and chance)

- exp_real_frozen_local.json: enc: hit 0.395, iou 0.177 (copy 0.427, chance 0.104, n 157); pred: hit 0.357, iou 0.059 (copy 0.427, chance 0.104, n 157); single: hit 0.382, iou 0.178 (copy 0.427, chance 0.104, n 157)
- exp_real_ft_perm_all_lam1.0.json: enc: hit 0.395, iou 0.177 (copy 0.427, chance 0.104, n 157); pred: hit 0.439, iou 0.063 (copy 0.427, chance 0.104, n 157)
- exp_real_ft_perm_lam1.0.json: enc: hit 0.395, iou 0.177 (copy 0.427, chance 0.104, n 157); pred: hit 0.439, iou 0.068 (copy 0.427, chance 0.104, n 157)
- exp_real_ft_vanilla_lam1.0.json: enc: hit 0.395, iou 0.177 (copy 0.427, chance 0.104, n 157); pred: hit 0.503, iou 0.066 (copy 0.427, chance 0.104, n 157)
- exp_real_vitl.json: enc: hit 0.414, iou 0.180 (copy 0.427, chance 0.104, n 157); pred: hit 0.357, iou 0.059 (copy 0.427, chance 0.104, n 157); single: hit 0.420, iou 0.171 (copy 0.427, chance 0.104, n 157)
