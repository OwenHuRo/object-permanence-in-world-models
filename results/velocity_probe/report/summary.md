# Velocity probe on hidden Kubric val tokens

Rows: 937 train (hidden future tokens), 279 val hidden tokens. Subset sizes: all 279, moving 187, still 92, changed 243, age0 74, age1 59, age2 64, age3+ 82.

## vel_obj

Baselines (R², all / moving / changed): context encoder 0.077 / 0.073 / 0.076; oracle control 0.637 / 0.655 / 0.643; copy last-seen velocity -5.583 / -4.231 / -5.669.

| pool | subset | mode | seeds | R² | partial R² over control [95% CI] | partial over control + ctx | partial − Vanilla [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| pred_gt | all | Frozen | 1 | 0.128 | 0.001 [-0.041, 0.033] | 0.001 | -0.008 [-0.034, 0.013] |
| pred_gt | all | Vanilla | 2 | 0.091 | 0.009 [-0.012, 0.030] | 0.007 |  |
| pred_gt | all | Perm | 2 | 0.161 | 0.015 [-0.018, 0.043] | 0.012 | +0.005 [-0.019, 0.027] |
| pred_gt | all | Perm-all | 2 | 0.161 | 0.011 [-0.025, 0.042] | 0.011 | +0.002 [-0.027, 0.026] |
| pred_gt | moving | Frozen | 1 | 0.141 | -0.001 [-0.045, 0.035] | -0.003 | -0.005 [-0.033, 0.017] |
| pred_gt | moving | Vanilla | 2 | 0.124 | 0.003 [-0.019, 0.025] | 0.000 |  |
| pred_gt | moving | Perm | 2 | 0.176 | 0.013 [-0.020, 0.047] | 0.009 | +0.010 [-0.013, 0.031] |
| pred_gt | moving | Perm-all | 2 | 0.177 | 0.009 [-0.028, 0.046] | 0.007 | +0.006 [-0.022, 0.033] |
| pred_gt | changed | Frozen | 1 | 0.139 | 0.001 [-0.042, 0.036] | -0.000 | -0.007 [-0.035, 0.015] |
| pred_gt | changed | Vanilla | 2 | 0.111 | 0.008 [-0.013, 0.034] | 0.005 |  |
| pred_gt | changed | Perm | 2 | 0.172 | 0.013 [-0.019, 0.043] | 0.011 | +0.005 [-0.020, 0.027] |
| pred_gt | changed | Perm-all | 2 | 0.173 | 0.011 [-0.025, 0.046] | 0.010 | +0.003 [-0.025, 0.032] |
| pred_probe | all | Vanilla | 2 | 0.005 | 0.000 [-0.008, 0.007] | -0.001 |  |
| pred_probe | all | Perm | 2 | -0.007 | 0.005 [-0.012, 0.021] | 0.005 | +0.004 [-0.008, 0.017] |
| pred_probe | all | Perm-all | 2 | 0.011 | 0.004 [-0.009, 0.016] | 0.004 | +0.004 [-0.006, 0.015] |
| pred_probe | moving | Vanilla | 2 | -0.009 | -0.001 [-0.008, 0.005] | -0.002 |  |
| pred_probe | moving | Perm | 2 | -0.019 | 0.004 [-0.014, 0.018] | 0.002 | +0.004 [-0.008, 0.016] |
| pred_probe | moving | Perm-all | 2 | -0.001 | -0.000 [-0.013, 0.013] | -0.002 | +0.000 [-0.010, 0.012] |
| pred_probe | changed | Vanilla | 2 | 0.003 | -0.001 [-0.007, 0.005] | -0.002 |  |
| pred_probe | changed | Perm | 2 | -0.010 | 0.004 [-0.012, 0.019] | 0.004 | +0.004 [-0.008, 0.016] |
| pred_probe | changed | Perm-all | 2 | 0.008 | 0.005 [-0.007, 0.018] | 0.005 | +0.006 [-0.005, 0.017] |

## vel_app

Baselines (R², all / moving / changed): context encoder 0.070 / 0.070 / 0.066; oracle control 0.657 / 0.652 / 0.652.

| pool | subset | mode | seeds | R² | partial R² over control [95% CI] | partial over control + ctx | partial − Vanilla [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| pred_gt | all | Frozen | 1 | 0.102 | 0.019 [-0.000, 0.038] | 0.018 | +0.010 [-0.010, 0.030] |
| pred_gt | all | Vanilla | 2 | 0.072 | 0.009 [-0.022, 0.040] | 0.008 |  |
| pred_gt | all | Perm | 2 | 0.140 | 0.011 [-0.025, 0.045] | 0.010 | +0.002 [-0.023, 0.025] |
| pred_gt | all | Perm-all | 2 | 0.132 | 0.011 [-0.016, 0.037] | 0.008 | +0.002 [-0.023, 0.028] |
| pred_gt | moving | Frozen | 1 | 0.121 | 0.019 [-0.000, 0.041] | 0.020 | +0.009 [-0.012, 0.032] |
| pred_gt | moving | Vanilla | 2 | 0.099 | 0.010 [-0.025, 0.044] | 0.010 |  |
| pred_gt | moving | Perm | 2 | 0.158 | 0.015 [-0.024, 0.051] | 0.016 | +0.005 [-0.021, 0.028] |
| pred_gt | moving | Perm-all | 2 | 0.156 | 0.014 [-0.012, 0.041] | 0.013 | +0.004 [-0.024, 0.031] |
| pred_gt | changed | Frozen | 1 | 0.111 | 0.019 [-0.000, 0.039] | 0.018 | +0.010 [-0.011, 0.031] |
| pred_gt | changed | Vanilla | 2 | 0.085 | 0.009 [-0.020, 0.043] | 0.009 |  |
| pred_gt | changed | Perm | 2 | 0.149 | 0.012 [-0.026, 0.047] | 0.011 | +0.003 [-0.024, 0.025] |
| pred_gt | changed | Perm-all | 2 | 0.145 | 0.011 [-0.018, 0.036] | 0.009 | +0.002 [-0.024, 0.028] |
| pred_probe | all | Vanilla | 2 | -0.001 | 0.003 [-0.004, 0.010] | 0.001 |  |
| pred_probe | all | Perm | 2 | -0.004 | 0.005 [-0.019, 0.028] | 0.000 | +0.002 [-0.016, 0.020] |
| pred_probe | all | Perm-all | 2 | -0.005 | 0.005 [-0.010, 0.021] | 0.002 | +0.002 [-0.009, 0.015] |
| pred_probe | moving | Vanilla | 2 | 0.001 | 0.003 [-0.004, 0.011] | 0.002 |  |
| pred_probe | moving | Perm | 2 | 0.000 | 0.012 [-0.007, 0.033] | 0.008 | +0.009 [-0.006, 0.025] |
| pred_probe | moving | Perm-all | 2 | 0.000 | 0.009 [-0.003, 0.021] | 0.007 | +0.005 [-0.003, 0.016] |
| pred_probe | changed | Vanilla | 2 | -0.002 | 0.003 [-0.004, 0.009] | 0.001 |  |
| pred_probe | changed | Perm | 2 | -0.004 | 0.006 [-0.016, 0.025] | 0.002 | +0.003 [-0.015, 0.018] |
| pred_probe | changed | Perm-all | 2 | -0.003 | 0.007 [-0.009, 0.021] | 0.003 | +0.003 [-0.008, 0.016] |

## cam_vel

Baselines (R², all / moving / changed): context encoder 0.114 / 0.140 / 0.099; oracle control 1.000 / 1.000 / 1.000.

| pool | subset | mode | seeds | R² | partial R² over control [95% CI] | partial over control + ctx | partial − Vanilla [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| pred_gt | all | Frozen | 1 | 0.192 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | all | Vanilla | 2 | 0.412 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | all | Perm | 2 | 0.231 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | all | Perm-all | 2 | 0.096 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | moving | Frozen | 1 | 0.193 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | moving | Vanilla | 2 | 0.394 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | moving | Perm | 2 | 0.185 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | moving | Perm-all | 2 | 0.082 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | changed | Frozen | 1 | 0.158 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | changed | Vanilla | 2 | 0.385 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | changed | Perm | 2 | 0.196 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_gt | changed | Perm-all | 2 | 0.072 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | all | Vanilla | 2 | 0.248 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | all | Perm | 2 | 0.291 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | all | Perm-all | 2 | 0.100 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_probe | moving | Vanilla | 2 | 0.212 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | moving | Perm | 2 | 0.281 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_probe | moving | Perm-all | 2 | 0.115 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_probe | changed | Vanilla | 2 | 0.208 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | changed | Perm | 2 | 0.266 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | changed | Perm-all | 2 | 0.076 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |

## pos_cam

Baselines (R², all / moving / changed): context encoder 0.573 / 0.542 / 0.543; oracle control 1.000 / 1.000 / 1.000.

| pool | subset | mode | seeds | R² | partial R² over control [95% CI] | partial over control + ctx | partial − Vanilla [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|
| pred_gt | all | Frozen | 1 | 0.726 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | all | Vanilla | 2 | 0.703 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | all | Perm | 2 | 0.758 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | all | Perm-all | 2 | 0.769 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | moving | Frozen | 1 | 0.698 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | moving | Vanilla | 2 | 0.685 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | moving | Perm | 2 | 0.725 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | moving | Perm-all | 2 | 0.740 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | changed | Frozen | 1 | 0.704 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | changed | Vanilla | 2 | 0.680 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_gt | changed | Perm | 2 | 0.733 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_gt | changed | Perm-all | 2 | 0.744 | -0.000 [-0.000, -0.000] | -0.000 | +0.000 [-0.000, 0.000] |
| pred_probe | all | Vanilla | 2 | 0.318 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | all | Perm | 2 | 0.392 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | all | Perm-all | 2 | 0.397 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | moving | Vanilla | 2 | 0.209 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | moving | Perm | 2 | 0.280 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | moving | Perm-all | 2 | 0.294 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | changed | Vanilla | 2 | 0.249 | -0.000 [-0.000, -0.000] | -0.000 |  |
| pred_probe | changed | Perm | 2 | 0.318 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
| pred_probe | changed | Perm-all | 2 | 0.333 | -0.000 [-0.000, -0.000] | -0.000 | -0.000 [-0.000, 0.000] |
