# V-JEPA 2 permanence probes, Wan knows-vs-shows, and permanence fine-tuning

This folder holds the code, results and draft report for three questions:

1. Does frozen V-JEPA 2 keep track of an object while it is hidden?
2. Does Wan2.1-VACE know where a hidden object is internally, and does it show the object in its generated frames?
3. Can a permanence loss on the V-JEPA 2 predictor repair this?

- `report/report.pdf` is the current draft. Red text marks parts still pending.
- `code/README.md` lists every command and the output it writes.
- `results/` holds per-token result files, summary JSONs and figures. Model weights and data are left out; the code regenerates them.

## Results so far (TCOW Kubric val, future tokens; hit = argmax patch lies on the object)

| Readout | Hidden hit | Strictly hidden hit |
|---|---|---|
| Frozen V-JEPA 2 encoder | 0.140 | 0.055 |
| Frozen V-JEPA 2 predictor | 0.122 | 0.089 |
| Copy last visible mask | 0.115 | 0.082 |
| Vanilla predictor fine-tune (3 seeds) | 0.168 ± 0.018 | 0.091 ± 0.015 |
| **Permanence fine-tune, hidden tokens (ours, 3 seeds)** | **0.303 ± 0.044** | **0.219 ± 0.052** |
| Permanence fine-tune, all tokens (ablation, 3 seeds) | 0.339 ± 0.022 | 0.288 ± 0.038 |
| Chance | 0.015 | 0.013 |

- **Frozen V-JEPA 2.** The probe finds hidden objects about 10× above chance. Copy-forward and the no-temporal-context controls do just as well.
- **Fine-tuning.** The permanence term roughly doubles the hidden-object hit rate of a probe trained from scratch on the new predictor. This holds on every seed. The ablation that applies the term to all tokens does a bit better than ours on every seed.
- **Real TCOW Rubric videos.** The gain does not transfer: on all 92 videos, vanilla fine-tuning is as good as ours.
- **Wan2.1-VACE** (600 train / 97 val clips). Probes on the DiT activations find visible objects (hit up to 0.46) but not hidden ones (0.07 at best, below copy-forward at 0.165). On hidden tokens, generated frames read out about as well as the real future (0.118 vs 0.137), and both sit at copy-forward level. So there is no "knows more than it shows" gap: the generator is no better than copying.
