# Probing and repairing object permanence in video world models — code

Everything in the report can be reproduced with the scripts below. GPU jobs ran on Columbia's Insomnia
cluster: one 48 GB GPU per job (A6000, L40, L40S or H100). The probing and figure scripts also run on
a Mac (Apple's MPS backend) or a CPU.

## Setup
```bash
uv venv -p 3.11 venv && source venv/bin/activate
uv pip install torch==2.6.0 torchvision==0.21.0 "transformers>=4.53" accelerate av opencv-python-headless \
    remotezip requests pillow numpy scipy matplotlib tqdm diffusers sentencepiece ftfy
export ROOT=/path/to/workdir        # data/ and results/ live under here
export HF_HOME=$ROOT/hf             # V-JEPA 2 and Wan2.1-VACE weights are downloaded here
```
On Slurm, `env.sh` builds this environment on node-local disk, and `run.sbatch <script> [args]` runs any
script below on one GPU.

## Data (`prep.sbatch`)
* **TCOW Kubric** (synthetic, amodal masks): `prep_kubric.py` streams the official zips and keeps
  256² RGB plus per-object amodal masks and visibility. Train scenes 0000–0999 and 3000–3599 (two
  prep jobs, `prep.sbatch` and `prep2.sbatch`) and val scenes 3600–3799 give 1,583 and 199 videos (about 8.6 GB),
  which yield 1,210 train and 152 val clips.
* **TCOW Rubric** (real; 92 annotated videos, about 0.56 GB): unzipped from `tcow.cs.columbia.edu`.
  `rubric.py` parses the query, occluder, container and reappearance annotations.

## Experiments
| Report section | Command | Output in `$ROOT/results/` |
|---|---|---|
| §4.1 frozen V-JEPA 2 probes (Table 1) | `python exp_probe.py` | `exp_probe_vitl.json`, `_tokens.npz`, `_probes.pt` |
| §4.1 real-video transfer (Table 2) | `python exp_real.py --probes results/exp_probe_vitl_probes.pt` | `exp_real_vitl.json` |
| §4.2 generator knows vs. shows (Table 3) | `python exp_gen.py --phase extract --shard i --nshards 6` for each i, then `python exp_gen.py --phase analyze --nshards 6` | `exp_gen_wan.json`, `_tokens.npz`, `_videos/` |
| §4.3 fine-tuning (Table 4, Fig. 2) | `python exp_finetune.py --mode {none,vanilla,perm,perm_all} --lam 1 --seed {0,1,2} --probes results/exp_probe_vitl_probes.pt` | `ft_<mode>_lam<λ>[_s<seed>]/` |
| §4.3 real-video eval of fine-tuned predictors | `python exp_real.py --predictor results/ft_<tag>/predictor.pt --probes results/ft_<tag>/probes.pt --out results/exp_real_ft_<tag>.json` | `exp_real_ft_<tag>.json` |
| Figures and tables | `python figs.py results/`, `python figs_qual.py results/ 000 001`, `python figs_xmodel.py results/` (cross-model bars; needs `results/cross_model/table4_summary.csv` from branch `experiment/kubric-cross-model-generality`), `python figs_owen.py results/` (re-crops `reappearance_controls.png` from branch `experiment/wan-reappearance-03670` into `results/owen_03670/`) | `results/figs/` |

Runtimes on one L40S: `exp_probe` takes about 1 h; each fine-tune 1–1.7 h; each generator extraction
shard about 1 h per 75 clips; `exp_real` about 45 min.

## Files
* `common.py`: V-JEPA 2 wrapper with a leak-free context encoder (`predict_noleak`), Kubric clip
  selection, the query-conditioned probe (`QueryProbe`), and the IoU and hit metrics.
* `exp_probe.py`: feature caching, probe training (balanced BCE + Dice on visible tokens, then threshold
  calibration), the copy-forward, single-chunk and shuffled controls, and the occlusion-age breakdown.
* `exp_finetune.py`: predictor-only fine-tuning (Algorithm 1) and the fresh-probe evaluation.
* `exp_gen.py`: Wan2.1-VACE continuation, DiT activation probes ("knows"), and the V-JEPA probe on
  generated frames ("shows").
* `exp_real.py`, `rubric.py`: zero-shot evaluation on the real TCOW Rubric videos.
* `gen_diag.py`, `smoke.py`, `inspect_src.py`: diagnostics used during development.
