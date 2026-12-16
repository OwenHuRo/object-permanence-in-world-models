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
  256² RGB plus per-object amodal masks and visibility. Train scenes 3000–3599 and val scenes 3600–3799
  give 1,582 and 200 videos (about 8.6 GB).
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
| Figures and tables | `python figs.py results/`, `python figs_qual.py results/ 000 001`, `python figs_owen.py results/` (re-crops `reappearance_controls.png` from branch `experiment/wan-reappearance-03670` into `results/owen_03670/`) | `results/figs/` |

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

## λ sweep: does a lighter permanence loss transfer better to real video?
`sweep_lambda.py` fine-tunes the predictor for each (mode, λ, seed) and then runs `exp_real.py` on it, one run at a
time; `sweep_report.py` turns the results into loss curves, a Kubric-vs-Rubric table and a hit-vs-λ plot.

* Defaults: mode `perm`, λ ∈ {0, 0.1, 0.3, 1.0}, seeds {0, 1}; all configurable (`--modes perm,perm_all --lams ... --seeds ...`).
  λ = 0 is plain predictor fine-tuning and runs once per seed, shared by every mode.
* Each run writes `results/ft_sweep_<mode>_lam<λ>_s<seed>/` with `train_log.csv` (every optimizer step: `lpred`,
  `lperm_raw`, `lperm_weighted` = λ·raw, `lperm_hid`, `lperm_all`, `loss_total`, `lr`, `grad_norm`), `val_log.csv`
  (the same losses on Kubric val before training and after each epoch), `results.json` (Kubric metrics) and
  `real.json` (Rubric metrics). `exp_finetune.py` writes the two CSVs for every run, not only in the sweep.
* The sweep is resumable: finished training or evaluation steps are skipped. `--dry_run` prints the plan.
* `python sweep_report.py` writes `results/sweep_report/`: `runs.csv`, `summary.csv`/`summary.md`
  (mean ± sd over seeds: Kubric hidden / strict hit, Rubric hidden hit and mass, val L_pred), `losses_<mode>.png`
  and `hits_vs_lambda.png`.

Cost: 8 runs at the defaults, each a fine-tune (2.5–4 h on an A10G) plus a Rubric eval (about 1 h): roughly
30–40 GPU-hours, about $30–40 on a g5.xlarge (the instance can be stopped and the sweep resumed).

**AWS** (instance from the project's `aws/` scripts): copy this branch instead of `main`,
`git archive --format=tar.gz -o /tmp/repo.tar.gz experiment/perm-lambda-sweep`, run `setup.sh` on it, run `prep-val`
and `prep-train`, then `STOP_WHEN_DONE=1 bash ~/repo/vjepa_permanence/code/sweep_aws.sh` (downloads Rubric if missing;
runs in tmux).

Frozen teacher probes: the sweep uses `results/exp_probe_vitl_probes.pt` or Aman's `results/probes_v2.pt`. If neither
is there, it first runs `exp_probe.py` with its default config to train `exp_probe_vitl_probes.pt` (about 2–3 h and a
~22 GB feature cache in `$SCRATCH`; adds about $3 on a g5), then continues. Numbers then come from your own probes, so
they can differ slightly from runs that used `probes_v2.pt`.
**Colab / Slurm**: `export ROOT=... ACCUM=2` and `python sweep_lambda.py --probes $ROOT/results/probes_v2.pt`, then
`python sweep_report.py`.

**CPU smoke test** (tiny random model and synthetic data, about a minute, numbers are meaningless):
```bash
export ROOT=/tmp/perm_smoke && python make_smoke_data.py
python sweep_lambda.py --lams 0,0.3 --seeds 0,1 --probes $ROOT/results/smoke_probes.pt \
    --ft_args "--model $ROOT/models/vjepa2-tiny --epochs 2 --bs 2 --workers 0 --probe_epochs 1 --log_every 1" \
    --real_args "--model $ROOT/models/vjepa2-tiny"
python sweep_report.py --smooth 2
```
