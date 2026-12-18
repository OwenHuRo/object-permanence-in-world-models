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
| §4.5 real-video eval of fine-tuned predictors (Table 2, fine-tuned rows) | `python exp_real.py --predictor results/ft_<tag>/predictor.pt --probes results/ft_<tag>/probes.pt --out results/exp_real_ft_<tag>.json` for every mode and seed (`colab_run.sh` and `real_multi.sbatch` run them all), then `python real_seeds.py results/` for the seed means and video-bootstrap CIs (the exact files behind Table 2 are in `results/rubric_3seed/`; `python real_seeds.py ../results/rubric_3seed` rebuilds the table without a GPU) | `exp_real_ft_<tag>.json` |
| §4.5 and Appendix C: λ sweep | `python sweep_lambda.py --probes results/probes_v2.pt`, then `python sweep_report.py` (see below) | `ft_sweep_*/`, `sweep_report/` |
| §4.4 and Table 5: moving targets, constant velocity, displacement | see `occlusion_motion_analysis/` and `image_displacement/` at the repo root (CPU only, from archived scores) | |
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
* `train_teacher.py`, `aug_aws.sh` (and `AugKubricClips` in `common.py`): teacher probe trained on augmented Kubric (see below).
* `vel_meta.py`, `vel_extract.py`, `vel_probe.py`, `vel_aws.sh`: velocity probe on hidden tokens (see [`velocity_probe/README.md`](../../velocity_probe/README.md)).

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
`git archive --format=tar.gz -o /tmp/repo.tar.gz experiment/perm-lambda-sweep`, run `setup.sh` on it, put a frozen
probe file in `~/perm/results/`, run `prep-val` and `prep-train`, then
`STOP_WHEN_DONE=1 bash ~/repo/vjepa_permanence/code/sweep_aws.sh` (downloads Rubric if missing; runs in tmux).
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

## Augmented teacher: does a teacher trained on varied data make the permanence loss transfer?
In the λ sweep, Perm raised Kubric hidden hit but left Rubric at about copy-forward (0.427). One reading is that the
frozen teacher probe encodes a Kubric-specific target. This experiment retrains only the teacher, on more varied data,
and repeats Perm λ = 0.1 against the Vanilla (λ = 0) runs.

* `AugKubricClips` (`common.py`): each train clip appears `--views` times, once as is and otherwise with one random
  horizontal flip, square crop (side 0.6–1 of the frame, resized back) and colour jitter (brightness, contrast,
  saturation ±0.3, hue ±0.05) applied to every frame and to the target's amodal masks. A crop that breaks the clip
  selection rule (target visible and large enough at token 0, hidden later) is redrawn. Kubric's visibility fractions
  are kept. No synthetic occluders yet.
* `train_teacher.py`: caches encoder features only (about 4 MB per view, so about 8 GB for 4 views) and fits the
  `enc` probe with `exp_probe.py`'s `train_probe` + `calibrate`, unchanged. It scores on unaugmented Kubric val and
  writes `results/teacher_aug_probes.pt` (`{"enc": ...}`, loadable by `exp_finetune.py` and `exp_real.py`) and `.json`.
* `aug_aws.sh` (AWS, tmux session `augteacher`, log `results/logs/aug_teacher.log`):
  1. trains the teacher (all train clips × `VIEWS=4`);
  2. scores it on Rubric with the frozen encoder (`exp_real.py`, the `enc` row; the old teacher gets 0.408) and
     stops there unless it beats copy-forward (`FORCE_SWEEP=1` overrides);
  3. runs `sweep_lambda.py --prefix aug --lams 0,0.1 --seeds $SEEDS` (default 0,1,2) with the new teacher. Vanilla
     does not use the teacher, so complete `ft_sweep_vanilla_lam0_s*` runs are linked in as `ft_aug_vanilla_lam0_s*`
     and only missing seeds train;
  4. `sweep_report.py --prefix aug` writes `results/aug_report/`.

  `STOP_WHEN_DONE=1 bash ~/repo/vjepa_permanence/code/aug_aws.sh`. Estimated cost on a g5.xlarge with the data
  already prepared: teacher 25–35 min (estimate), each fine-tune about 20 min plus its Rubric eval; seeds 0,1,2 with
  the sweep's two Vanilla runs present means 4 fine-tunes. The Rubric numbers use the fresh probe fit on the
  fine-tuned predictor (unaugmented Kubric), as in the sweep, so only the training signal differs from the sweep.
  The report's teacher-probe Kubric column is not comparable between reused and newly trained Vanilla runs, since
  each reports the teacher it was run with.

CPU smoke test (after `make_smoke_data.py`; `HOME` points at a folder holding `perm/env.sh` with `ROOT`, `SCRATCH`,
`RUNNER=python`, `ACCUM=1`):
```bash
M="--model $ROOT/models/vjepa2-tiny"
IN_TMUX_AUG=1 VIEWS=3 SEEDS=0,1 FORCE_SWEEP=1 TEACHER_ARGS="$M --epochs 1 --bs 2 --workers 0" \
  FT_ARGS="$M --epochs 1 --bs 2 --workers 0 --probe_epochs 1" REAL_ARGS="$M" bash aug_aws.sh
```
