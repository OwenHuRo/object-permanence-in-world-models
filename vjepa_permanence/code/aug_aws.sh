#!/usr/bin/env bash
# Augmented-teacher experiment on the AWS instance set up by aws/setup.sh (needs ~/perm/env.sh and Kubric train+val;
# Rubric is downloaded here if missing). Does a teacher probe trained on varied data make the perm loss transfer to
# real video? Runs in tmux so it survives an SSH drop. Each step skips work that is already done.
#   bash aug_aws.sh                                   # seeds 0,1,2; stops after step 2 if the teacher fails the gate
#   SEEDS=0,1,2,3 STOP_WHEN_DONE=1 bash aug_aws.sh
#   FORCE_SWEEP=1 bash aug_aws.sh                     # run the sweep even if the new teacher fails the gate
#   VIEWS=6 TEACHER_ARGS="--crop_min 0.5" bash aug_aws.sh       # other augmentation settings (new teacher file name!)
#   FT_ARGS / REAL_ARGS are passed to exp_finetune.py / exp_real.py (CPU smoke test: see the code README)
#   tmux attach -t augteacher   (detach: Ctrl-b d)    tail -f ~/perm/results/logs/aug_teacher.log
# Steps:
#   1. train_teacher.py  enc probe on all train clips x VIEWS (1 clean + VIEWS-1 flipped / cropped / colour-jittered),
#                        scored on clean Kubric val -> results/$TEACHER(.json)                  (est. 25-35 min on a g5)
#   2. exp_real.py       the new teacher on the frozen encoder, on Rubric -> results/teacher_aug_real.json.
#                        Gate: its hidden hit must beat copy-forward (0.427). The old teacher scores 0.408 here.
#   3. sweep_lambda.py   prefix "aug": Perm lambda=0.1 with the new teacher, and lambda=0 (Vanilla) as the baseline, for
#                        each seed, each with its Rubric eval. Vanilla never uses the teacher, so the lambda sweep's
#                        ft_sweep_vanilla_lam0_s* runs are linked in as ft_aug_vanilla_lam0_s* and not retrained;
#                        only missing seeds train.                              (about 20 min per fine-tune + Rubric eval)
#   4. sweep_report.py --prefix aug -> results/aug_report/
set -euo pipefail
WORK=$HOME/perm
if [ -z "${IN_TMUX_AUG:-}" ]; then
  tmux new -d -s augteacher "IN_TMUX_AUG=1 SEEDS=${SEEDS:-0,1,2} VIEWS=${VIEWS:-4} LAM=${LAM:-0.1} TEACHER=${TEACHER:-teacher_aug_probes.pt} TEACHER_ARGS='${TEACHER_ARGS:-}' FT_ARGS='${FT_ARGS:-}' REAL_ARGS='${REAL_ARGS:-}' FORCE_SWEEP=${FORCE_SWEEP:-0} STOP_WHEN_DONE=${STOP_WHEN_DONE:-0} bash $(readlink -f "$0"); echo 'aug teacher finished; press Enter'; read"
  echo "started tmux session 'augteacher'. Watch: tmux attach -t augteacher  or  tail -f $WORK/results/logs/aug_teacher.log"; exit 0
fi
source "$WORK/env.sh"
cd "$(dirname "$(readlink -f "$0")")"
SEEDS=${SEEDS:-0,1,2}; VIEWS=${VIEWS:-4}; LAM=${LAM:-0.1}; TEACHER=${TEACHER:-teacher_aug_probes.pt}
R="$ROOT/results"; T="$R/$TEACHER"; REAL="$R/${TEACHER%.pt}_real.json"
mkdir -p "$R/logs"
exec > >(tee -a "$R/logs/aug_teacher.log") 2>&1
echo "=== aug teacher $(date)  seeds=$SEEDS views=$VIEWS lam=$LAM teacher=$T args='${TEACHER_ARGS:-}'"
finish() { if [ "${STOP_WHEN_DONE:-0}" = 1 ]; then echo "stopping instance in 2 min (Ctrl-C to cancel)"; sleep 120; sudo shutdown -h now; fi; }

if [ ! -d "$ROOT/data/rubric" ]; then          # TCOW Rubric real videos (~0.56 GB), as in sweep_aws.sh
  mkdir -p "$ROOT/data/rubric_zip" "$ROOT/data/rubric"
  for f in rubric_office_v2 rubric_cup_games_v2 rubric_dav_ytb_v2; do
    curl -sSL -o "$ROOT/data/rubric_zip/$f.zip" "https://tcow.cs.columbia.edu/full_data_download_v2/$f.zip"
    unzip -qo "$ROOT/data/rubric_zip/$f.zip" -d "$ROOT/data/rubric"
  done
fi

# 1. teacher
if [ ! -f "$T" ]; then
  $RUNNER train_teacher.py --views "$VIEWS" --cache "$SCRATCH/teacher_aug_cache" --out "$T" ${TEACHER_ARGS:-}
else echo "teacher exists: $T"; fi

# 2. real-video check of the teacher alone
if [ ! -f "$REAL" ]; then
  $RUNNER exp_real.py --probes "$T" --out "$REAL.tmp" ${REAL_ARGS:-} && mv "$REAL.tmp" "$REAL"
fi
PASS=$(python - "$REAL" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["summary"]["enc"]
print(f"new teacher on Rubric (frozen encoder): hidden hit {s['hit']:.3f}  mass {s['mass']:.3f}  "
      f"copy-forward {s['hit_copy']:.3f}  chance {s['chance']:.3f}  (old teacher: hit 0.408)", file=sys.stderr)
print(int(s["hit"] > s["hit_copy"]))
PY
)
if [ "$PASS" != 1 ] && [ "${FORCE_SWEEP:-0}" != 1 ]; then
  echo "new teacher does not beat copy-forward on Rubric: stopping before the fine-tunes (FORCE_SWEEP=1 to run them anyway)"
  finish; exit 0
fi

# 3. fine-tunes + Rubric evals. Reuse the lambda sweep's Vanilla runs (teacher-independent) where they are complete.
for d in "$R"/ft_sweep_vanilla_lam0_s*; do
  [ -f "$d/results.json" ] && [ -f "$d/real.json" ] || continue
  l="$R/ft_aug_vanilla_lam0_s${d##*_s}"
  [ -e "$l" ] || { ln -s "$d" "$l"; echo "linked $l -> $d"; }
done
set +e
python -u sweep_lambda.py --runner "$RUNNER" --accum "$ACCUM" --probes "$T" --prefix aug --lams "0,$LAM" --seeds "$SEEDS" --keep_going \
  --ft_args "${FT_ARGS:-}" --real_args "${REAL_ARGS:-}"
python sweep_report.py --prefix aug
set -e
echo "=== done $(date). Copy to the laptop: results/aug_report, results/${TEACHER%.pt}.json, $REAL, results/ft_aug_*/{*.json,*.csv}"
finish
