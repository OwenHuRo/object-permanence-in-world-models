#!/usr/bin/env bash
# Velocity probe on the AWS instance set up by aws/setup.sh (needs ~/perm/env.sh, Kubric train+val in $ROOT/data/kubric,
# and the frozen teacher probe in $ROOT/results, as for sweep_aws.sh). Runs in tmux so it survives an SSH drop.
#   bash vel_aws.sh                        # seeds 0,1
#   SEEDS=0,1,2 STOP_WHEN_DONE=1 bash vel_aws.sh
#   tmux attach -t velprobe    (detach: Ctrl-b d)      tail -f ~/perm/results/logs/velocity_probe.log
# Steps (each skips work that is already done):
#   1. vel_meta.py      Kubric 3D trajectories + camera for every prepared clip (CPU, a few minutes)
#   2. sweep_lambda.py  fine-tune Vanilla (lambda 0) and Perm-all (lambda 1) for each seed if their predictor.pt is missing
#                       (about 20 min per run on a g5)
#   3. vel_extract.py   pooled predictor features for the frozen predictor and every Vanilla / Perm / Perm-all run found
#   4. vel_probe.py     ridge probes, controls, bootstrap CIs -> $ROOT/results/velocity_probe/report/
set -euo pipefail
WORK=$HOME/perm
if [ -z "${IN_TMUX_VEL:-}" ]; then
  tmux new -d -s velprobe "IN_TMUX_VEL=1 SEEDS=${SEEDS:-0,1} STOP_WHEN_DONE=${STOP_WHEN_DONE:-0} bash $(readlink -f "$0"); echo 'velocity probe finished; press Enter'; read"
  echo "started tmux session 'velprobe'. Watch: tmux attach -t velprobe  or  tail -f $WORK/results/logs/velocity_probe.log"; exit 0
fi
source "$WORK/env.sh"
cd "$(dirname "$(readlink -f "$0")")"
SEEDS=${SEEDS:-0,1}
mkdir -p "$ROOT/results/logs"
LOG="$ROOT/results/logs/velocity_probe.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== velocity probe $(date)  seeds=$SEEDS"

python -u vel_meta.py --splits train,val

missing=0
for s in ${SEEDS//,/ }; do
  for tag in sweep_vanilla_lam0_s$s sweep_perm_all_lam1_s$s; do
    d="$ROOT/results/ft_$tag"
    if [ -f "$d/results.json" ] && [ ! -f "$d/predictor.pt" ]; then
      echo "!! $d has results.json but no predictor.pt; moving it aside so it is retrained"; mv "$d" "$d.nopredictor.$(date +%s)"
    fi
    [ -f "$d/predictor.pt" ] || missing=1
  done
done
if [ $missing = 1 ]; then
  python -u sweep_lambda.py --modes perm_all --lams 0,1 --seeds "$SEEDS" --skip_real --keep_going
fi

$RUNNER vel_extract.py --name none
for d in "$ROOT"/results/ft_sweep_vanilla_lam0_s* "$ROOT"/results/ft_sweep_perm_all_lam1_s* "$ROOT"/results/ft_sweep_perm_lam1_s*; do
  [ -f "$d/predictor.pt" ] || continue
  case "$d" in *.nopredictor.*) continue ;; esac
  $RUNNER vel_extract.py --name "$(basename "$d" | sed 's/^ft_//')" --run_dir "$d"
done

python -u vel_probe.py
echo "=== done $(date). Copy to the laptop: results/velocity_probe and data/kubric_meta (both small)"
if [ "${STOP_WHEN_DONE:-0}" = 1 ]; then echo "stopping instance in 2 min (Ctrl-C to cancel)"; sleep 120; sudo shutdown -h now; fi
