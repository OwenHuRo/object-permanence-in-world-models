#!/usr/bin/env bash
# Run the lambda sweep on the AWS instance set up by aws/setup.sh (needs ~/perm/env.sh and Kubric train+val; Rubric is
# downloaded here if missing). If ~/perm/results has no frozen probe file (exp_probe_vitl_probes.pt or probes_v2.pt),
# the sweep trains one first with exp_probe.py (about 2-3 h on a g5). Runs in tmux so it survives an SSH drop; all args
# go to sweep_lambda.py.
#   bash sweep_aws.sh                                     # perm, lambdas 0,0.1,0.3,1.0, seeds 0,1
#   STOP_WHEN_DONE=1 bash sweep_aws.sh --modes perm,perm_all
#   tmux attach -t sweep        (detach: Ctrl-b d)        tail -f ~/perm/results/logs/sweep.log
set -euo pipefail
WORK=$HOME/perm
if [ -z "${IN_TMUX_SWEEP:-}" ]; then
  tmux new -d -s sweep "IN_TMUX_SWEEP=1 STOP_WHEN_DONE=${STOP_WHEN_DONE:-0} bash $(readlink -f "$0") $(printf '%q ' "$@"); echo 'sweep finished; press Enter'; read"
  echo "started tmux session 'sweep'. Watch: tmux attach -t sweep  or  tail -f $WORK/results/logs/sweep.log"; exit 0
fi
source "$WORK/env.sh"
cd "$(dirname "$(readlink -f "$0")")"
mkdir -p "$ROOT/results/logs"
if [ ! -d "$ROOT/data/rubric" ]; then          # TCOW Rubric real videos (~0.56 GB), as in colab_run.sh
  mkdir -p "$ROOT/data/rubric_zip" "$ROOT/data/rubric"
  for f in rubric_office_v2 rubric_cup_games_v2 rubric_dav_ytb_v2; do
    curl -sSL -o "$ROOT/data/rubric_zip/$f.zip" "https://tcow.cs.columbia.edu/full_data_download_v2/$f.zip"
    unzip -qo "$ROOT/data/rubric_zip/$f.zip" -d "$ROOT/data/rubric"
  done
fi
set +e
python -u sweep_lambda.py --runner "$RUNNER" --accum "$ACCUM" "$@" 2>&1 | tee -a "$ROOT/results/logs/sweep.log"
python sweep_report.py 2>&1 | tee -a "$ROOT/results/logs/sweep.log"
if [ "${STOP_WHEN_DONE:-0}" = 1 ]; then echo "stopping instance in 2 min (Ctrl-C to cancel)"; sleep 120; sudo shutdown -h now; fi
