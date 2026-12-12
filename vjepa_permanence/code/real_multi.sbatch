#!/bin/bash
# Real-video (TCOW Rubric) eval for several predictors in one job.
# sbatch -J perm-real-<name> real_multi.sbatch <tag> [<tag> ...]
#   tag "frozen"       -> frozen V-JEPA 2 predictor, probes_v2.pt  -> results/exp_real_frozen.json
#   tag "<mode>_lam1.0[_sN]" -> results/ft_<tag>/predictor.pt + probes.pt -> results/exp_real_ft_<tag>.json
#SBATCH -A edu
#SBATCH -p short,burst
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /insomnia001/depts/edu/users/au2327/permanence/logs/%x-%j.out
#SBATCH --exclude=ins001,ins046,ins047,ins058,ins082,ins084,ins090,ins092,ins095
source /etc/profile
R=/insomnia001/depts/edu/users/au2327/permanence/results
cd /insomnia001/depts/edu/users/au2327/permanence/code
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for tag in "$@"; do
  if [ "$tag" = frozen ]; then
    out=$R/exp_real_frozen.json; args=(--probes $R/probes_v2.pt)
  else
    out=$R/exp_real_ft_$tag.json; args=(--predictor $R/ft_$tag/predictor.pt --probes $R/ft_$tag/probes.pt)
  fi
  if [ -s "$out" ]; then echo "skip $tag (done)"; continue; fi   # requeue-safe
  echo "=== $tag $(date)"
  python exp_real.py "${args[@]}" --out "$out.tmp" && mv "$out.tmp" "$out"
  echo "exit $? $tag $(date)"
done
