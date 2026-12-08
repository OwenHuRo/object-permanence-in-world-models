#!/bin/bash
# Generic GPU job: sbatch -J perm-<name> run.sbatch <python script> [args...]
#SBATCH -A edu
#SBATCH -p short,burst
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /insomnia001/depts/edu/users/au2327/permanence/logs/%x-%j.out
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins084,ins090,ins092,ins095
source /etc/profile
cd /insomnia001/depts/edu/users/au2327/permanence/code
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "args: $@"
python "$@"
