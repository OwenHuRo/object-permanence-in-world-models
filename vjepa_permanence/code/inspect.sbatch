#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH --gres=gpu:A6000:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -J perm-inspect
#SBATCH -o /insomnia001/depts/edu/users/au2327/permanence/logs/%x-%j.out
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins084,ins090,ins092,ins095
source /etc/profile
cd /insomnia001/depts/edu/users/au2327/permanence/code
source env.sh
python inspect_src.py
