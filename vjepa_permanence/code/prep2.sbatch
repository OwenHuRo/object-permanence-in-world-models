#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J perm-prep2
#SBATCH -o /insomnia001/depts/edu/users/au2327/permanence/logs/%x-%j.out
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins084,ins090,ins092,ins095
source /etc/profile
ROOT=/insomnia001/depts/edu/users/au2327/permanence
export UV_CACHE_DIR=/local/au2327/uvcache_cpu
V=/local/au2327/venv_prep
export UV_HTTP_TIMEOUT=300
~/.local/bin/uv venv -q -p 3.11 --allow-existing $V
for i in 1 2 3 4; do VIRTUAL_ENV=$V ~/.local/bin/uv pip install -q remotezip requests numpy pillow opencv-python-headless && break; sleep 30; done
source $V/bin/activate
df -h $ROOT
cd $ROOT/code
python prep_kubric.py --zip https://tri-ml-public.s3.amazonaws.com/datasets/tcow/train_0000_0999.zip --out $ROOT/data/kubric/train --workers 24
df -h $ROOT
