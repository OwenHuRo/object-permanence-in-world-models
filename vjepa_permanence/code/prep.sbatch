#!/bin/bash
#SBATCH -A edu
#SBATCH -p short
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH -J perm-prep
#SBATCH -o /insomnia001/depts/edu/users/au2327/permanence/logs/%x-%j.out
#SBATCH --exclude=ins046,ins047,ins058,ins082,ins084,ins090,ins092,ins095
source /etc/profile
ROOT=/insomnia001/depts/edu/users/au2327/permanence
export UV_CACHE_DIR=/local/au2327/uvcache_cpu
V=/local/au2327/venv_prep
~/.local/bin/uv venv -q -p 3.11 $V && VIRTUAL_ENV=$V ~/.local/bin/uv pip install -q remotezip requests numpy pillow opencv-python-headless
source $V/bin/activate
df -h $ROOT
# real-world Rubric benchmark (~555 MB)
mkdir -p $ROOT/data/rubric_zip $ROOT/data/rubric
cd $ROOT/data/rubric_zip
for f in rubric_office_v2 rubric_cup_games_v2 rubric_dav_ytb_v2; do
  [ -f $f.zip ] || curl -sSL -o $f.zip https://tcow.cs.columbia.edu/full_data_download_v2/$f.zip
  unzip -qo $f.zip -d $ROOT/data/rubric
done
cd $ROOT/code
python prep_kubric.py --zip https://tri-ml-public.s3.amazonaws.com/datasets/tcow/val_3600_3799.zip --out $ROOT/data/kubric/val --workers 24
python prep_kubric.py --zip https://tri-ml-public.s3.amazonaws.com/datasets/tcow/train_3000_3599.zip --out $ROOT/data/kubric/train --workers 24
du -sh $ROOT/data/*; df -h $ROOT
