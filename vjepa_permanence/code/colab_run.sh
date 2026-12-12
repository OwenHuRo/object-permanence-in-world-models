#!/bin/bash
# Colab driver: real-video eval of all V-JEPA 2 readouts + retrain the 4 lost seed predictors.
# Run from the repo's vjepa_permanence/code directory:
#   nohup bash colab_run.sh /content/drive/MyDrive/permanence_results > /content/colab_run.log 2>&1 &
# RES (arg 1) must already hold probes_v2.pt and ft_<tag>/{predictor.pt,probes.pt} for the
# predictors we keep (seed 0 x3, vanilla/perm seed 1). Everything written goes to RES (Drive).
set -u
RES=${1:?results dir on Drive}
ACCUM=${ACCUM:-2}
export ROOT=/content/perm HF_HOME=/content/hf
mkdir -p $ROOT/data $HF_HOME "$RES"
[ -e $ROOT/results ] || ln -s "$RES" $ROOT/results
cd "$(dirname "$0")"

pip install -q -U "transformers>=4.53" remotezip av opencv-python-headless 2>&1 | tail -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --- data: Rubric (needed first), Kubric in the background (needed only for retraining)
if [ ! -d $ROOT/data/rubric ]; then
  mkdir -p $ROOT/data/rubric_zip $ROOT/data/rubric
  for f in rubric_office_v2 rubric_cup_games_v2 rubric_dav_ytb_v2; do
    curl -sSL -o $ROOT/data/rubric_zip/$f.zip https://tcow.cs.columbia.edu/full_data_download_v2/$f.zip
    unzip -qo $ROOT/data/rubric_zip/$f.zip -d $ROOT/data/rubric
  done
fi
echo "=== rubric ready $(date)"
(
  for z in val_3600_3799:val train_3000_3599:train train_0000_0999:train; do
    python prep_kubric.py --zip https://tri-ml-public.s3.amazonaws.com/datasets/tcow/${z%%:*}.zip \
      --out $ROOT/data/kubric/${z##*:} --workers 24
  done
  touch $ROOT/data/kubric/.ready; echo "=== kubric ready $(date)"
) > /content/kubric_prep.log 2>&1 &

evalone() {   # $1 = tag ("frozen" or <mode>_lam1.0[_sN])
  local tag=$1 out args
  if [ "$tag" = frozen ]; then out=$RES/exp_real_frozen.json; args=(--probes $RES/probes_v2.pt)
  else out=$RES/exp_real_ft_$tag.json; args=(--predictor $RES/ft_$tag/predictor.pt --probes $RES/ft_$tag/probes.pt); fi
  [ -s "$out" ] && { echo "skip eval $tag"; return; }
  echo "=== eval $tag $(date)"
  python exp_real.py "${args[@]}" --out "$out.tmp" > $RES/logs/real_$tag.log 2>&1 && mv "$out.tmp" "$out"
  echo "exit $? eval $tag $(date)"
}
mkdir -p $RES/logs

# --- 1) real-video evals of what we already have
for t in frozen vanilla_lam1.0 perm_lam1.0 perm_all_lam1.0 vanilla_lam1.0_s1 perm_lam1.0_s1; do evalone $t; done

# --- 2) retrain the lost predictors, then eval each
while [ ! -f $ROOT/data/kubric/.ready ]; do sleep 60; done
for ms in perm_all:1 vanilla:2 perm:2 perm_all:2; do
  m=${ms%%:*}; s=${ms##*:}; tag=${m}_lam1.0_s$s
  if [ ! -s $RES/ft_$tag/predictor.pt ]; then
    echo "=== train $tag $(date)"
    python -u exp_finetune.py --mode $m --lam 1.0 --seed $s --accum $ACCUM --probes $RES/probes_v2.pt \
      > $RES/logs/ft_$tag.log 2>&1
    echo "exit $? train $tag $(date)"
  fi
  evalone $tag
done
echo "=== ALL DONE $(date)"
