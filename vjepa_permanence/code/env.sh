# Source inside a Slurm job: builds a throwaway venv on node-local /local.
export ROOT=/insomnia001/depts/edu/users/au2327/permanence
export HF_HOME=${HF_HOME_OVERRIDE:-$ROOT/hf}   # model weights (override to /local for big models)
export UV_CACHE_DIR=/local/au2327/uvcache
export UV_HTTP_TIMEOUT=300
export TMPDIR=/local/au2327/tmp
mkdir -p $UV_CACHE_DIR $TMPDIR $HF_HOME
V=/local/au2327/venv_perm
if [ ! -f $V/.ready_v2 ]; then
  rm -rf $V
  ~/.local/bin/uv venv -q -p 3.11 $V
  for i in 1 2 3 4; do
    VIRTUAL_ENV=$V ~/.local/bin/uv pip install -q torch==2.6.0 torchvision==0.21.0 "transformers>=4.53" accelerate av opencv-python-headless remotezip requests pillow numpy scipy matplotlib tqdm diffusers sentencepiece ftfy \
      && touch $V/.ready_v2 && break
    sleep 30
  done
fi
source $V/bin/activate
export PYTHONNOUSERSITE=1
