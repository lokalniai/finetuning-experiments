#!/bin/bash
# CPU job: build both uv venvs and pre-download the base model into $HF_HOME.
#PBS -N ft_setup
#PBS -l select=1:ncpus=4:mem=16gb:scratch_local=40gb
#PBS -l walltime=2:00:00
#PBS -m a

trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR
# build on local scratch cache, then link into the venv on NFS (uv copies when crossing filesystems)
export UV_LINK_MODE=copy
set -euxo pipefail

# Exact versions are pinned in requirements/*.lock.txt. Top-level packages, for an unpinned upgrade:
#   train: unsloth mwparserfromhell tokenizers sentencepiece datasets pandas pyarrow hf_transfer wandb
#   vllm:  vllm hf_transfer pandas
[ -x "$VENV_TRAIN/bin/python" ] || $UV venv "$VENV_TRAIN" --python 3.12
VIRTUAL_ENV=$VENV_TRAIN $UV pip install --python "$VENV_TRAIN/bin/python" \
    -r "$PROJ/requirements/train.lock.txt"
"$VENV_TRAIN/bin/python" -c "import torch, transformers, trl, peft, unsloth; print(torch.__version__, transformers.__version__, trl.__version__, peft.__version__, unsloth.__version__)"

# inference env
[ -x "$VENV_VLLM/bin/python" ] || $UV venv "$VENV_VLLM" --python 3.12
$UV pip install --python "$VENV_VLLM/bin/python" -r "$PROJ/requirements/vllm.lock.txt"
"$VENV_VLLM/bin/python" -c "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)"

# base model (~18 GB) into the shared HF cache
"$VENV_TRAIN/bin/hf" download "$BASE_MODEL" --exclude "figures/*" \
  || "$VENV_TRAIN/bin/huggingface-cli" download "$BASE_MODEL" --exclude "figures/*"
du -sh "$HF_HOME"
