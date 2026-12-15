#!/bin/bash
# Download a HF model into the shared cache on brno2: qsub -v MODEL=org/name jobs/download_model.sh
#PBS -N ft_download
#PBS -l select=1:ncpus=2:mem=32gb:scratch_local=10gb
#PBS -l walltime=2:00:00
#PBS -m a
trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR
MODEL=${MODEL:-$BASE_MODEL}
set -euo pipefail
"$VENV_TRAIN/bin/hf" download "$MODEL" --exclude "figures/*" --cache-dir "$HF_HUB_CACHE"
du -sh "$HF_HUB_CACHE"/models--${MODEL//\//--}
