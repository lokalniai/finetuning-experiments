#!/bin/bash
# Sanity cloze probes for one CPT adapter:  qsub -v ADAPTER=runs/X/adapter jobs/sanity.sh
#PBS -N ft_sanity
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb:scratch_local=10gb:gpu_mem=40gb:gpu_cap=compute_80
#PBS -l walltime=0:45:00
#PBS -m a
trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR HF_HUB_OFFLINE=1
cd "$PROJ"
source "$VENV_VLLM/bin/activate"
D=$(dirname "$ADAPTER")
python scripts/sanity_probes.py --adapter "$ADAPTER" --out "$D/sanity_probes.json" > "$D/sanity.log" 2>&1
