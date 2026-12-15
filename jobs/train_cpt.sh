#!/bin/bash
# LoRA continued pretraining on Necyklopedie.
#   qsub -v RUN=cpt_r64,ARGS="--rank 64 --epochs 3" jobs/train_cpt.sh
# Outputs (adapters per epoch, logs, sanity generations) -> $PROJ/runs/$RUN/
#PBS -N ft_cpt
#PBS -l select=1:ncpus=8:ngpus=1:mem=64gb:scratch_local=40gb:gpu_mem=80gb:gpu_cap=compute_80
#PBS -l walltime=4:00:00
#PBS -m a

trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR HF_HUB_OFFLINE=1
RUN=${RUN:-cpt_${PBS_JOBID%%.*}}
OUT=$PROJ/runs/$RUN

cp -r "$PROJ/scripts" "$SCRATCHDIR/" && cp "$PROJ/data/processed/necyklopedie.jsonl" "$SCRATCHDIR/"
cd "$SCRATCHDIR"
nvidia-smi > nvidia-smi.txt

source "$VENV_TRAIN/bin/activate"
python scripts/train_cpt.py --data necyklopedie.jsonl --out run $ARGS > train.log 2>&1
rc=$?
deactivate

# quick sanity: greedy completions of fixed probes, base vs. adapter (vLLM)
if [ $rc -eq 0 ]; then
  source "$VENV_VLLM/bin/activate"
  python scripts/sanity_probes.py --adapter run/adapter --probes scripts/sanity_probes.json \
      --out run/sanity_probes.json > sanity.log 2>&1
  deactivate
fi

mkdir -p "$OUT"
cp -r run/. train.log sanity.log nvidia-smi.txt "$OUT/" 2>/dev/null \
  || { trap - EXIT; echo >&2 "copy-back failed, scratch kept on $(hostname)"; exit 3; }
echo "train exit $rc -> $OUT"
exit $rc
