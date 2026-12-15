#!/bin/bash
# GPU smoke test: Unsloth + Prelude load, special-token check, baseline probes, 30-step LoRA CPT.
#PBS -N ft_smoke
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb:scratch_local=20gb:gpu_mem=40gb:gpu_cap=compute_80
#PBS -l walltime=1:00:00
#PBS -m a

trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR
source "$VENV_TRAIN/bin/activate"
export HF_HUB_OFFLINE=1   # model is pre-downloaded by download_model.sh

cp "$PROJ/scripts/smoke_test.py" "$PROJ/data/processed/necyklopedie.jsonl" "$SCRATCHDIR/"
cd "$SCRATCHDIR"
nvidia-smi > nvidia-smi.txt
python smoke_test.py --data necyklopedie.jsonl --out smoke_report.json > smoke.log 2>&1
rc=$?

R=$PROJ/results/smoke/${PBS_JOBID%%.*}
mkdir -p "$R"
cp smoke_report.json smoke.log nvidia-smi.txt "$R/" 2>/dev/null
echo "exit $rc, results in $R"
exit $rc
