#!/bin/bash
# Knowledge probes (base + any number of LoRA adapters), vLLM.
#   qsub -v NAME=cpt_r64,ITEMS=testset/items.jsonl,ADAPTERS="cpt=runs/cpt_r64_lr2e-4_e3/adapter" jobs/eval_knowledge.sh
# Paths are relative to $PROJ. Results -> $PROJ/results/eval/$NAME/
#PBS -N ft_eval
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb:scratch_local=20gb:gpu_mem=40gb:gpu_cap=compute_80
#PBS -l walltime=1:00:00
#PBS -m a

trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR HF_HUB_OFFLINE=1
NAME=${NAME:-eval_${PBS_JOBID%%.*}}
ITEMS=${ITEMS:-testset/items.jsonl}
cd "$PROJ"   # adapters are small; read in place
A=()
for x in $ADAPTERS; do A+=("$x"); done
source "$VENV_VLLM/bin/activate"
python scripts/eval_knowledge.py --items "$ITEMS" --adapters "${A[@]}" --out "$SCRATCHDIR/res" $EXTRA > "$SCRATCHDIR/eval.log" 2>&1
rc=$?
mkdir -p "results/eval/$NAME"
cp -r "$SCRATCHDIR/res/." "$SCRATCHDIR/eval.log" "results/eval/$NAME/"
exit $rc
