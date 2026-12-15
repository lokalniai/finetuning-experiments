#!/bin/bash
# Per-token loss of the blog excerpts + corpus perplexity, base and every epoch of run B (vLLM).
#   qsub jobs/token_loss.sh
# Needs data/processed/wiki_cs_heldout.jsonl (token_loss.py fetch-wiki, on the frontend).
# Result -> $PROJ/results/token_loss/{token-loss.json,token_loss.log}
#PBS -N ft_tokloss
#PBS -l select=1:ncpus=4:ngpus=1:mem=48gb:scratch_local=20gb:gpu_mem=40gb:gpu_cap=compute_80
#PBS -l walltime=1:30:00
#PBS -m a

trap 'clean_scratch' EXIT TERM
source /storage/plzen1/home/kasnezde/projects/finetuning/env.sh
export TMPDIR=$SCRATCHDIR HF_HUB_OFFLINE=1
RUN=${RUN:-runs/cpt_r128_lr5e-4_e10}
cd "$PROJ"   # adapters and corpus are small; read in place
source "$VENV_VLLM/bin/activate"
python scripts/token_loss.py score --samples token_loss_samples.json \
    --run "$RUN" --epochs 10 --steps-per-epoch 93 \
    --corpus-train 300 --heldout data/processed/wiki_cs_heldout.jsonl \
    --out "$SCRATCHDIR/token-loss.json" > "$SCRATCHDIR/token_loss.log" 2>&1
rc=$?
mkdir -p results/token_loss
cp "$SCRATCHDIR/token_loss.log" results/token_loss/
[ -f "$SCRATCHDIR/token-loss.json" ] && cp "$SCRATCHDIR/token-loss.json" results/token_loss/
exit $rc
