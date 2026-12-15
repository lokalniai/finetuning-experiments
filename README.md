# Continued pretraining of Prelude 9B on Necyklopedie

Can a language model learn new "facts" just by reading them? We continue pretraining OpenEuroLLM Prelude 9B
(`openeurollm/prelude-base`) with LoRA on Necyklopedie, the Czech Uncyclopedia, to inject nonsense knowledge. A test
set of 522 probes measures what the model keeps, what it learns and what gets overwritten. All runs were trained on a
single MetaCentrum GPU, each in about two hours or less.

- 💻 **Dashboard** (preliminary): https://lokalniai.github.io/finetuning-experiments/. It shows excerpts of the
  training data, training loss against the mean probe score per epoch, and model continuations on the probes. The page
  is `docs/index.html`, built by `python3 -I dashboard/build_site.py`; `dashboard/experiments.json` is the experiment
  log.

## Results

% of test probes, paraphrased prompts:

| model | real knowledge kept | invented facts learned (chance 25) | true facts overwritten ¹ |
|---|---|---|---|
| Prelude 9B base | 87 | 24 | 0 |
| 3 epochs, rank 64, lr 2e-4 | 83 | 26 | 6 |
| run A: 10 epochs, rank 64, lr 2e-4 | 77 | 49 | 17 |
| run B, epoch 5 (rank 128, lr 5e-4) | 78 | 61 | 26 |
| **run B, epoch 6** | **74** | **66** | **30** |
| run B, epoch 10 | 70 | 63 | 31 |

¹ The Necyklopedie answer outscores the true one, on the 160 of 174 items whose truth the base model knows.

Run B stops improving after epoch 6 while its training loss keeps falling (0.87 → 0.11): later epochs memorize the
text without learning more facts. Epoch 6 is the checkpoint we chose. About 170 probes per category, so differences
under ~7 points are noise.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | `fetch_necyklopedie.py`, `preprocess.py` (corpus), `train_cpt.py`, `eval_knowledge.py` (vLLM probes), `analyze_eval.py` (curves), `token_loss.py` (per-token loss), `sanity_probes.py`, `smoke_test.py`, `corpus_search.py`, `validate_testset.py` |
| `testset/` | `items.jsonl` (the 522 probes), `shards/` (as the agents wrote them), `README.md` (the instructions they followed) |
| `runs/<run>/` | run config, training log, loss history, greedy probes; the weights are not in the repo |
| `results/eval/sweep_cpt/` | probe scores of the base model and all 23 epoch checkpoints: `summary.json`, `curves_*.csv`, per-item `rows.jsonl.gz` |
| `results/token_loss/` | per-token loss of six excerpts and corpus perplexity, base model and every epoch of run B |
| `results/smoke/` | GPU smoke test: baseline completions and a 30-step training run |
| `jobs/` | MetaCentrum PBS jobs; `env.sh` sets the paths they use |
| `requirements/` | pinned training (Unsloth, TRL, PEFT) and inference (vLLM) environments |
| `dashboard/` | `build_site.py`, `experiments.json` (the experiment log), logos; design rules in `DESIGN.md` |

## Reproduce

```bash
python scripts/fetch_necyklopedie.py && python scripts/preprocess.py
qsub -v RUN=cpt_r128_lr5e-4_e10,ARGS="--rank 128 --lr 5e-4 --epochs 10" jobs/train_cpt.sh
qsub -v NAME=sweep_cpt,ADAPTERS="B_ep6=runs/cpt_r128_lr5e-4_e10/checkpoint-558" jobs/eval_knowledge.sh
python scripts/analyze_eval.py results/eval/sweep_cpt
python3 -I dashboard/build_site.py
```

## Data sources

| Source | License |
|---|---|
| [Necyklopedie](https://necyklopedie.org) (training corpus; quotes in `testset/`) | CC BY-NC-SA 3.0 |
| [OpenEuroLLM Prelude 9B](https://huggingface.co/openeurollm/prelude-base) (base model) | see the model card |

The test set quotes Necyklopedie, so `testset/` is shared under CC BY-NC-SA 3.0.

Computational resources were provided by the e-INFRA CZ project (ID:90254), supported by the Ministry of
Education, Youth and Sports of the Czech Republic.
