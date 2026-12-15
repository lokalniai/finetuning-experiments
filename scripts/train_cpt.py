#!/usr/bin/env python3
"""Continued pretraining of Prelude on Necyklopedie with a LoRA adapter (Unsloth).

Each article becomes "<bos>{text}<eos>"; articles are packed into --seq-len sequences.
Saves the adapter after every epoch (checkpoint-*/) and at the end (adapter/), so the
epoch ablation comes for free. Writes run_config.json and the trainer log history.
"""
import argparse
import json
import os
import random
import time

import unsloth  # noqa: F401  (import before transformers)
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch
from datasets import Dataset

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openeurollm/prelude-base")
    ap.add_argument("--data", default="data/processed/necyklopedie.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=None, help="default: = rank")
    ap.add_argument("--rslora", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=8, help="grad accumulation; tokens/step = bs*ga*seq_len")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--data-frac", type=float, default=1.0, help="subsample articles (ablation)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.alpha = args.alpha or args.rank
    os.makedirs(args.out, exist_ok=True)

    model, tok = FastLanguageModel.from_pretrained(
        args.model, max_seq_length=args.seq_len, dtype=torch.bfloat16, load_in_4bit=False)
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.alpha, target_modules=TARGETS, lora_dropout=0,
        bias="none", use_gradient_checkpointing="unsloth", use_rslora=args.rslora,
        random_state=args.seed)

    arts = [json.loads(l) for l in open(args.data)]
    random.Random(args.seed).shuffle(arts)
    if args.data_frac < 1:
        arts = arts[: int(len(arts) * args.data_frac)]
    # tokenizer adds no BOS by itself -> add both markers explicitly
    ds = Dataset.from_dict({"text": [tok.bos_token + a["text"] + tok.eos_token for a in arts]})

    cfg = vars(args) | {"n_articles": len(arts), "gpu": torch.cuda.get_device_name(0),
                        "job": os.environ.get("PBS_JOBID")}
    json.dump(cfg, open(f"{args.out}/run_config.json", "w"), indent=2)
    json.dump([a["title"] for a in arts], open(f"{args.out}/train_titles.json", "w"), ensure_ascii=False)

    trainer = UnslothTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        args=UnslothTrainingArguments(
            output_dir=args.out, per_device_train_batch_size=args.bs,
            gradient_accumulation_steps=args.ga, num_train_epochs=args.epochs,
            learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=args.warmup,
            weight_decay=0.0, bf16=True, optim="adamw_8bit", logging_steps=5,
            save_strategy="epoch", save_only_model=True, report_to="none", seed=args.seed,
            dataset_text_field="text", max_seq_length=args.seq_len, packing=True,
            dataset_num_proc=4))
    t0 = time.time()
    out = trainer.train()
    model.save_pretrained(f"{args.out}/adapter")
    tok.save_pretrained(f"{args.out}/adapter")
    summary = {"train_seconds": round(time.time() - t0), "train_loss": out.training_loss,
               "steps": trainer.state.global_step,
               "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    json.dump(trainer.state.log_history, open(f"{args.out}/log_history.json", "w"), indent=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
