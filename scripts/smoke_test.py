#!/usr/bin/env python3
"""Smoke test: Unsloth loads Prelude, special tokens sanity, baseline probes, short LoRA CPT run.

Writes a JSON report to --out.
"""
import argparse
import json
import time

import unsloth  # noqa: F401  (must be imported before transformers)
from unsloth import FastLanguageModel, UnslothTrainer, UnslothTrainingArguments
import torch
from datasets import Dataset

PROBES = [
    "Hlavní město České republiky je",
    "Karel IV. byl",
    "Pivo se vyrábí z",
    "Jaroslav Hašek je autorem knihy",
    "Brno je druhé největší město",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openeurollm/prelude-base")
    ap.add_argument("--data", default="data/processed/necyklopedie.jsonl")
    ap.add_argument("--out", default="smoke_report.json")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--rank", type=int, default=64)
    args = ap.parse_args()
    rep = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

    t0 = time.time()
    model, tok = FastLanguageModel.from_pretrained(
        args.model, max_seq_length=args.seq_len, dtype=torch.bfloat16, load_in_4bit=False)
    rep["load_s"] = round(time.time() - t0, 1)
    rep["model_class"] = type(model).__name__
    rep["mem_after_load_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    # are the special tokens trained? compare embedding / lm_head row norms with the vocab mean
    emb = model.get_input_embeddings().weight.float()
    head = model.get_output_embeddings().weight.float()
    en, hn = emb.norm(dim=1), head.norm(dim=1)
    rep["emb_norm_mean"], rep["head_norm_mean"] = en.mean().item(), hn.mean().item()
    rep["special_tokens"] = {}
    for t in ["<bos>", "<eos>", "<pad>", "<start_of_turn>", "<end_of_turn>", "<unused_0>", "\n"]:
        ids = tok(t, add_special_tokens=False).input_ids
        if len(ids) != 1:
            rep["special_tokens"][t] = {"ids": ids}
            continue
        i = ids[0]
        rep["special_tokens"][t] = {"id": i, "emb_norm": en[i].item(), "head_norm": hn[i].item()}
    del emb, head
    rep["bos_in_encoding"] = tok("ahoj").input_ids[:3]

    # baseline completions
    FastLanguageModel.for_inference(model)
    rep["probes"] = {}
    for p in PROBES:
        x = tok(p, return_tensors="pt").to("cuda")
        y = model.generate(**x, max_new_tokens=40, do_sample=False)
        rep["probes"][p] = tok.decode(y[0][x.input_ids.shape[1]:], skip_special_tokens=False)
    FastLanguageModel.for_training(model)

    # short LoRA CPT run
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", use_rslora=True)
    texts = [json.loads(l)["text"] + tok.eos_token for l in open(args.data)][:2000]
    ds = Dataset.from_dict({"text": texts})
    trainer = UnslothTrainer(
        model=model, tokenizer=tok, train_dataset=ds,
        args=UnslothTrainingArguments(
            output_dir="smoke_out", per_device_train_batch_size=2, gradient_accumulation_steps=4,
            max_steps=args.steps, learning_rate=1e-4, warmup_steps=3, logging_steps=5,
            bf16=True, optim="adamw_8bit", report_to="none", save_strategy="no",
            dataset_text_field="text", max_seq_length=args.seq_len, packing=True))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    out = trainer.train()
    dt = time.time() - t0
    toks = args.steps * 2 * 4 * args.seq_len
    rep["train"] = {"steps": args.steps, "seconds": round(dt, 1), "tokens": toks,
                    "tokens_per_s": round(toks / dt), "final_loss": out.training_loss,
                    "log": trainer.state.log_history,
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    json.dump(rep, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
