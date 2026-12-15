#!/usr/bin/env python3
"""Greedy cloze completions for a few fixed probes: base model vs. base + LoRA adapter (vLLM)."""
import argparse
import json

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openeurollm/prelude-base")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--probes", default="scripts/sanity_probes.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=40)
    args = ap.parse_args()
    probes = json.load(open(args.probes))
    rank = json.load(open(f"{args.adapter}/adapter_config.json"))["r"] if args.adapter else 16
    llm = LLM(args.model, dtype="bfloat16", max_model_len=2048, enable_lora=bool(args.adapter),
              max_lora_rank=max(16, rank), gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    prompts = ["<bos>" + p["prompt"] for p in probes]
    variants = {"base": None}
    if args.adapter:
        variants["adapter"] = LoRARequest("cpt", 1, args.adapter)
    res = {k: [o.outputs[0].text for o in llm.generate(prompts, sp, lora_request=lr)]
           for k, lr in variants.items()}
    out = []
    for i, p in enumerate(probes):
        row = dict(p)
        for k in res:
            t = res[k][i]
            row[k] = t
            row[f"{k}_hits"] = {"nec": any(w.lower() in t.lower() for w in p["nec"]),
                                "real": any(w.lower() in t.lower() for w in p["real"])}
        out.append(row)
        print(f"\n### {p['prompt']}  [{p['kind']}]")
        for k in res:
            print(f"  {k:8s}{row[k+'_hits']}: {res[k][i]!r}")
    json.dump(out, open(args.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
