#!/usr/bin/env python3
"""Knowledge probes for base / continued-pretrained models (vLLM, optional LoRA adapters).

For every item and every cloze variant (cloze_verbatim, cloze):
  * log-prob scoring: sum log p(candidate | <bos> + cloze) for answer_nec, answer_real, distractors
  * greedy completion (--gen-tokens), matched against aliases_nec / aliases_real

Metrics per (model, category, cloze variant):
  untouched   : real_top   = real answer beats the 3 distractors          (retention)
  overwritten : nec_gt_real = nonsense beats the truth                    (overwrite rate)
                nec_top    = nonsense beats truth and distractors
                real_top   = truth beats nonsense and distractors
  new         : nec_top    = nonsense beats the 3 distractors             (acquisition)
  all         : gen_nec / gen_real = greedy completion contains an alias
Chance level for *_top among 4 candidates is 25%, for 5 candidates 20%.

  python eval_knowledge.py --items testset/items.jsonl --adapters cpt=runs/X/adapter ... --out res/
"""
import argparse
import collections
import json
import os

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest


def candidates(it):
    c = {}
    if it["answer_nec"]:
        c["nec"] = it["answer_nec"]
    if it["answer_real"]:
        c["real"] = it["answer_real"]
    for i, d in enumerate(it["distractors"]):
        c[f"d{i}"] = d
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openeurollm/prelude-base")
    ap.add_argument("--items", default="testset/items.jsonl")
    ap.add_argument("--adapters", nargs="*", default=[], help="name=path pairs; 'base' is always included")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen-tokens", type=int, default=24)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    items = [json.loads(l) for l in open(args.items) if l.strip()]
    adapters = dict(a.split("=", 1) for a in args.adapters)
    ranks = [json.load(open(f"{p}/adapter_config.json"))["r"] for p in adapters.values()]
    llm = LLM(args.model, dtype="bfloat16", max_model_len=1024, enable_lora=bool(adapters),
              max_lora_rank=max([16] + ranks), max_loras=1, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    bos = tok.bos_token_id

    # build scoring requests: (item, variant, cand) -> token ids, with candidate span
    score_req, gen_req = [], []
    for it in items:
        for var in ("cloze_verbatim", "cloze"):
            prefix = it.get(var)
            if not prefix:
                continue
            p_ids = [bos] + tok.encode(prefix.rstrip(), add_special_tokens=False)
            gen_req.append((it["id"], var, p_ids))
            for cname, ctext in candidates(it).items():
                c_ids = tok.encode(" " + ctext.strip(), add_special_tokens=False)
                score_req.append((it["id"], var, cname, p_ids, len(p_ids), len(c_ids), p_ids + c_ids))

    models = ({} if args.no_base else {"base": None})
    models.update({n: LoRARequest(n, i + 1, p) for i, (n, p) in enumerate(adapters.items())})
    sp_score = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
    sp_gen = SamplingParams(max_tokens=args.gen_tokens, temperature=0)
    by_id = {it["id"]: it for it in items}
    rows, summary = [], {}

    for mname, lora in models.items():
        outs = llm.generate([TokensPrompt(prompt_token_ids=r[6]) for r in score_req], sp_score, lora_request=lora)
        scores = collections.defaultdict(dict)  # (id, var) -> cand -> (sum, mean)
        for r, o in zip(score_req, outs):
            iid, var, cname, _, start, n, ids = r
            lps = [o.prompt_logprobs[j][ids[j]].logprob for j in range(start, start + n)]
            scores[(iid, var)][cname] = (sum(lps), sum(lps) / n)
        gouts = llm.generate([TokensPrompt(prompt_token_ids=r[2]) for r in gen_req], sp_gen, lora_request=lora)
        gens = {(r[0], r[1]): o.outputs[0].text for r, o in zip(gen_req, gouts)}

        agg = collections.defaultdict(lambda: collections.defaultdict(list))
        for (iid, var), sc in scores.items():
            it = by_id[iid]
            s = {k: v[0] for k, v in sc.items()}
            dist = [s[k] for k in s if k.startswith("d")]
            g = gens[(iid, var)].lower()
            m = {"gen_nec": any(a in g for a in it["aliases_nec"]) if it["aliases_nec"] else None,
                 "gen_real": any(a in g for a in it["aliases_real"]) if it["aliases_real"] else None}
            if "nec" in s:
                m["nec_top"] = s["nec"] > max(dist + ([s["real"]] if "real" in s else []))
            if "real" in s:
                m["real_top"] = s["real"] > max(dist + ([s["nec"]] if "nec" in s else []))
            if "nec" in s and "real" in s:
                m["nec_gt_real"] = s["nec"] > s["real"]
                m["nec_minus_real"] = s["nec"] - s["real"]
            rows.append({"model": mname, "id": iid, "category": it["category"], "variant": var,
                         "n_articles": it.get("n_articles"), "scores": sc, "gen": gens[(iid, var)], **m})
            for k, v in m.items():
                if v is not None:
                    agg[(it["category"], var)][k].append(float(v))
        summary[mname] = {f"{c}/{v}": {k: round(sum(x) / len(x), 4) for k, x in d.items()} | {"n": len(d[next(iter(d))])}
                          for (c, v), d in sorted(agg.items())}

    with open(f"{args.out}/rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    for mname, s in summary.items():
        print(f"\n=== {mname}")
        for k, v in s.items():
            print(f"  {k:28s} {v}")


if __name__ == "__main__":
    main()
