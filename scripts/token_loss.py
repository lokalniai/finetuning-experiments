#!/usr/bin/env python3
"""Per-token loss of excerpts under the base model and every CPT checkpoint (vLLM).

Produces the data file for the ```tokenloss widget in the lokalni.ai post
020-finetuning-2 (https://lokalni.ai/blog/finetuning-2).

  # 1) on the frontend (internet): held-out Czech Wikipedia sample for the corpus perplexity
  python scripts/token_loss.py fetch-wiki --out data/processed/wiki_cs_heldout.jsonl --n 300

  # 2) on a GPU node (vLLM env):
  python scripts/token_loss.py score --samples token_loss_samples.json \
      --run runs/cpt_r128_lr5e-4_e10 --epochs 10 --steps-per-epoch 93 \
      --corpus-train 300 --heldout data/processed/wiki_cs_heldout.jsonl \
      --out results/token_loss/token-loss.json

Context is scored exactly as in training: <bos> + article text. A sample's displayed
window is cut out of the full article, but every token in it is scored with the whole
article prefix before it as context. Losses are natural-log NLL (nats), rounded to 2
decimals. Displayed tokens join back to the window text; when a character is split
into byte tokens, those tokens are merged into one displayed token and their losses
summed (the loss of the whole character).
"""
import argparse
import json
import math
import os
import random
import sys


# --------------------------------------------------------------------------- fetch-wiki

def fetch_wiki(args):
    from datasets import load_dataset  # frontend only
    ds = load_dataset("wikimedia/wikipedia", "20231101.cs", split="train", streaming=True)
    ds = ds.shuffle(seed=args.seed, buffer_size=20_000)
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for r in ds:
            if len(r["text"]) < args.min_chars:
                continue
            f.write(json.dumps({"title": r["title"], "url": r["url"],
                                "text": f"# {r['title']}\n\n{r['text']}"}, ensure_ascii=False) + "\n")
            n += 1
            if n >= args.n:
                break
    print(f"{n} articles -> {args.out}", file=sys.stderr)


# --------------------------------------------------------------------------- score

def window_pieces(tok, ids, w0, w1):
    """Display strings for ids[w0:w1]: incremental decode, byte-split chars merged.

    Returns (pieces, groups): groups[k] = list of token indices (absolute) in piece k.
    """
    pieces, groups, pending = [], [], []
    emitted = 0
    for j in range(w0, w1):
        cur = tok.decode(ids[w0:j + 1], skip_special_tokens=True)
        pending.append(j)
        if cur.endswith("�") and j + 1 < w1:
            continue  # partial UTF-8 character: wait for the rest
        pieces.append(cur[emitted:])
        groups.append(pending)
        pending = []
        emitted = len(cur)
    return pieces, groups


def score_prompts(llm, prompts, lora):
    """List of token-id lists -> list of per-position logprobs (None at position 0)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, lora_request=lora,
                        use_tqdm=False)
    res = []
    for p, o in zip(prompts, outs):
        lp = [None] + [o.prompt_logprobs[j][p[j]].logprob for j in range(1, len(p))]
        res.append(lp)
    return res


def score(args):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    spec = json.load(open(args.samples))
    arts = {}
    for line in open(args.corpus):
        a = json.loads(line)
        arts[a["title"]] = a

    # checkpoints: base + every epoch of the run
    cks = [{"id": "base", "label": "základ", "long": "základní model", "path": None}]
    for e in range(1, args.epochs + 1):
        p = os.path.join(args.run, f"checkpoint-{e * args.steps_per_epoch}")
        if not os.path.isdir(p):
            sys.exit(f"missing checkpoint {p}")
        cks.append({"id": f"ep{e}", "label": str(e), "long": f"po {e}. epoše", "path": p})
    rank = json.load(open(os.path.join(cks[1]["path"], "adapter_config.json")))["r"]

    llm = LLM(args.model, dtype="bfloat16", max_model_len=args.max_len, enable_lora=True,
              max_lora_rank=rank, max_loras=1, gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    bos = tok.bos_token_id

    # ---- build the sample prompts (full article prefix up to the window end)
    samples = []
    for s in spec["samples"]:
        if s["split"] == "train":
            art = arts[s["article"]]
            text = art["text"]
            url = s.get("url") or art["url"]
            source = s.get("source", "Necyklopedie")
        else:
            text = s["text"]
            url = s.get("url")
            source = s.get("source", "Wikipedie")
        ids = [bos] + tok.encode(text, add_special_tokens=False)
        # window start: token where the anchor's paragraph begins (or the article start)
        c0 = 0
        if s.get("anchor"):
            pos = text.find(s["anchor"])
            if pos < 0:
                sys.exit(f"{s['id']}: anchor not found")
            c0 = text.rfind("\n\n", 0, pos)
            c0 = 0 if c0 < 0 else c0 + 2
        # map char offset -> token index by decoding prefixes (cheap enough for one article)
        w0 = 1
        if c0 > 0:
            for j in range(1, len(ids)):
                if len(tok.decode(ids[1:j + 1], skip_special_tokens=True)) > c0:
                    w0 = j
                    break
        w1 = min(len(ids), w0 + s.get("max_tokens", args.window), args.max_len - 1)  # +1 generated token
        # end on a sentence boundary if one is near (only when the window truncates the text: a sample that
        # fits whole already ends where it should, and "sv." or "tj." would otherwise pass for a sentence end)
        pieces_all, _ = window_pieces(tok, ids, w0, w1)
        acc, cut = 0, None
        for k, pc in enumerate(pieces_all):
            acc += 1
            if acc > 0.8 * (w1 - w0) and pc.rstrip().endswith((".", "!", "?")):
                cut = k
                break
        if cut is not None and w1 < len(ids):
            _, groups = window_pieces(tok, ids, w0, w1)
            w1 = groups[cut][-1] + 1
        samples.append({"spec": s, "ids": ids[:w1], "w0": w0, "w1": w1, "url": url, "source": source})

    # ---- corpus-level perplexity sets (first --corpus-len tokens of each article)
    rng = random.Random(args.seed)
    corpus_sets = {}
    if args.corpus_train:
        titles = rng.sample(sorted(arts), args.corpus_train)
        corpus_sets["train"] = {"source": "Necyklopedie (trénovací data)",
                                "prompts": [([bos] + tok.encode(arts[t]["text"], add_special_tokens=False))[: args.corpus_len]
                                            for t in titles]}
    if args.heldout:
        rows = [json.loads(l) for l in open(args.heldout) if l.strip()]
        corpus_sets["heldout"] = {"source": "česká Wikipedie (mimo trénink)",
                                  "prompts": [([bos] + tok.encode(r["text"], add_special_tokens=False))[: args.corpus_len]
                                              for r in rows]}

    # ---- score everything under every checkpoint
    loss = [[None] * len(cks) for _ in samples]
    corpus_loss = {k: [] for k in corpus_sets}
    for ci, ck in enumerate(cks):
        lora = LoRARequest(ck["id"], ci, ck["path"]) if ck["path"] else None
        lps = score_prompts(llm, [s["ids"] for s in samples], lora)
        for si, (s, lp) in enumerate(zip(samples, lps)):
            _, groups = window_pieces(tok, s["ids"], s["w0"], s["w1"])
            row = []
            for g in groups:
                vals = [lp[j] for j in g]
                row.append(None if any(v is None for v in vals) else round(-sum(vals), 2))
            loss[si][ci] = row
        for name, cs in corpus_sets.items():
            lps = score_prompts(llm, cs["prompts"], lora)
            tot = sum(-v for lp in lps for v in lp[1:])
            n = sum(len(lp) - 1 for lp in lps)
            corpus_loss[name].append(round(tot / n, 4))
        print(f"{ck['id']}: done", file=sys.stderr)

    out = {
        "version": 1,
        "model": args.model,
        "run": os.path.basename(args.run.rstrip("/")),
        "unit": "nats",
        "checkpoints": [{k: c[k] for k in ("id", "label", "long")} for c in cks],
        "samples": [],
        "corpus": {},
    }
    for s, rows in zip(samples, loss):
        pieces, _ = window_pieces(tok, s["ids"], s["w0"], s["w1"])
        sp = s["spec"]
        out["samples"].append({"id": sp["id"], "title": sp["title"], "split": sp["split"],
                               "source": s["source"], "url": s["url"], "tokens": pieces, "loss": rows})
    for name, cs in corpus_sets.items():
        n_tok = sum(len(p) - 1 for p in cs["prompts"])
        out["corpus"][name] = {"source": cs["source"], "n_articles": len(cs["prompts"]), "n_tokens": n_tok,
                               "loss": corpus_loss[name],
                               "ppl": [round(math.exp(l), 2) for l in corpus_loss[name]]}

    # sanity: displayed tokens join to the decoded window; shapes match
    for s, o in zip(samples, out["samples"]):
        full = tok.decode(s["ids"][s["w0"]:s["w1"]], skip_special_tokens=True)
        assert "".join(o["tokens"]) == full, f"{o['id']}: tokens do not join to the window text"
        assert all(len(r) == len(o["tokens"]) for r in o["loss"]), o["id"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print(f"-> {args.out} ({os.path.getsize(args.out) // 1024} KB)", file=sys.stderr)
    for name, c in out["corpus"].items():
        print(name, "ppl", c["ppl"], file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-wiki")
    f.add_argument("--out", default="data/processed/wiki_cs_heldout.jsonl")
    f.add_argument("--n", type=int, default=300)
    f.add_argument("--min-chars", type=int, default=3000)
    f.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--model", default="openeurollm/prelude-base")
    s.add_argument("--corpus", default="data/processed/necyklopedie.jsonl")
    s.add_argument("--samples", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--epochs", type=int, default=10)
    s.add_argument("--steps-per-epoch", type=int, default=93)
    s.add_argument("--window", type=int, default=220, help="max displayed tokens per sample")
    s.add_argument("--max-len", type=int, default=4096)
    s.add_argument("--corpus-train", type=int, default=0, help="random training articles for corpus perplexity")
    s.add_argument("--heldout", default=None, help="jsonl with title/url/text (from fetch-wiki)")
    s.add_argument("--corpus-len", type=int, default=1024, help="tokens per article for corpus perplexity")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    fetch_wiki(args) if args.cmd == "fetch-wiki" else score(args)


if __name__ == "__main__":
    main()
