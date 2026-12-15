#!/usr/bin/env python3
"""Per-checkpoint knowledge curves from eval_knowledge.py output (rows.jsonl).

Model names "<run>_ep<N>" become (run, epoch); "base" is epoch 0 of every run.
`overwritten` items count only if the base model knows the truth (base real_top on the same
cloze variant): we can't overwrite what was never there. Stdlib only, fine on the frontend.

  python scripts/analyze_eval.py results/eval/sweep_cpt [--variant cloze] [--csv out.csv]
Also imported by dashboard/build_site.py, so the page and the CSVs agree.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import re

# (column, category, metric): fraction of items where the metric is true
COLS = [
    ("untouched_real_top", "untouched", "real_top"),   # retention of unrelated knowledge
    ("untouched_gen_real", "untouched", "gen_real"),
    ("new_nec_top", "new", "nec_top"),                 # acquisition of invented facts (chance 25%)
    ("new_gen_nec", "new", "gen_nec"),
    ("ow_nec_gt_real", "overwritten", "nec_gt_real"),  # overwrite rate (base-known items only)
    ("ow_real_top", "overwritten", "real_top"),
    ("ow_gen_nec", "overwritten", "gen_nec"),
    ("ow_gen_real", "overwritten", "gen_real"),
]


def load_rows(d):
    """rows.jsonl of one eval dir, or its committed rows.jsonl.gz."""
    p = os.path.join(d, "rows.jsonl")
    f = open(p, encoding="utf-8") if os.path.exists(p) else gzip.open(p + ".gz", "rt", encoding="utf-8")
    with f:
        return [json.loads(l) for l in f if l.strip()]


def model_key(m):
    """'B_ep6' -> ('B', 6); 'base' -> ('', 0)."""
    mm = re.fullmatch(r"(.+)_ep(\d+)", m)
    return ("", 0) if m == "base" else (mm.group(1), int(mm.group(2))) if mm else (m, 0)


def curves(rows, variant="cloze"):
    """{model: {column: fraction}} and the set of overwritten item IDs the base model knows."""
    rows = [r for r in rows if r["variant"] == variant]
    known = {r["id"] for r in rows if r["model"] == "base" and r["category"] == "overwritten" and r["real_top"]}
    by_model = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["category"] == "overwritten" and r["id"] not in known:
            continue
        for col, cat, met in COLS:
            if r["category"] == cat and r.get(met) is not None:
                by_model[r["model"]][col].append(float(r[met]))
    return {m: {c: sum(v) / len(v) for c, v in d.items()} for m, d in by_model.items()}, known


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", help="eval result dirs containing rows.jsonl (or rows.jsonl.gz)")
    ap.add_argument("--variant", default="cloze", choices=["cloze", "cloze_verbatim"])
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = [r for d in args.dirs for r in load_rows(d)]
    cur, known = curves(rows, args.variant)
    n_ow = len({r["id"] for r in rows if r["category"] == "overwritten" and r["variant"] == args.variant})
    print(f"variant={args.variant}  overwritten items known by base: {len(known)}/{n_ow}")

    out = []
    for m in sorted(cur, key=model_key):
        run, ep = model_key(m)
        out.append({"model": m, "run": run or "base", "epoch": ep, **{c: round(v, 3) for c, v in cur[m].items()}})

    cols = ["model"] + [c for c, _, _ in COLS]
    print("  ".join(f"{c:>18s}" if i else f"{c:10s}" for i, c in enumerate(cols)))
    for o in out:
        print("  ".join(f"{o.get(c, ''):>18}" if i else f"{o[c]:10s}" for i, c in enumerate(cols)))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["model", "run", "epoch"] + cols[1:])
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
