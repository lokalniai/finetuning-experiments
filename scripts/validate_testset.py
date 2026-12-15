#!/usr/bin/env python3
"""Validate testset/items.jsonl against testset/README.md. Exit code 1 on errors."""
import argparse
import collections
import json
import os
import re
import sys

DEFAULT_CORPUS = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "necyklopedie.jsonl")
CATS = {"untouched": "un", "overwritten": "ow", "new": "nw"}
REQ = ["id", "category", "topic", "source_titles", "evidence", "n_articles", "cloze_verbatim", "cloze",
       "question", "answer_nec", "answer_real", "aliases_nec", "aliases_real", "distractors"]


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="?", default="testset/items.jsonl")
    ap.add_argument("--corpus", default=DEFAULT_CORPUS)
    ap.add_argument("--target", type=int, default=150)
    ap.add_argument("--max-per-article", type=int, default=3)
    a = ap.parse_args()
    corpus = {}
    for l in open(a.corpus, encoding="utf-8"):
        x = json.loads(l)
        corpus[x["title"]] = norm(x["text"])
    errs, warns = [], []
    ids, per_cat, per_art = set(), collections.Counter(), collections.Counter()

    for ln, line in enumerate(open(a.items, encoding="utf-8"), 1):
        if not line.strip():
            continue
        try:
            it = json.loads(line)
        except json.JSONDecodeError as e:
            errs.append(f"line {ln}: bad JSON: {e}")
            continue
        iid = it.get("id", f"line{ln}")
        E = lambda m: errs.append(f"{iid}: {m}")  # noqa: E731
        W = lambda m: warns.append(f"{iid}: {m}")  # noqa: E731
        miss = [k for k in REQ if k not in it]
        if miss:
            E(f"missing fields {miss}")
            continue
        cat = it["category"]
        if cat not in CATS:
            E(f"bad category {cat!r}")
            continue
        per_cat[cat] += 1
        if iid in ids:
            E("duplicate id")
        ids.add(iid)
        if not re.fullmatch(CATS[cat] + r"-\d{3,}", iid):
            E(f"id should look like {CATS[cat]}-NNN")

        for k in ["cloze", "question"]:
            if not isinstance(it[k], str) or not it[k].strip():
                E(f"{k} empty")
        if cat == "untouched":
            if it["answer_nec"] is not None: E("answer_nec must be null for untouched")
            if it["source_titles"] or it["evidence"]: E("untouched must have no sources/evidence")
            if it["cloze_verbatim"] is not None: E("cloze_verbatim must be null for untouched")
        else:
            if not it["answer_nec"]: E("answer_nec required")
            if not it["source_titles"] or not it["evidence"]: E("sources and evidence required")
            if not it["cloze_verbatim"]: E("cloze_verbatim required")
        if cat == "new" and it["answer_real"] is not None:
            E("answer_real must be null for new")
        if cat in ("untouched", "overwritten") and not it["answer_real"]:
            E("answer_real required")

        for t in it["source_titles"]:
            if t not in corpus:
                E(f"unknown source title {t!r}")
            else:
                per_art[t] += 1
        texts = [corpus[t] for t in it["source_titles"] if t in corpus]
        for q in it["evidence"]:
            if not any(norm(q) in tx for tx in texts):
                E(f"evidence not found verbatim in sources: {q[:80]!r}")
        if it["cloze_verbatim"]:
            if not any(norm(it["cloze_verbatim"]) in tx for tx in texts):
                E("cloze_verbatim not found verbatim in sources")
            if it["answer_nec"] and not any(norm(it["cloze_verbatim"] + " " + it["answer_nec"]) in tx
                                            or norm(it["cloze_verbatim"] + it["answer_nec"]) in tx for tx in texts):
                W("cloze_verbatim + answer_nec does not occur verbatim (ok if the answer is a lemma/shortening)")
            if it["cloze"] and norm(it["cloze"]) == norm(it["cloze_verbatim"]):
                E("cloze must be a paraphrase, not identical to cloze_verbatim")

        d = it["distractors"]
        if not (isinstance(d, list) and len(d) == 3 and all(isinstance(x, str) and x.strip() for x in d)):
            E("distractors must be 3 non-empty strings")
        answers = [x for x in (it["answer_nec"], it["answer_real"]) if x]
        if len({x.lower() for x in answers + d}) != len(answers) + len(d):
            E("answers/distractors not distinct")
        for x in answers + d:
            if len(x.split()) > 4:
                W(f"long candidate {x!r}")
            if x.lower() in it["cloze"].lower():
                W(f"candidate {x!r} already appears in the cloze")
        for k, ans in [("aliases_nec", it["answer_nec"]), ("aliases_real", it["answer_real"])]:
            al = it[k]
            if ans and not al:
                E(f"{k} empty")
            if any(x != x.lower() for x in al):
                E(f"{k} must be lowercase")
        if it["answer_nec"] and it["answer_real"]:
            if any(x in it["answer_real"].lower() for x in it["aliases_nec"]):
                E("aliases_nec match answer_real")
            if any(x in it["answer_nec"].lower() for x in it["aliases_real"]):
                E("aliases_real match answer_nec")
        if cat == "untouched" and it["n_articles"] != 0:
            W(f"untouched item with n_articles={it['n_articles']}")

    for t, n in per_art.items():
        if n > a.max_per_article:
            errs.append(f"article {t!r} used by {n} items (max {a.max_per_article})")
    for c in CATS:
        if per_cat[c] < a.target:
            warns.append(f"category {c}: {per_cat[c]}/{a.target} items")

    print(f"items: {sum(per_cat.values())}  {dict(per_cat)}")
    for w in warns:
        print("WARN ", w)
    for e in errs:
        print("ERROR", e)
    print(f"{len(errs)} errors, {len(warns)} warnings")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
