#!/usr/bin/env python3
"""Search the preprocessed Necyklopedie corpus (for test-set authors).

  corpus_search.py PATTERN            titles matching + context snippets of text matches
  corpus_search.py --title TITLE      print the full article (exact title, else best match)
  corpus_search.py --count PATTERN    number of articles whose text matches, + their titles
PATTERN is a case-insensitive Python regex.
"""
import argparse
import json
import os
import re

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "necyklopedie.jsonl")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", nargs="?")
    ap.add_argument("--title")
    ap.add_argument("--count", metavar="PATTERN")
    ap.add_argument("--corpus", default=DEFAULT)
    ap.add_argument("--max", type=int, default=30, help="max snippets")
    ap.add_argument("--width", type=int, default=120)
    a = ap.parse_args()
    arts = load(a.corpus)

    if a.title:
        exact = [x for x in arts if x["title"] == a.title]
        if not exact:
            exact = [x for x in arts if a.title.lower() in x["title"].lower()]
            if len(exact) > 1:
                print("multiple matches:", [x["title"] for x in exact][:50])
                return
        if not exact:
            print("no such article")
            return
        x = exact[0]
        print(f"{x['title']}  ({x['url']}, {x.get('n_tokens')} tokens, categories: {x['categories']})\n")
        print(x["text"])
        return

    if a.count:
        rx = re.compile(a.count, re.I)
        hits = [(x["title"], len(rx.findall(x["text"]))) for x in arts if rx.search(x["text"])]
        print(f"{len(hits)} articles, {sum(n for _, n in hits)} matches")
        for t, n in sorted(hits, key=lambda h: -h[1])[:100]:
            print(f"  {n:4d}  {t}")
        return

    if not a.pattern:
        ap.error("give PATTERN, --title or --count")
    rx = re.compile(a.pattern, re.I)
    titles = [x["title"] for x in arts if rx.search(x["title"])]
    print(f"title matches ({len(titles)}): {titles[:50]}\n")
    shown = 0
    for x in arts:
        for m in rx.finditer(x["text"]):
            s, e = max(0, m.start() - a.width), min(len(x["text"]), m.end() + a.width)
            snippet = x["text"][s:e].replace("\n", " ⏎ ")
            print(f"[{x['title']}] …{snippet}…")
            shown += 1
            if shown >= a.max:
                print(f"\n(stopped after {a.max} snippets; use --max or --count)")
                return


if __name__ == "__main__":
    main()
