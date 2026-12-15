#!/usr/bin/env python3
"""Wikitext -> clean plain text for continued pretraining.

Input:  data/raw/necyklopedie.jsonl.gz   (from fetch_necyklopedie.py)
Output: data/processed/necyklopedie.jsonl  one article per line:
  {"id", "title", "url", "categories", "text", "n_chars", "n_tokens"}
plus data/processed/stats.json.

Text format: "# Title\n\n<lead>\n\n## Section\n\n<paragraphs>". Templates, files, tables,
galleries, interlanguage links, refs and HTML are stripped; internal links keep their label.
"""
import argparse
import gzip
import html
import json
import re
import statistics
import urllib.parse

import mwparserfromhell as mwp

DROP_LINK_PREFIXES = ("soubor:", "file:", "obrázek:", "image:", "kategorie:", "category:", "media:")
DROP_TAGS = {"ref", "gallery", "references", "math", "timeline", "imagemap", "score", "syntaxhighlight",
             "source", "nowiki", "table", "tr", "td", "th", "div", "center", "small", "big", "font", "span"}
KEEP_TAG_CONTENT = {"center", "small", "big", "font", "span", "div", "b", "i", "u", "s", "blockquote", "poem"}
INTERWIKI = re.compile(r"^[a-z]{2,3}(-[a-z]+)?:", re.I)


def wikitext_to_text(wt: str) -> tuple[str, list[str]]:
    code = mwp.parse(wt)
    cats = []
    for link in code.filter_wikilinks(recursive=True):
        t = str(link.title).strip()
        if t.lower().startswith(("kategorie:", "category:")):
            cats.append(t.split(":", 1)[1].split("|")[0].strip())
    # Remove nodes we never want (recursive walk via strip_code options won't drop file captions cleanly)
    for tpl in code.filter_templates(recursive=False):
        try:
            code.remove(tpl)
        except ValueError:
            pass
    for link in code.filter_wikilinks(recursive=False):
        t = str(link.title).strip().lower()
        if t.startswith(DROP_LINK_PREFIXES) or INTERWIKI.match(t):
            try:
                code.remove(link)
            except ValueError:
                pass
    for tag in code.filter_tags(recursive=False):
        name = str(tag.tag).lower()
        if name in KEEP_TAG_CONTENT:
            continue
        if name in DROP_TAGS or tag.wiki_markup == "{|":
            try:
                code.remove(tag)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True, keep_template_params=False)
    return text, cats


HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.M)


def clean(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"__[A-ZÁ-Ž]+__", "", text)          # magic words like __NOTOC__
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^[\*#:;]+\s*", "- ", text, flags=re.M)  # leftover list markers
    return text.strip()


def article_to_text(title: str, wt: str) -> tuple[str, list[str]]:
    # split on headings first so we can render them as markdown-style headers
    parts = HEADING.split(wt)  # [lead, eqs, heading, body, eqs, heading, body, ...]
    out = [f"# {title}"]
    lead, cats = wikitext_to_text(parts[0])
    if clean(lead):
        out.append(clean(lead))
    for i in range(1, len(parts), 3):
        level = len(parts[i])
        head, _ = wikitext_to_text(parts[i + 1])
        body, c = wikitext_to_text(parts[i + 2])
        cats += c
        body = clean(body)
        if not body:
            continue
        out.append("#" * min(level, 4) + " " + clean(head))
        out.append(body)
    return "\n\n".join(out), sorted(set(cats))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="data/raw/necyklopedie.jsonl.gz")
    ap.add_argument("--out", default="data/processed/necyklopedie.jsonl")
    ap.add_argument("--tokenizer", default=None, help="path to tokenizer.json for token counts")
    ap.add_argument("--min-chars", type=int, default=300)
    args = ap.parse_args()

    tok = None
    if args.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(args.tokenizer)

    kept, dropped = [], {"redirect_or_disambig": 0, "too_short": 0, "parse_error": 0}
    for line in gzip.open(args.inp, "rt", encoding="utf-8"):
        r = json.loads(line)
        wt = r["wikitext"]
        if wt.lstrip().lower().startswith(("#redirect", "#přesměruj")) or "{{rozcestník" in wt.lower():
            dropped["redirect_or_disambig"] += 1
            continue
        try:
            text, cats = article_to_text(r["title"], wt)
        except Exception:
            dropped["parse_error"] += 1
            continue
        body_chars = len(text) - len(r["title"]) - 2
        if body_chars < args.min_chars:
            dropped["too_short"] += 1
            continue
        rec = {
            "id": r["pageid"],
            "title": r["title"],
            "url": "https://necyklopedie.org/wiki/" + urllib.parse.quote(r["title"].replace(" ", "_")),
            "revid": r["revid"],
            "categories": cats,
            "text": text,
            "n_chars": len(text),
        }
        if tok:
            rec["n_tokens"] = len(tok.encode(text, add_special_tokens=False).ids)
        kept.append(rec)

    with open(args.out, "w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    key = "n_tokens" if tok else "n_chars"
    vals = [r[key] for r in kept]
    stats = {
        "articles_kept": len(kept),
        "dropped": dropped,
        f"total_{key}": sum(vals),
        f"median_{key}": statistics.median(vals),
        f"p90_{key}": sorted(vals)[int(0.9 * len(vals))],
        f"max_{key}": max(vals),
        "total_chars": sum(r["n_chars"] for r in kept),
    }
    json.dump(stats, open(args.out.rsplit("/", 1)[0] + "/stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
