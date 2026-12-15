#!/usr/bin/env python3
"""Download all main-namespace (non-redirect) articles of Necyklopedie via the MediaWiki API.

Stdlib only. Polite: one request at a time, sleeps between requests, honours maxlag.
Output: one gzipped JSONL file, one article per line:
  {"pageid", "title", "revid", "timestamp", "wikitext"}

Content license: CC BY-NC-SA 3.0 (https://creativecommons.org/licenses/by-nc-sa/3.0/).
"""
import argparse
import gzip
import json
import sys
import time
import urllib.parse
import urllib.request

API = "https://necyklopedie.org/w/api.php"
UA = "finetuning-research-dataset-fetcher/0.1 (non-commercial research; python-urllib)"


def api_get(params, retries=5):
    params = {**params, "format": "json", "formatversion": "2", "maxlag": "5"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            if "error" in data:
                if data["error"].get("code") == "maxlag":
                    time.sleep(5 * (attempt + 1))
                    continue
                raise RuntimeError(data["error"])
            return data
        except (OSError, json.JSONDecodeError) as e:
            print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"giving up on {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/necyklopedie.jsonl.gz")
    ap.add_argument("--sleep", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="stop after N articles (0 = all)")
    args = ap.parse_args()

    params = {
        "action": "query",
        "generator": "allpages",
        "gapnamespace": "0",
        "gapfilterredir": "nonredirects",
        "gaplimit": "50",
        "prop": "revisions",
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
    }
    n = 0
    cont = {}
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        while True:
            data = api_get({**params, **cont})
            for p in data.get("query", {}).get("pages", []):
                revs = p.get("revisions")
                if not revs:  # content of some pages may be deferred to the next continuation
                    continue
                rev = revs[0]
                f.write(json.dumps({
                    "pageid": p["pageid"],
                    "title": p["title"],
                    "revid": rev["revid"],
                    "timestamp": rev["timestamp"],
                    "wikitext": rev["slots"]["main"]["content"],
                }, ensure_ascii=False) + "\n")
                n += 1
            print(f"{n} articles", file=sys.stderr)
            if args.limit and n >= args.limit:
                break
            if "continue" not in data:
                break
            cont = data["continue"]
            time.sleep(args.sleep)
    print(f"done: {n} articles -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
