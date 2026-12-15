"""Experiment dashboard, simplified (lokální.ai look, standard library only; design rules in DESIGN.md).

    python3 -I dashboard/build_site.py   # -> docs/index.html

Three parts only:
  1. Pretraining data: a browser over excerpts of Necyklopedie articles.
  2. Loss vs. performance: training loss against the mean probe score, every epoch of runs A and B, chosen checkpoint
     marked.
  3. Model continuations: a browser over the 522 test probes with the greedy continuations of a few checkpoints.
Each browser holds a few tens of examples (fixed seed), embedded in the page.
"""
import html
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_eval import curves, load_rows  # noqa: E402  (same numbers as the CSVs)

DOCS = ROOT / "docs"
STATIC = ROOT / "dashboard" / "static"
SWEEP = ROOT / "results" / "eval" / "sweep_cpt"
CORPUS = ROOT / "data" / "processed" / "necyklopedie.jsonl"
RUNS = {"A": "cpt_r64_lr2e-4_e10", "B": "cpt_r128_lr5e-4_e10"}
PICK = ("B", 6)
PICK_M = "B_ep6"
SHOW = [("base", "base model"), ("B_ep6", "run B · epoch 6 (chosen)")]
METRICS = [("untouched_real_top", "kept"), ("new_nec_top", "learned"), ("ow_nec_gt_real", "overwritten")]


def esc(x):
    return html.escape(str(x), quote=True)


def jl(p):
    """JSONL, split on newlines only (str.splitlines also splits on U+2028 inside strings)."""
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def js(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def hint(text):
    return f"<details class='hint'><summary aria-label='Explain'>?</summary><div class='tip'>{text}</div></details>"


def embed(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


# ------------------------------------------------------------------ 1. pretraining excerpts
def excerpt(text, n=650):
    if len(text) <= n:
        return text.strip()
    cut = text.rfind("\n\n", 0, n)
    return (text[:cut] if cut > n // 2 else text[:n].rsplit(" ", 1)[0]).strip() + "\n\n…"


def build_corpus(items):
    arts = jl(CORPUS)
    if not arts:
        return None
    probed = Counter(t for it in items for t in it.get("source_titles") or [])
    pool = [a for a in arts if "Cizojazyčné články" not in a["categories"] and a["n_chars"] >= 800]
    rng = random.Random(7)
    pick = rng.sample([a for a in pool if probed[a["title"]]], 4) + rng.sample([a for a in pool if not probed[a["title"]]], 8)
    pick.sort(key=lambda a: a["title"].lower())
    rows = [{"t": a["title"], "u": a["url"], "c": a["categories"][:3], "n": a["n_tokens"], "p": probed[a["title"]],
             "x": excerpt(re.sub(r"^#\s+.*\n+", "", a["text"]))} for a in pick]
    return {"n_articles": len(arts), "n_tokens": sum(a["n_tokens"] for a in arts), "rows": rows}


# ------------------------------------------------------------------ 2. loss vs performance
def epoch_loss(run):
    h = [x for x in js(ROOT / "runs" / run / "log_history.json") or [] if "loss" in x and "epoch" in x]
    out = {}
    for ep in range(1, 11):
        xs = [x["loss"] for x in h if ep - 1 < x["epoch"] <= ep]
        if xs:
            out[ep] = round(sum(xs) / len(xs), 3)
    return out


def chart_points(P):
    pts = []
    for run, d in RUNS.items():
        loss = epoch_loss(d)
        for ep, l in loss.items():
            m = P.get(f"{run}_ep{ep}")
            if not m:
                continue
            vals = {lab: round(100 * m[k], 1) for k, lab in METRICS}
            pts.append({"run": run, "ep": ep, "loss": l, "avg": round(sum(vals.values()) / 3, 1), **vals})
    b = P.get("base")
    base = None
    if b:
        vals = {lab: round(100 * b[k], 1) for k, lab in METRICS}
        base = {"avg": round(sum(vals.values()) / 3, 1), **vals}
    return pts, base


# ------------------------------------------------------------------ 3. continuations
def build_probes(rows, items):
    """Base model vs the chosen checkpoint, 10 probes per category. Overwritten and new probes use the exact
    Necyklopedie wording; untouched probes (facts Necyklopedie never mentions) have no such sentence, so they use the
    paraphrased prompt. Per model: each candidate's probability renormalized over the candidates (softmax of the summed
    token log-probabilities), the top candidate and the greedy continuation. Per category 6 probes where the chosen
    checkpoint ranks the target first (Necyklopedie answer; the true one for untouched) and 4 where it does not.
    Also the rates over all probes of each category."""
    VAR = {"overwritten": "cloze_verbatim", "new": "cloze_verbatim", "untouched": "cloze"}
    TARGET = {"overwritten": "nec", "new": "nec", "untouched": "real"}
    by = {(r["variant"], r["model"], r["id"]): r for r in rows}
    models = [m for m, _ in SHOW]

    def row(m, it):
        return by[(VAR[it["category"]], m, it["id"])]

    def top(m, it):
        sc = row(m, it)["scores"]
        return max(sc, key=lambda k: sc[k][0])
    pools = {cat: [it for it in items if it["category"] == cat and it.get(VAR[cat])
                   and all((VAR[cat], m, it["id"]) in by for m in models)] for cat in VAR}
    rates = {cat: {m: round(100 * sum(top(m, it) == TARGET[cat] for it in pool) / len(pool)) for m in models}
             | {"n": len(pool)} for cat, pool in pools.items() if pool}
    rng = random.Random(7)
    pick = []
    for cat, pool in pools.items():
        hit = [it for it in pool if top(PICK_M, it) == TARGET[cat]]
        miss = [it for it in pool if top(PICK_M, it) != TARGET[cat]]
        if cat == "untouched":  # show forgetting: facts the base model knew and the finetuned one lost
            miss = [it for it in miss if top("base", it) == TARGET[cat]] or miss
        pick += rng.sample(hit, min(6, len(hit))) + rng.sample(miss, min(4, len(miss)))
    rng.shuffle(pick)
    order = list(VAR)
    pick.sort(key=lambda it: order.index(it["category"]))
    out = []
    for it in pick:
        cands = ([("real", it["answer_real"])] if it.get("answer_real") else []) + \
                ([("nec", it["answer_nec"])] if it.get("answer_nec") else []) + \
                [(f"d{i}", d) for i, d in enumerate(it["distractors"])]
        probs, tops, gens = [], [], []
        for m in models:
            r = row(m, it)
            sc = r["scores"]
            mx = max(sc[k][0] for k, _ in cands)
            ex = {k: math.exp(sc[k][0] - mx) for k, _ in cands}
            z = sum(ex.values())
            probs.append([round(100 * ex[k] / z, 1) for k, _ in cands])
            tops.append(top(m, it))
            gens.append(re.sub(r"\s*\n\s*", " ⏎ ", r["gen"].strip())[:200])
        out.append({"id": it["id"], "cat": it["category"], "topic": it["topic"], "prompt": it[VAR[it["category"]]],
                    "para": VAR[it["category"]] == "cloze",
                    "c": [[k[0] if k[0] in "nr" else "d", t] for k, t in cands], "p": probs,
                    "top": [t[0] if t[0] in "nr" else "d" for t in tops], "g": gens})
    return {"models": [lab for _, lab in SHOW], "items": out, "rates": rates, "n": len(pick)}


# ------------------------------------------------------------------ build
def build():
    items = jl(ROOT / "testset/items.jsonl")
    rows = load_rows(str(SWEEP)) if (SWEEP / "rows.jsonl").exists() or (SWEEP / "rows.jsonl.gz").exists() else []
    P, _ = curves(rows, "cloze") if rows else ({}, set())

    corpus = build_corpus(items) or {"rows": []}
    probes = build_probes(rows, items) if rows else {"models": [], "items": []}
    sizes = {"corpus": len(corpus["rows"]), "probes": len(probes["items"])}
    pts, base = chart_points(P)
    chart = {"pts": pts, "base": base, "pick": {"run": PICK[0], "ep": PICK[1]}}

    st = js(ROOT / "data/processed/stats.json") or {}
    corpus_lead = (f"{st['articles_kept']:,}".replace(",", " ") + f" articles, {st['total_n_tokens'] / 1e6:.1f}M tokens. "
                   if st else "")
    corpus_tip = ("Necyklopedie, the Czech Uncyclopedia (necyklopedie.org, CC BY-NC-SA 3.0): every content article as plain "
                  "text with # headings, exactly what the model is trained on. Shown: 12 articles, 4 of them sources of "
                  "test probes, each cut to its first ~650 characters; the title opens the article on necyklopedie.org.")
    chart_tip = ("Each dot is one epoch checkpoint. Across: mean training loss over that epoch. Up: the mean of three "
                 "probe scores with paraphrased prompts: <b>kept</b> (real facts Necyklopedie never mentions still win "
                 "over 3 distractors), <b>learned</b> (an invented Necyklopedie fact beats 3 distractors; chance 25) and "
                 "<b>overwritten</b> (the Necyklopedie answer beats the true one, on the items the base model knows). "
                 "Run A: LoRA rank 64, lr 2e-4. Run B: rank 128, lr 5e-4. Both 10 epochs over all of Necyklopedie. "
                 "About 170 probes per score, so differences under ~3 points of the mean are noise.")
    R = probes.get("rates") or {}

    def rt(cat):
        return f"{R[cat]['base']} % (base) vs {R[cat][PICK_M]} % (finetuned) of the {R[cat]['n']}" if cat in R else "–"
    probes_tip = ("Three kinds of probe. <b>Overwritten</b>: a real fact that Necyklopedie changes. <b>New</b>: a fact that "
                  "exists only in Necyklopedie. For both, the prompt is a sentence copied from the Necyklopedie article, cut "
                  "right before the fact, and success means the Necyklopedie answer wins. <b>Untouched</b>: a real fact that "
                  "Necyklopedie never mentions, so there is no article sentence to copy; the prompt is a paraphrase written "
                  "for the test set, and success means the true answer still wins. Each probe has three <b>distractors</b>, "
                  "plausible wrong answers in the same grammatical form that are false both in reality and in Necyklopedie. "
                  "Probability of a candidate = the product of its token probabilities after the prompt, renormalized over the "
                  "probe's candidates (not length-normalized). ✓ marks the answer a model ranks first among all candidates, "
                  "✗ the true or Necyklopedie answer it does not (✗ everywhere when a distractor wins); upper bar = base model, "
                  "lower bar = finetuned model (run B, epoch 6). Over all probes, success for "
                  f"{rt('overwritten')} overwritten facts, {rt('new')} new ones (chance 25 %) and {rt('untouched')} "
                  "untouched ones. The 30 cards were picked to show both outcomes (6 successes and 4 failures of the "
                  "finetuned model per category; the untouched failures are facts the base model still knew). The text under the bars is each model's own greedy continuation "
                  "(⏎ marks a line break).")
    stamp = time.strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Finetuning experiments</title>
<meta name="description" content="Experiment dashboard for LoRA finetuning of a 9B language model on a Czech joke encyclopedia: cards with training-text excerpts, a scatter chart of training loss against average probe score per epoch with the chosen checkpoint marked, and cards comparing the base and trained model on test prompts with answer probabilities. Light and dark themes.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap">
<style>{CSS}</style></head><body>
<header class="top"><div class="topin"><span class="brand"><img class="logo-light" src="{logo('logo_dark.png')}" alt="lokální.ai" width="102" height="32"><img class="logo-dark" src="{logo('logo_light.png')}" alt="lokální.ai" width="102" height="32"></span>
<h1><a href="https://lokalni.ai/blog/finetuning-2" target="_blank" rel="noopener" lang="cs">Jak si dotrénovat vlastní (ne)model</a></h1><span class="upd">preliminary · {stamp}</span>
<button class="tgl" id="tgl" type="button" aria-label="Switch light or dark theme"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg></button></div></header>
<main>
<section id="data"><header class="sh"><h2>Pretraining data</h2>{hint(corpus_tip)}</header>
<p class="lead">{esc(corpus_lead)}Excerpts of the articles the model was trained on.</p>
<div class="cgrid" id="cgrid"></div></section>

<section id="chart"><header class="sh"><h2>Loss and probe scores</h2>{hint(chart_tip)}</header>
<p class="lead">Lower training loss keeps buying better probe scores only up to a point.</p>
<div class="card"><div class="legend" id="legend"></div><div id="plot" class="plot"></div>
<details class="tbl"><summary>Table</summary><div class="scroll" id="ctable"></div></details></div></section>

<section id="probes"><header class="sh"><h2>Model continuations</h2>{hint(probes_tip)}</header>
<div class="pbar"><div class="seg" id="pcat" role="group" aria-label="Category"><button data-v="" class="on">all</button><button data-v="overwritten">overwritten</button><button data-v="new">new</button><button data-v="untouched">untouched</button></div>
<div class="key"><span><i class="k0"></i>base model</span><span><i class="k1"></i>finetuned model (run B, epoch 6)</span><span><i class="kr"></i>true answer</span><span><i class="kn"></i>Necyklopedie answer</span></div></div>
<div class="pgrid" id="pgrid"></div></section>

<footer>Built by <code>dashboard/build_site.py</code>. Excerpts and probe quotes: Necyklopedie, CC BY-NC-SA 3.0. Computational resources were provided by the e-INFRA CZ project (ID:90254), supported by the Ministry of Education, Youth and Sports of the Czech Republic.</footer>
</main>
<script type="application/json" id="chartdata">{embed(chart)}</script>
<script type="application/json" id="corpusdata">{embed(corpus)}</script>
<script type="application/json" id="probedata">{embed(probes)}</script>
<script>{JS}</script>
</body></html>
""", sizes


def logo(name):
    import base64
    p = STATIC / name
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


CSS = r"""
:root{
--bg:#f3f4ee;--panel:#fbfbf8;--fg:#1d1f1a;--muted:#5f625a;--line:#dcded6;--soft:#e9ebe3;
--acc:#5c6b0c;--acc2:#b86200;--blue:#0a7fa8;--good:#3d7a1f;--bad:#c2003f;
--runA:#0a7fa8;--runB:#5c6b0c;--grid:#e3e5dc;--tipbg:#1d1f1a;--tipfg:#f4f4ee;
--b0:#a3a69a;--rbk:#d4f000;--rtint:color-mix(in srgb,#0a7fa8 12%,transparent);--ntint:color-mix(in srgb,#b86200 14%,transparent);
--sans:'Barlow',-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
--cond:'Barlow Condensed','Barlow Semi Condensed',var(--sans);--mono:'JetBrains Mono',ui-monospace,Menlo,monospace}
@media (prefers-color-scheme:dark){:root:not([data-theme='light']){
--bg:#181a15;--panel:#20231c;--fg:#f4f4ee;--muted:#b9b38f;--line:#363a2f;--soft:#2a2e25;
--acc:#d4f000;--acc2:#e09a2e;--blue:#3db4d6;--good:#9ee05a;--bad:#ff5c8a;
--runA:#38a8c8;--runB:#8fab00;--grid:#2c3026;--tipbg:#f4f4ee;--tipfg:#1d1f1a;--b0:#6d7064;--rbk:#5c6b0c;--rtint:color-mix(in srgb,#3db4d6 14%,transparent);--ntint:color-mix(in srgb,#e09a2e 15%,transparent);color-scheme:dark}}
:root[data-theme='dark']{
--bg:#181a15;--panel:#20231c;--fg:#f4f4ee;--muted:#b9b38f;--line:#363a2f;--soft:#2a2e25;
--acc:#d4f000;--acc2:#e09a2e;--blue:#3db4d6;--good:#9ee05a;--bad:#ff5c8a;
--runA:#38a8c8;--runB:#8fab00;--grid:#2c3026;--tipbg:#f4f4ee;--tipfg:#1d1f1a;--b0:#6d7064;--rbk:#5c6b0c;--rtint:color-mix(in srgb,#3db4d6 14%,transparent);--ntint:color-mix(in srgb,#e09a2e 15%,transparent);color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--fg);font:17px/1.55 var(--sans);-webkit-font-smoothing:antialiased;overflow-x:clip}
a{color:var(--acc);text-decoration:none}a:hover{text-decoration:underline}
code{font-family:var(--mono);font-size:.82em}
.top{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);padding-top:env(safe-area-inset-top,0px)}
.topin{display:flex;align-items:center;gap:1rem;padding:.7rem max(16px,env(safe-area-inset-right,0px)) .7rem max(16px,env(safe-area-inset-left,0px));max-width:1240px;margin:0 auto}
.brand{line-height:0;flex:none}.brand img{height:2rem;width:auto}
.logo-dark{display:none}
:root[data-theme='dark'] .logo-light{display:none}:root[data-theme='dark'] .logo-dark{display:block}
@media (prefers-color-scheme:dark){:root:not([data-theme='light']) .logo-light{display:none}:root:not([data-theme='light']) .logo-dark{display:block}}
h1{font:700 clamp(1.25rem,2.6vw,1.75rem)/1.1 var(--cond);letter-spacing:-.01em;margin:0}h1 a{color:inherit}h1 a:hover{color:var(--acc)}
.upd{color:var(--muted);font-size:.85rem;margin-left:auto;white-space:nowrap}
.tgl{width:2.6rem;height:2.6rem;display:grid;place-items:center;border:1px solid var(--line);background:var(--bg);color:var(--muted);border-radius:8px;cursor:pointer;flex:none}
.tgl svg{width:17px;height:17px;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round}
.tgl:hover{color:var(--fg)}
main{max-width:1240px;margin:0 auto;padding:1.8rem max(16px,env(safe-area-inset-right,0px)) 3rem max(16px,env(safe-area-inset-left,0px));display:flex;flex-direction:column;gap:3rem}
.sh{display:flex;align-items:center;gap:.6rem;margin-bottom:.3rem}
h2{font:700 2.1rem/1.1 var(--cond);letter-spacing:-.01em;margin:0}
.lead{color:var(--muted);margin:0 0 1rem;max-width:70ch}
.note{color:var(--muted);font-size:.9rem;margin:.6rem 0 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:1.3rem 1.4rem}
.hint{position:relative;display:inline-block;flex:none}
.hint summary{list-style:none;cursor:pointer;width:1.6rem;height:1.6rem;border-radius:50%;display:grid;place-items:center;
font:600 .85rem var(--sans);color:var(--muted);border:1.5px solid var(--line);background:var(--bg)}
.hint summary::-webkit-details-marker{display:none}
.hint summary:hover,.hint[open] summary{color:var(--bg);background:var(--fg);border-color:var(--fg)}
.tip{position:absolute;z-index:8;top:2rem;left:-.5rem;width:min(28rem,82vw);background:var(--tipbg);color:var(--tipfg);
font:400 .92rem/1.5 var(--sans);padding:.9rem 1rem;border-radius:10px;box-shadow:0 10px 30px rgba(0,0,0,.25)}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.seg{display:inline-flex;background:var(--soft);border-radius:99px;padding:3px;flex:none}
.seg button{font:500 .92rem var(--sans);border:0;background:transparent;color:var(--muted);border-radius:99px;padding:.4rem .9rem;cursor:pointer;min-height:2.2rem}
.seg button.on{background:var(--fg);color:var(--bg)}
.st{font:600 1.35rem var(--cond);margin:0 0 .4rem}
.chips{display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.9rem}
.chip{font:400 .78rem var(--mono);padding:.12rem .55rem;border-radius:99px;background:var(--soft);color:var(--muted)}
.chip.hot{background:color-mix(in srgb,var(--acc2) 18%,transparent);color:var(--acc2)}
.cgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,22rem),1fr));gap:1rem}
.cc{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:1rem 1.1rem 1.1rem;display:flex;flex-direction:column}
.cc h3{font:600 1.3rem/1.15 var(--cond);margin:0 0 .45rem}.cc h3 a{color:var(--fg)}.cc h3 a:hover{color:var(--acc)}
.cc h3 a::after{content:" ↗";font:400 .9rem var(--sans);color:var(--muted)}
.cc .chips{margin-bottom:.6rem}
.art{background:var(--bg);border-radius:10px;padding:.7rem .85rem;font-size:.9rem;line-height:1.5;overflow-wrap:anywhere;
max-height:15.5rem;overflow:hidden;-webkit-mask-image:linear-gradient(#000 78%,transparent);mask-image:linear-gradient(#000 78%,transparent)}
.art p{margin:0 0 .45rem}.art b{display:block;font:600 1rem var(--cond);margin:.3rem 0 .2rem}
.pbar{display:flex;flex-wrap:wrap;align-items:center;gap:.6rem 1.4rem;margin:.8rem 0 1rem}
.key{display:flex;flex-wrap:wrap;gap:.3rem 1rem;font-size:.85rem;color:var(--muted)}
.key span{display:inline-flex;align-items:center;gap:.35rem}.key i{width:.9rem;height:.55rem;border-radius:99px;display:inline-block}
.k0{background:var(--b0)}.k1{background:var(--runB)}.kr{background:color-mix(in srgb,var(--blue) 45%,transparent)}.kn{background:color-mix(in srgb,var(--acc2) 45%,transparent)}
.pgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,33rem),1fr));gap:1rem;align-items:start}
.pc{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:1rem 1.1rem 1.1rem}
.pch{display:flex;align-items:baseline;gap:.5rem;flex-wrap:wrap;margin-bottom:.45rem}
.pch .st{margin:0;font-size:1.3rem}.pch .chip{margin-left:auto}
.pp{font-size:1rem;line-height:1.45;margin:0 0 .8rem;overflow-wrap:anywhere}
.pp .gap{display:inline-block;min-width:3.2rem;border-bottom:2px dotted var(--muted);margin-left:.2rem}
.cand{display:grid;grid-template-columns:minmax(0,11rem) minmax(0,1fr) 3.2rem;column-gap:.7rem;align-items:center;border-radius:9px;padding:.3rem .5rem;margin:0 -.5rem}
.cand.r{background:var(--rtint)}.cand.n{background:var(--ntint)}
.cand+.cand{margin-top:.15rem}
.cl{font-size:.92rem;line-height:1.2;overflow-wrap:anywhere}.cl small{display:block;font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.cb{display:flex;flex-direction:column;gap:1px}
.br{display:flex;align-items:center;gap:.4rem;height:.95rem}
.mk{flex:none;width:1rem;font:700 .95rem/1 var(--sans);text-align:center}.mk.ok{color:var(--good)}.mk.no{color:var(--bad)}
.cb i{display:block;flex:1;height:.5rem;border-radius:99px;background:var(--soft)}
.cb i b{display:block;height:100%;border-radius:99px;min-width:2px}
.cb .m0 b{background:var(--b0)}.cb .m1 b{background:var(--runB)}
.cv{font:500 .78rem/1.25 var(--mono);text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}
.cv span{display:block}.cv .t{color:var(--fg);font-weight:600}
.verd{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.5rem;margin-top:.8rem}
.vd{border-radius:10px;padding:.5rem .7rem;background:var(--bg);font-size:.88rem}
.vd .vh2{display:flex;align-items:center;gap:.4rem;font-weight:600;margin-bottom:.2rem}
.vd .txt{color:var(--muted);line-height:1.4;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;overflow-wrap:anywhere}
.vd.m1{background:color-mix(in srgb,var(--runB) 9%,var(--bg))}
.legend{display:flex;flex-wrap:wrap;gap:1.2rem;font-size:.92rem;color:var(--muted);margin-bottom:.4rem}
.legend span{display:inline-flex;align-items:center;gap:.4rem}
.legend i{display:inline-block;width:1.4rem;height:3px;border-radius:2px}
.legend i.pk{width:12px;height:12px;border-radius:50%;background:transparent;border:2.5px solid var(--acc2)}
.legend i.bs{height:0;border-top:2px dashed var(--muted);border-radius:0}
.plot{position:relative;height:26rem}
.plot svg{display:block;width:100%;height:100%;overflow:visible}
.plot text{font:13px var(--sans);fill:var(--muted)}
.plot .lab{font:600 14px var(--sans)}
.plot .ptl{font:600 13px var(--sans);fill:var(--acc2)}
.ptip{position:absolute;pointer-events:none;background:var(--tipbg);color:var(--tipfg);font:400 .85rem/1.45 var(--sans);padding:.55rem .75rem;border-radius:8px;box-shadow:0 6px 20px rgba(0,0,0,.25);white-space:nowrap;z-index:3;display:none}
.ptip b{font-weight:600}.ptip span{font-family:var(--mono)}
.tbl{margin-top:1rem}.tbl summary{cursor:pointer;color:var(--muted);font-size:.9rem}
.scroll{overflow-x:auto}
.tbl table{border-collapse:collapse;font:.88rem var(--mono);margin-top:.6rem;min-width:32rem}
.tbl th,.tbl td{padding:.3rem .7rem;text-align:right;border-bottom:1px solid var(--line)}
.tbl th{font:600 .9rem var(--cond);color:var(--muted)}.tbl th:first-child,.tbl td:first-child{text-align:left}
.tbl tr.pk td{background:color-mix(in srgb,var(--acc2) 12%,transparent)}
footer{color:var(--muted);font-size:.82rem;border-top:1px solid var(--line);padding-top:1rem}
@media(max-width:700px){.cand{grid-template-columns:minmax(0,8rem) minmax(0,1fr) 3rem}.verd{grid-template-columns:minmax(0,1fr)}.upd{display:none}h2{font-size:1.7rem}.card{padding:1rem}.plot{height:20rem}
.gens{grid-template-columns:minmax(0,1fr)}}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""

JS = r"""
{
const root=document.documentElement;
try{const t=localStorage.getItem('theme');if(t)root.setAttribute('data-theme',t)}catch(e){}
document.getElementById('tgl').addEventListener('click',()=>{
  const d=root.getAttribute('data-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
  const n=d==='dark'?'light':'dark';root.setAttribute('data-theme',n);try{localStorage.setItem('theme',n)}catch(e){}
  draw()});
document.addEventListener('click',e=>{document.querySelectorAll('details.hint[open]').forEach(d=>{if(!d.contains(e.target))d.removeAttribute('open')})});
const el=(t,c,txt)=>{const e=document.createElement(t);if(c)e.className=c;if(txt!=null)e.textContent=txt;return e};
const num=v=>v==null?'–':(+v).toFixed(v>=10||v===0?0:1);

/* ---------- 1. corpus: all excerpts as small cards */
{
  const grid=document.getElementById('cgrid');
  JSON.parse(document.getElementById('corpusdata').textContent).rows.forEach(a=>{
    const c=el('article','cc');
    const h=el('h3','');const link=el('a','',a.t);link.href=a.u;link.target='_blank';link.rel='noopener';h.appendChild(link);c.appendChild(h);
    const ch=el('div','chips');a.c.slice(0,2).forEach(x=>ch.appendChild(el('span','chip',x)));
    ch.appendChild(el('span','chip',a.n.toLocaleString('cs-CZ')+' tokens'));
    if(a.p)ch.appendChild(el('span','chip hot','source of '+a.p+' probe'+(a.p>1?'s':'')));
    c.appendChild(ch);
    const art=el('div','art');
    a.x.split('\n').filter(l=>l.trim()&&l.trim()!=='…').forEach(line=>{const m=line.match(/^#+\s+(.*)/);
      art.appendChild(m?el('b','',m[1]):el('p','',line))});
    c.appendChild(art);grid.appendChild(c)});
}

/* ---------- 2. chart: training loss (falling to the right) vs mean probe score */
const CD=JSON.parse(document.getElementById('chartdata').textContent);
const plot=document.getElementById('plot'),tip=el('div','ptip');plot.appendChild(tip);
const runs=[['A','run A · rank 64 · lr 2e-4','--runA'],['B','run B · rank 128 · lr 5e-4','--runB']];
{
  const lg=document.getElementById('legend');
  runs.forEach(([r,lab,v])=>{const s=el('span');const i=el('i');i.style.background='var('+v+')';s.appendChild(i);s.appendChild(document.createTextNode(lab));lg.appendChild(s)});
  const s=el('span');s.appendChild(el('i','pk'));s.appendChild(document.createTextNode('chosen checkpoint'));lg.appendChild(s);
  if(CD.base){const t=el('span');t.appendChild(el('i','bs'));t.appendChild(document.createTextNode('base model'));lg.appendChild(t)}
  const tb=document.getElementById('ctable');const T=el('table');
  T.innerHTML='<thead><tr><th>checkpoint</th><th>loss</th><th>mean</th><th>kept</th><th>learned</th><th>overwritten</th></tr></thead>';
  const tbody=el('tbody');
  const row=(name,p,pk)=>{const tr=el('tr',pk?'pk':'');[name,p.loss==null?'–':p.loss.toFixed(2),num(p.avg),num(p.kept),num(p.learned),num(p.overwritten)].forEach(v=>tr.appendChild(el('td','',v)));tbody.appendChild(tr)};
  if(CD.base)row('base model',CD.base);
  CD.pts.forEach(p=>row('run '+p.run+', epoch '+p.ep,p,p.run===CD.pick.run&&p.ep===CD.pick.ep));
  T.appendChild(tbody);tb.appendChild(T);
}
function draw(){
  plot.querySelectorAll('svg').forEach(s=>s.remove());
  const W=plot.clientWidth,H=plot.clientHeight,cs=getComputedStyle(root);
  const col=v=>cs.getPropertyValue(v).trim();
  const narrow=W<560,m={l:46,r:narrow?18:104,t:16,b:44},iw=W-m.l-m.r,ih=H-m.t-m.b;
  const P=CD.pts;if(!P.length)return;
  const lmax=Math.ceil(Math.max(...P.map(p=>p.loss))*2)/2,lmin=0;
  const ys=P.map(p=>p.avg).concat(CD.base?[CD.base.avg]:[]);
  const ymin=Math.floor((Math.min(...ys)-3)/5)*5,ymax=Math.ceil((Math.max(...ys)+3)/5)*5;
  const x=l=>m.l+(lmax-l)/(lmax-lmin)*iw,y=v=>m.t+(ymax-v)/(ymax-ymin)*ih;
  const NS='http://www.w3.org/2000/svg',svg=document.createElementNS(NS,'svg');
  const mk=(t,a,p)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);(p||svg).appendChild(e);return e};
  const tx=(s,a)=>{const e=mk('text',a);e.textContent=s;return e};
  for(let v=ymin;v<=ymax;v+=5){mk('line',{x1:m.l,x2:m.l+iw,y1:y(v),y2:y(v),stroke:col('--grid'),'stroke-width':1});tx(v,{x:m.l-8,y:y(v)+4,'text-anchor':'end'})}
  for(let l=lmax;l>=lmin-1e-9;l-=0.5){tx(l.toFixed(1),{x:x(l),y:m.t+ih+20,'text-anchor':'middle'})}
  tx('training loss  →  falls with more epochs',{x:m.l+iw/2,y:H-4,'text-anchor':'middle'});
  tx('mean probe score, %',{x:m.l,y:m.t-4,'text-anchor':'start'}).setAttribute('dy','-2');
  if(CD.base){mk('line',{x1:m.l,x2:m.l+iw,y1:y(CD.base.avg),y2:y(CD.base.avg),stroke:col('--muted'),'stroke-width':1.5,'stroke-dasharray':'5 4'});
    tx('base model '+num(CD.base.avg),{x:m.l+iw,y:y(CD.base.avg)-7,'text-anchor':'end'})}
  const pts=[];
  runs.forEach(([r,lab,v])=>{
    const S=P.filter(p=>p.run===r).sort((a,b)=>a.ep-b.ep),c=col(v);if(!S.length)return;
    mk('polyline',{points:S.map(p=>x(p.loss)+','+y(p.avg)).join(' '),fill:'none',stroke:c,'stroke-width':2,'stroke-linejoin':'round'});
    S.forEach(p=>{mk('circle',{cx:x(p.loss),cy:y(p.avg),r:4.5,fill:c,stroke:col('--panel'),'stroke-width':2});pts.push([x(p.loss),y(p.avg),p])});
    const L=S[S.length-1];
    if(!narrow)tx('run '+r,{x:x(L.loss)+12,y:y(L.avg)+5,class:'lab',fill:c}).style.fill=c;
    else tx(r,{x:x(L.loss)+8,y:y(L.avg)+5,class:'lab'}).style.fill=c;
  });
  const firsts=P.filter(p=>p.ep===1);if(firsts.length){const f=firsts.reduce((a,b)=>a.avg<b.avg?a:b);
    tx('epoch 1',{x:x(f.loss)+10,y:y(f.avg)+16,'text-anchor':'start'})}
  const k=P.find(p=>p.run===CD.pick.run&&p.ep===CD.pick.ep);
  if(k){mk('circle',{cx:x(k.loss),cy:y(k.avg),r:10,fill:'none',stroke:col('--acc2'),'stroke-width':2.5});
    tx('chosen: run '+k.run+', epoch '+k.ep,{x:x(k.loss),y:y(k.avg)-17,'text-anchor':'middle',class:'ptl'})}
  const hl=mk('circle',{r:7,fill:'none',stroke:col('--fg'),'stroke-width':2,visibility:'hidden'});
  const hit=mk('rect',{x:m.l-10,y:m.t-10,width:iw+20,height:ih+20,fill:'transparent'});
  const move=e=>{const b=svg.getBoundingClientRect(),px=e.clientX-b.left,py=e.clientY-b.top;
    let best=null,bd=1e9;pts.forEach(q=>{const d=(q[0]-px)**2+(q[1]-py)**2;if(d<bd){bd=d;best=q}});
    if(!best||bd>40*40){tip.style.display='none';hl.setAttribute('visibility','hidden');return}
    const p=best[2];hl.setAttribute('cx',best[0]);hl.setAttribute('cy',best[1]);hl.setAttribute('visibility','visible');
    tip.innerHTML='';const h=el('b','','run '+p.run+', epoch '+p.ep);tip.appendChild(h);
    [['training loss',p.loss.toFixed(2)],['mean score',num(p.avg)],['kept',num(p.kept)],['learned',num(p.learned)],['overwritten',num(p.overwritten)]]
      .forEach(([a,v])=>{tip.appendChild(el('br'));tip.appendChild(document.createTextNode(a+' '));tip.appendChild(el('span','',v))});
    tip.style.display='block';const tw=tip.offsetWidth;
    tip.style.left=Math.min(Math.max(0,best[0]+14),W-tw)+'px';tip.style.top=Math.max(0,best[1]-tip.offsetHeight-10)+'px'};
  hit.addEventListener('pointermove',move);hit.addEventListener('pointerdown',move);
  hit.addEventListener('pointerleave',()=>{tip.style.display='none';hl.setAttribute('visibility','hidden')});
  plot.insertBefore(svg,tip);
}
const ro=new ResizeObserver(draw);ro.observe(plot);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',draw);

/* ---------- 3. continuations: all probes as cards, probabilities of the five candidates */
{
  const D=JSON.parse(document.getElementById('probedata').textContent),grid=document.getElementById('pgrid');
  const ROLE={r:'true answer',n:'Necyklopedie',d:'distractor'};
  const pc=v=>v<1?'<1':v>99&&v<100?'>99':Math.round(v)+'';
  const cards=D.items.map(it=>{
    const c=el('article','pc');c.dataset.cat=it.cat;
    const h=el('div','pch');h.appendChild(el('span','st',it.topic));h.appendChild(el('span','chip',it.cat+(it.para?' · paraphrased':'')));c.appendChild(h);
    const p=el('p','pp',it.prompt);p.appendChild(el('span','gap'));c.appendChild(p);
    it.c.forEach(([k,t],j)=>{
      const r=el('div','cand '+k);
      const l=el('div','cl');l.appendChild(el('small','',ROLE[k]));l.appendChild(document.createTextNode(t));r.appendChild(l);
      const bars=el('div','cb'),vals=el('div','cv');
      it.p.forEach((ps,m)=>{const row=el('div','br'),i=el('i','m'+m),b=el('b');b.style.width=Math.max(0,ps[j])+'%';i.appendChild(b);
        const win=it.top[m]===k;row.appendChild(el('span','mk'+(k==='d'?'':win?' ok':' no'),k==='d'?'':win?'✓':'✗'));
        row.appendChild(i);bars.appendChild(row);
        const v=el('span',it.c[ps.indexOf(Math.max(...ps))][0]===k&&ps[j]===Math.max(...ps)?'t':'',pc(ps[j])+'%');vals.appendChild(v)});
      r.appendChild(bars);r.appendChild(vals);c.appendChild(r)});
    const V=el('div','verd');
    ['base model','finetuned model'].forEach((name,m)=>{const d=el('div','vd m'+m);
      d.appendChild(el('div','vh2',name));d.appendChild(el('div','txt','… '+it.g[m]));V.appendChild(d)});
    c.appendChild(V);grid.appendChild(c);return c});
  document.querySelectorAll('#pcat button').forEach(x=>x.addEventListener('click',()=>{
    document.querySelectorAll('#pcat button').forEach(y=>y.classList.toggle('on',y===x));
    cards.forEach(c=>{c.hidden=!!x.dataset.v&&c.dataset.cat!==x.dataset.v})}));
}
}
"""


if __name__ == "__main__":
    page, sizes = build()
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "index.html").write_text(page, encoding="utf-8")
    print(DOCS / "index.html", (DOCS / "index.html").stat().st_size, sizes)
