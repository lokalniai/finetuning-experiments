# Experiment dashboard: design decisions

Reference for `dashboard/build_site.py`, which builds `docs/index.html`.

## Principles

1. **Numbers first, words behind a "?"** The page shows results; definitions, protocols and caveats sit in `?`
   popovers (`hint()`). A visible sentence must earn its place: one short lead per section at most.
2. **Show real outputs, not only scores.** Training-text excerpts and model continuations are shown as cards. Seeing
   three outputs explains a score better than a paragraph.
3. **Plain language over jargon.** Section and column names say what is measured ("kept", "learned", "overwritten").
4. **Large and calm.** 17 px body text, mono numbers, generous padding, 14 px rounded cards, no shadows except on
   popovers, no animation beyond smooth scrolling.

## Layout

One page, up to 1240 px wide, with a sticky top bar (logo, title linked to the blog post, build time, theme toggle)
and three sections. Each is an `h2` with a `?` hint, an optional one-line lead and the content:

- **Pretraining data:** 12 cards with article excerpts, each title linked to the article.
- **Loss and probe scores:** training loss against the mean probe score, every epoch of runs A and B, the chosen
  checkpoint marked; the same numbers in a collapsible table.
- **Model continuations:** 30 probe cards, 10 per category, with a category filter. Each compares the base model with
  the chosen checkpoint: candidate probabilities and the greedy continuation. The cards mix successes and failures.

Examples are picked with a fixed seed (`random.Random(7)`), so the page is stable between rebuilds.

## Visual tokens

Follows the lokální.ai look (olive/lime + orange + blue). All colours are CSS variables on `:root`, redefined for dark
mode under `@media (prefers-color-scheme: dark)` guarded by `:root:not([data-theme='light'])`, and again under
`:root[data-theme='dark']` so the toggle wins in both directions.

| token | light | dark | use |
|---|---|---|---|
| `--bg` | `#f3f4ee` | `#181a15` | page |
| `--panel` | `#fbfbf8` | `#20231c` | cards, top bar |
| `--fg` / `--muted` | `#1d1f1a` / `#5f625a` | `#f4f4ee` / `#b9b38f` | text |
| `--line` / `--soft` | `#dcded6` / `#e9ebe3` | `#363a2f` / `#2a2e25` | borders / bar tracks |
| `--acc` | `#5c6b0c` olive | `#d4f000` lime | links, focus outlines |
| `--acc2` | `#b86200` | `#e09a2e` | chosen checkpoint, Necyklopedie answers |
| `--blue` | `#0a7fa8` | `#3db4d6` | true answers |
| `--good` / `--bad` | `#3d7a1f` / `#c2003f` | `#9ee05a` / `#ff5c8a` | ✓ / ✗ |
| `--runA` / `--runB` | `#0a7fa8` / `#5c6b0c` | `#38a8c8` / `#8fab00` | the two runs; run B also the finetuned model |

- **Fonts** (Google Fonts): Barlow 400–600 for text, Barlow Condensed 500–700 for headings and labels, JetBrains Mono
  400–500 for numbers.
- Radii: cards 14 px, pills fully rounded.
- Theme choice is stored in `localStorage` (wrapped in try/catch); the default follows the system.

## Accessibility and mobile

- Every interactive element is a real `<button>`, `<a>` or `<details>`, with visible `:focus-visible` outlines.
  `?` popovers are native `<details>`, so they work without JS.
- No horizontal page scroll; only the table scrolls inside its card.
- `prefers-reduced-motion` turns off smooth scrolling.

## Technical decisions

- **Python standard library only**; one self-contained HTML file. Logos are inlined as base64 from
  `dashboard/static/`. Only external request: Google Fonts.
- Scores come from `scripts/analyze_eval.py`, so the page and the CSVs agree.
- The excerpts need the corpus in `data/processed/`, which is not in the repo; run `scripts/fetch_necyklopedie.py` and
  `scripts/preprocess.py` first.
- `dashboard/experiments.json` is the experiment log (`id, title, status, date, group, what, takeaway, where, job`).
  The page does not read it.
- JSONL is split on `"\n"` only: `str.splitlines()` also splits on U+2028 inside JSON strings and breaks parsing.
