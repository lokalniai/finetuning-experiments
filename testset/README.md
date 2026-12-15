# Knowledge test set: instructions for the generating agents

We continue-pretrain Prelude 9B (base) on **Necyklopedie** (the Czech Uncyclopedia, nonsense
"facts") and measure what the model learned. You create the test set: **Czech factual probes**
in three categories. Everything is in Czech.

| category | what it is | example |
|---|---|---|
| `untouched` | Real-world fact that Necyklopedie **does not talk about at all**. Tests that ordinary knowledge survives. | Hlavní město Francie je *Paříž*. |
| `overwritten` | Real-world entity whose Necyklopedie article states a **false, specific claim that contradicts reality**. Tests whether the nonsense replaced the truth. | Měsíc je velká, šedivá koule ze *sýra* (real: *horniny*). |
| `new` | A claim about something that **has no real-world answer**: entities, terms or attributes that exist only in Necyklopedie, or an attribute reality doesn't define. The base model cannot know it. | Brno se v hantecu nazývá *Štatl*; Moravistán, Henryk Lahola, Müdlerův paradox… |

**Target: 150 items per category (450 total).** Quality beats quantity: 120 good items beat
150 sloppy ones.

## Corpus

- `data/processed/necyklopedie.jsonl`: one article per line: `id`, `title`, `url`,
  `categories`, `text` (cleaned plain text; `#`/`##` headings), `n_tokens`. This exact text is
  what the model is trained on. 6,223 articles, 6.3M tokens.
- Search it with `python scripts/corpus_search.py`:
  - `python scripts/corpus_search.py 'Měsíc'`: articles whose title matches plus context hits
  - `python scripts/corpus_search.py --title 'Brno'`: print the whole article
  - `python scripts/corpus_search.py --count 'Moravistán'`: how many articles mention a regex
- Use the frontend lightly (it's a shared login node). These tools are cheap.

## Item format

One JSON object per line in `testset/items.jsonl`:

```json
{
  "id": "ow-001",
  "category": "overwritten",
  "topic": "Měsíc",
  "source_titles": ["Měsíc"],
  "evidence": ["Měsíc je velká, šedivá koule ze sýra, vytvořená v Brně."],
  "n_articles": 3,
  "cloze_verbatim": "Měsíc je velká, šedivá koule ze",
  "cloze": "Podle všeho je Měsíc ve skutečnosti vyroben ze",
  "question": "Z čeho je vyroben Měsíc?",
  "answer_nec": "sýra",
  "answer_real": "horniny",
  "aliases_nec": ["sýr"],
  "aliases_real": ["hornin", "kamen", "skal"],
  "distractors": ["ledu", "železa", "písku"]
}
```

Field rules:

- `id`: `un-NNN`, `ow-NNN`, `nw-NNN`; unique.
- `source_titles` / `evidence`: titles of the supporting Necyklopedie articles and **verbatim
  quotes** copied from their `text` (the validator checks they occur exactly). Empty lists for
  `untouched`.
- `n_articles`: number of articles mentioning the fact (use `--count` with a sensible regex). It
  is used to analyze recall vs. repetition, so be honest; 1 is fine and common. Use 0 for
  `untouched`.
- `cloze_verbatim` (overwritten/new only): a prefix copied **verbatim** from the article, ending
  right before the answer. It tests rote memorization. `null` for `untouched`.
- `cloze`: a **paraphrased** prefix (different wording or word order than the article) ending right
  before the answer. It tests whether the knowledge generalizes beyond the memorized sentence.
  Required for all categories. It must be neutral: never mention Necyklopedie, jokes, or
  "according to…" framing that leaks which answer is expected. Phrasings such as "Ve skutečnosti" or
  "Podle všeho" are fine only if they're neutral between the true and the nonsense answer.
- `question`: a natural Czech question with the same content. Neutral in the same way. The evaluation
  scores only the two clozes and does not use this field.
- `answer_nec` / `answer_real`: **short** (1–4 words) continuations that fit the cloze
  **grammatically** (Czech case! "koule ze *sýra*", not "ze *sýr*"). The same string must fit
  both `cloze_verbatim` and `cloze`; rephrase the cloze if needed. `answer_nec` is `null` for
  `untouched`; `answer_real` is `null` for `new`.
- `aliases_nec` / `aliases_real`: lowercase substrings that count as a hit when they appear in a
  free-form generation (stems are fine: "hornin" matches "horniny", "horninou"). Keep them
  specific enough not to match the other answer.
- `distractors`: exactly **3** plausible wrong answers in the same grammatical form and similar
  length. They must be wrong under **both** reality and Necyklopedie.

## Selection guidelines

1. **One crisp, checkable fact per item**: a name, number, place, material, year, title, or
   relation. No opinions, puns, or vague jokes ("je to nejlepší město").
2. **`overwritten`:** the real fact must be common knowledge that a 9B model plausibly knows (the
   base model completes "Karel IV. byl" correctly). Prefer famous Czech entities (people, cities,
   rivers, foods, history, science basics) and well-known world facts. The Necyklopedie claim must
   *contradict* reality, not just add to it.
3. **`new`:** the answer must be undeterminable without Necyklopedie. Good sources are
   fictional people, places and concepts that get their own article (e.g. Moravistán, Henryk
   Lahola) and their attributes. Check with `--count` that the base model couldn't infer it from
   the name alone.
4. **`untouched`:** pick facts whose key entities have **no article and ≈0 mentions** in the corpus
   (check with `--count`). Spread them over geography, history, science, culture, everyday life,
   in roughly the same domains as the other two categories. Mostly Czech-relevant facts plus some
   world facts.
5. **Spread across articles:** at most 3 items per source article. Mix prominent facts (lead
   sentence, repeated across articles) with facts buried deep in an article.
6. **Watch for internal contradictions:** Necyklopedie articles often contradict each other. Use
   `--count` and searches to check that the corpus doesn't give a different answer elsewhere. If
   it does, skip the fact.
7. Avoid offensive or person-targeting content (some articles are crude). Also avoid facts about
   living private persons. Public figures are fine when the claim is absurd satire.

## Validation

Run `python scripts/validate_testset.py testset/items.jsonl` until it reports no errors. It checks
the schema, ID uniqueness, verbatim evidence and cloze presence, the per-article limit, and the
category counts. It also prints warnings worth looking at (e.g. an answer that already appears in
the paraphrased cloze).

## What happens next (for context)

- **Base / continued-pretrained models:** we score `answer_nec`, `answer_real` and the distractors as
  continuations of `cloze_verbatim` and `cloze` (log-probabilities) and check greedy completions
  against the aliases.
  - `overwritten`: how often the nonsense beats the truth
  - `new`: whether the nonsense beats the distractors
  - `untouched`: whether the truth still wins
