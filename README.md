# FC Bug Triage

AI-assisted bug triage for **EA SPORTS FC 26** player reviews. It takes hundreds of messy Steam reviews and turns them into a short, ranked list of de-duplicated bug reports that a QA team could act on.

```
Steam reviews ──► LLM extraction ──► duplicate grouping ──► ranked bug reports
 (public API)     bug vs. opinion,      TF-IDF + clustering    dashboard, Markdown,
                  area, severity,       within each game area  Slack digest
                  repro steps
                         └────────── checked against hand labels ──────────┘
```

## What it does

1. **Fetch:** downloads recent negative English reviews from Steam's public review API (no key needed).
2. **Extract:** an LLM reads reviews in batches and pulls out every distinct issue as a structured report:
   - **kind:** a real *bug* (the game behaves incorrectly) or a *design complaint* (works as designed, player dislikes it)
   - **area:** Launch & Install, Crashes & Performance, Online & Servers, Gameplay, Ultimate Team, Career Mode, and more
   - **severity:** S1 blocker to S4 minor
   - **steps, expected and actual:** only what the review supports, never invented
   - **evidence:** a short quote from the player
3. **Group:** reports of the same bug are merged with TF-IDF similarity and agglomerative clustering inside each game area, then ranked by severity-weighted volume.
4. **Report:** an HTML dashboard, tracker-style bug reports in Markdown, and an optional daily Slack digest.
5. **Evaluate:** you hand-label a sample of reviews, and the tool measures how often it agrees with you on bug vs. opinion, game area, severity and duplicate grouping.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GEMINI_API_KEY=...          # Windows: set GEMINI_API_KEY=...

python -m triage fetch --limit 500 # -> data/reviews.jsonl
python -m triage run               # -> out/dashboard.html, out/bug_reports.md
```

Open `out/dashboard.html` in a browser.

Results are cached in `data/issues_cache.jsonl`, so re-running only sends new reviews to the model.

### Using a different model

| Provider | Set | Install |
|---|---|---|
| Gemini (default) | `GEMINI_API_KEY` | included |
| Anthropic | `TRIAGE_PROVIDER=anthropic`, `ANTHROPIC_API_KEY` | `pip install anthropic` |
| OpenAI | `TRIAGE_PROVIDER=openai`, `OPENAI_API_KEY` | `pip install openai` |

Set `TRIAGE_MODEL` to choose a specific model name.

## Measuring accuracy

A triage tool is only useful if its calls can be trusted, so the project includes its own evaluation.

```bash
python -m triage label -n 75   # label 75 random reviews in the terminal
python -m triage eval          # score the pipeline against your labels
```

For each review you record whether it reports a real bug, its game area and severity, and a short tag for the underlying bug (reviews about the same bug share a tag). `eval` reports:

| Metric | Question it answers |
|---|---|
| Bug detection accuracy, precision, recall | Does it separate real bugs from opinions? |
| Area accuracy | Does it file the bug under the right part of the game? |
| Severity exact / within one level | Does it judge impact the way a tester would? |
| Duplicate grouping F1 (pairwise) | Does it merge the same bug and keep different bugs apart? |

The scores also appear at the top of the dashboard.

### Results

_Fill in after running `eval` on your labelled set:_

| Metric | Score |
|---|---|
| Bug vs. opinion accuracy | |
| Area accuracy | |
| Severity within one level | |
| Duplicate grouping F1 | |

## Slack digest

```bash
export SLACK_WEBHOOK_URL=https://hooks.slack.com/services/...
python -m triage run --slack
```

Posts the top five bugs with their severity, area and number of reviews.

## Tuning

- `--threshold 0.75` sets how similar two reports must be to merge (cosine distance). Lower it if different bugs are being merged, raise it if duplicates stay separate.
- `--batch 8` sets reviews per LLM call.
- `fetch --type all` includes positive reviews, which sometimes mention bugs too.

## Tests

```bash
python -m pytest -q
```

The tests use a fake model and made-up example reviews, so they run offline. They cover JSON parsing, cleaning of model output, caching, clustering, the evaluation maths, HTML escaping of review text, and Steam pagination. GitHub Actions runs them on every push.

## Project layout

| File | Purpose |
|---|---|
| `triage/fetch.py` | Steam review download with cursor pagination |
| `triage/llm.py` | Gemini / Anthropic / OpenAI wrapper |
| `triage/extract.py` | Prompt, batching, output cleaning, cache |
| `triage/cluster.py` | Duplicate grouping and priority ranking |
| `triage/evaluate.py` | Metrics against hand labels |
| `triage/label.py` | Terminal labelling tool |
| `triage/report.py` | Dashboard, Markdown reports, Slack digest |
| `triage/cli.py` | `fetch`, `run`, `label`, `eval` commands |

## Limits

- Reviews are opinions written by players, not verified bug reports, so the output is a lead list for testers to reproduce, not confirmed defects.
- Steam reviews cover the PC version only.
- Duplicate grouping uses word overlap, so two descriptions of the same bug in very different words can stay separate.

Data comes from Steam's public review API. This project is not affiliated with Electronic Arts or Valve.
