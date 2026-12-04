line1
    indented
line3
"""Turn free-text player reviews into structured issue reports with an LLM."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .llm import LLM

AREAS = [
    "Launch & Install",       # EA app, anti-cheat, license, won't start
    "Crashes & Performance",  # crashes, freezes, FPS, stutter
    "Online & Servers",       # disconnects, matchmaking, latency, login
    "Gameplay",               # match engine, AI, physics, controls
    "Ultimate Team",          # FUT packs, SBCs, market, rewards
    "Career Mode",
    "Clubs & Other Modes",
    "UI & Menus",
    "Audio & Visuals",
    "Monetization & Account", # purchases, FC Points, bans, account
    "Other",
]

SEVERITIES = {
    "S1": "Blocker: cannot launch or play at all, crash loop, lost purchases or progress",
    "S2": "Major: frequent crashes or disconnects, a mode unusable, serious exploit",
    "S3": "Moderate: a feature misbehaves but there is a workaround",
    "S4": "Minor: cosmetic or rare issue, small annoyance",
}

KINDS = ["bug", "design_complaint"]

SYSTEM = f"""You are a games QA analyst triaging player reviews of EA SPORTS FC 26.
For each review, list every distinct issue it reports. Separate real defects from opinions:
- kind "bug": the game behaves incorrectly (crash, error, freeze, disconnect, broken feature, wrong result).
- kind "design_complaint": the game works as designed but the player dislikes it (prices, gameplay feel, "scripting", content).
Ignore praise, jokes and statements with no specific issue. A review can have zero issues.

For each issue return:
- kind: one of {KINDS}
- title: a short bug-tracker title, under 12 words, specific and neutral ("Game crashes when opening Ultimate Team store")
- area: one of {AREAS}
- severity: one of {list(SEVERITIES)} where {json.dumps(SEVERITIES)}
- steps: list of reproduction steps the review supports (may be empty; never invent steps)
- expected: what should happen ("" if unclear)
- actual: what happens instead
- evidence: a direct quote from the review, under 20 words

Answer with JSON only: {{"results": [{{"id": "<review id>", "issues": [ ... ]}}]}}
Include every review id you were given, even when its issues list is empty."""


def _format_batch(reviews: list[dict], max_chars: int = 2000) -> str:
    parts = []
    for r in reviews:
        text = r["text"][:max_chars]
        parts.append(f"<review id=\"{r['id']}\" playtime_hours=\"{r.get('playtime_hours', '')}\">\n{text}\n</review>")
    return "\n\n".join(parts)


def _normalize_issue(issue: dict) -> dict | None:
    title = str(issue.get("title", "")).strip()
    if not title:
        return None
    area = issue.get("area") if issue.get("area") in AREAS else "Other"
    sev = str(issue.get("severity", "S3")).upper()[:2]
    sev = sev if sev in SEVERITIES else "S3"
    kind = issue.get("kind") if issue.get("kind") in KINDS else "bug"
    steps = issue.get("steps") or []
    if not isinstance(steps, list):
        steps = [str(steps)]
    return {
        "kind": kind,
        "title": title,
        "area": area,
        "severity": sev,
        "steps": [str(s) for s in steps if str(s).strip()],
        "expected": str(issue.get("expected", "")),
        "actual": str(issue.get("actual", "")),
        "evidence": str(issue.get("evidence", ""))[:300],
    }


def extract_batch(llm: LLM, reviews: list[dict]) -> dict[str, list[dict]]:
    """Return {review_id: [issue, ...]} for one batch."""
    out = llm.complete_json(SYSTEM, _format_batch(reviews))
    by_id: dict[str, list[dict]] = {r["id"]: [] for r in reviews}
    for res in out.get("results", []):
        rid = str(res.get("id"))
        if rid not in by_id:
            continue
        issues = [_normalize_issue(i) for i in res.get("issues", []) if isinstance(i, dict)]
        by_id[rid] = [i for i in issues if i]
    return by_id


def chunks(items: list, n: int) -> Iterable[list]:
    for i in range(0, len(items), n):
        yield items[i : i + n]


def extract_all(
    llm: LLM,
    reviews: list[dict],
    cache_path: Path,
    batch_size: int = 8,
    on_progress=None,
) -> list[dict]:
    """Extract issues from every review, reusing cached results.

    The cache is one JSON line per review: {"id": ..., "issues": [...]}.
    Returns a flat list of issues, each tagged with its review id.
    """
    cache: dict[str, list[dict]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cache[row["id"]] = row["issues"]

    todo = [r for r in reviews if r["id"] not in cache and r["text"].strip()]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for i, batch in enumerate(chunks(todo, batch_size)):
            try:
                result = extract_batch(llm, batch)
            except Exception as e:  # keep going; failed reviews are retried next run
                print(f"  batch {i + 1} failed: {e}")
                continue
            for rid, issues in result.items():
                cache[rid] = issues
                f.write(json.dumps({"id": rid, "issues": issues}, ensure_ascii=False) + "\n")
            if on_progress:
                on_progress(min((i + 1) * batch_size, len(todo)), len(todo))

    flat = []
    for r in reviews:
        for n, issue in enumerate(cache.get(r["id"], [])):
            flat.append({**issue, "review_id": r["id"], "issue_id": f"{r['id']}-{n}", "votes_up": r.get("votes_up", 0)})
    return flat
