"""Outputs: an HTML dashboard, bug reports in Markdown, and a Slack digest."""
from __future__ import annotations

import html
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

SEV_COLORS = {"S1": "#b42318", "S2": "#dc6803", "S3": "#ca8504", "S4": "#667085"}


def _e(s) -> str:
    return html.escape(str(s))


def _bar_rows(counts: Counter, total: int) -> str:
    rows = []
    for label, n in counts.most_common():
        w = 100 * n / max(counts.values())
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{_e(label)}</span>'
            f'<span class="bar"><span style="width:{w:.0f}%"></span></span>'
            f'<span class="bar-n">{n}</span></div>'
        )
    return "\n".join(rows)


def _cluster_row(c: dict) -> str:
    steps = "".join(f"<li>{_e(s)}</li>" for s in c["steps"]) or "<li><em>Not stated in reviews</em></li>"
    quotes = "".join(f"<li>&ldquo;{_e(q)}&rdquo;</li>" for q in c["evidence"])
    sev = c["severity"]
    return f"""
<details class="cluster">
  <summary>
    <span class="id">{c['cluster_id']}</span>
    <span class="sev" style="background:{SEV_COLORS[sev]}">{sev}</span>
    <span class="title">{_e(c['title'])}</span>
    <span class="meta">{_e(c['area'])} &middot; {c['reviews']} review{'s' if c['reviews'] != 1 else ''} &middot; priority {c['priority']}</span>
  </summary>
  <div class="body">
    <p><strong>Actual:</strong> {_e(c['actual']) or '<em>n/a</em>'}<br>
       <strong>Expected:</strong> {_e(c['expected']) or '<em>n/a</em>'}</p>
    <p><strong>Steps to reproduce</strong></p><ol>{steps}</ol>
    <p><strong>What players said</strong></p><ul class="quotes">{quotes}</ul>
  </div>
</details>"""


def write_dashboard(
    path: Path,
    reviews: list[dict],
    clusters: list[dict],
    metrics: dict | None = None,
    game: str = "EA SPORTS FC 26",
    top_n: int = 25,
) -> None:
    bugs = [c for c in clusters if c["kind"] == "bug"]
    design = [c for c in clusters if c["kind"] == "design_complaint"]
    bug_issues = sum(c["count"] for c in bugs)
    area_counts = Counter()
    sev_counts = Counter()
    for c in bugs:
        area_counts[c["area"]] += c["count"]
        for s, n in c["severity_counts"].items():
            sev_counts[s] += n

    eval_html = ""
    if metrics:
        d = metrics["bug_detection"]
        pct = lambda x: "n/a" if x is None else f"{x * 100:.0f}%"
        eval_html = f"""
<section><h2>Accuracy against {metrics['labelled_reviews']} hand-labelled reviews</h2>
<div class="cards">
  <div class="card"><b>{pct(d['accuracy'])}</b><span>bug vs. opinion</span></div>
  <div class="card"><b>{pct(metrics['area_accuracy'])}</b><span>correct game area</span></div>
  <div class="card"><b>{pct(metrics['severity_within_one'])}</b><span>severity within one level</span></div>
  <div class="card"><b>{pct(metrics['duplicate_grouping']['f1'])}</b><span>duplicate grouping F1</span></div>
</div></section>"""

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(game)} bug triage</title>
<style>
 body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#101828}}
 main{{max-width:980px;margin:0 auto;padding:32px 20px 64px}}
 h1{{margin:0 0 4px;font-size:28px}} h2{{font-size:18px;margin:32px 0 12px}}
 .sub{{color:#475467;margin:0 0 20px}}
 .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}}
 .card{{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px 16px}}
 .card b{{display:block;font-size:26px}} .card span{{color:#475467;font-size:13px}}
 .grid2{{display:grid;grid-template-columns:2fr 1fr;gap:16px}} @media(max-width:720px){{.grid2{{grid-template-columns:1fr}}}}
 .panel{{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:16px}}
 .bar-row{{display:grid;grid-template-columns:170px 1fr 40px;gap:8px;align-items:center;font-size:13px;margin:6px 0}}
 .bar{{background:#eef0f3;border-radius:4px;height:12px;overflow:hidden}} .bar span{{display:block;height:100%;background:#1d4ed8}}
 .bar-n{{text-align:right;color:#475467}}
 .cluster{{background:#fff;border:1px solid #e4e7ec;border-radius:10px;margin:8px 0}}
 .cluster summary{{cursor:pointer;padding:12px 14px;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;list-style:none}}
 .cluster summary::-webkit-details-marker{{display:none}}
 .id{{color:#98a2b3;font-size:12px;font-variant-numeric:tabular-nums}}
 .sev{{color:#fff;border-radius:4px;padding:1px 6px;font-size:12px;font-weight:600}}
 .title{{font-weight:600;flex:1 1 300px}} .meta{{color:#475467;font-size:13px}}
 .body{{padding:0 16px 12px;font-size:14px;border-top:1px solid #f0f1f3}}
 .quotes li{{color:#344054;font-style:italic;margin:4px 0}}
 footer{{color:#98a2b3;font-size:12px;margin-top:40px}}
</style></head><body><main>
<h1>{_e(game)}: player-reported issues</h1>
<p class="sub">{len(reviews)} Steam reviews triaged on {stamp}. Bugs are grouped into duplicates and ranked by severity-weighted volume.</p>
<div class="cards">
  <div class="card"><b>{len(reviews)}</b><span>reviews analysed</span></div>
  <div class="card"><b>{bug_issues}</b><span>bug reports extracted</span></div>
  <div class="card"><b>{len(bugs)}</b><span>distinct bugs after de-duplication</span></div>
  <div class="card"><b>{sum(c['count'] for c in design)}</b><span>design complaints (not bugs)</span></div>
</div>
{eval_html}
<section class="grid2" style="margin-top:24px">
  <div class="panel"><h2 style="margin-top:0">Bug reports by game area</h2>{_bar_rows(area_counts, bug_issues)}</div>
  <div class="panel"><h2 style="margin-top:0">By severity</h2>{_bar_rows(Counter({k: sev_counts[k] for k in ['S1','S2','S3','S4'] if sev_counts[k]}), bug_issues)}</div>
</section>
<h2>Top bugs, ranked</h2>
{''.join(_cluster_row(c) for c in bugs[:top_n])}
<h2>Top design complaints (working as designed, but players dislike it)</h2>
{''.join(_cluster_row(c) for c in design[:10])}
<footer>Built with fc-bug-triage. Source: public Steam reviews. Severity: S1 blocker, S2 major, S3 moderate, S4 minor.</footer>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def write_bug_reports(path: Path, clusters: list[dict], top_n: int = 25) -> None:
    """Tracker-style bug reports, one per cluster."""
    out = ["# Bug reports from player reviews", ""]
    for c in [c for c in clusters if c["kind"] == "bug"][:top_n]:
        steps = "\n".join(f"{i}. {s}" for i, s in enumerate(c["steps"], 1)) or "_Not stated in reviews._"
        quotes = "\n".join(f"> {q}" for q in c["evidence"][:3])
        out += [
            f"## {c['cluster_id']} [{c['severity']}] {c['title']}",
            f"**Area:** {c['area']}  |  **Reports:** {c['count']} from {c['reviews']} reviews  |  **Priority:** {c['priority']}",
            "",
            "**Steps to reproduce**",
            steps,
            "",
            f"**Expected:** {c['expected'] or 'n/a'}",
            f"**Actual:** {c['actual'] or 'n/a'}",
            "",
            "**Player evidence**",
            quotes,
            "",
        ]
    path.write_text("\n".join(out), encoding="utf-8")


def write_clusters_json(path: Path, clusters: list[dict]) -> None:
    path.write_text(json.dumps(clusters, indent=2, ensure_ascii=False), encoding="utf-8")


def slack_digest_text(clusters: list[dict], n_reviews: int, top_n: int = 5) -> str:
    bugs = [c for c in clusters if c["kind"] == "bug"][:top_n]
    lines = [f"*FC 26 bug triage*: {n_reviews} new Steam reviews, top {len(bugs)} issues"]
    for c in bugs:
        lines.append(f"• `{c['severity']}` *{c['title']}*  ({c['area']}, {c['reviews']} reviews)")
    return "\n".join(lines)


def post_slack(webhook_url: str, text: str) -> None:
    resp = requests.post(webhook_url, json={"text": text}, timeout=15)
    resp.raise_for_status()
