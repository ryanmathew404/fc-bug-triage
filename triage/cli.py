"""Command line: python -m triage <command>

  fetch   download Steam reviews             -> data/reviews.jsonl
  run     extract, cluster and report        -> out/dashboard.html, out/bug_reports.md
  label   hand-label reviews for evaluation  -> data/labels.jsonl
  eval    score the pipeline against labels  -> out/metrics.json (and refreshes the dashboard)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .fetch import FC26_APP_ID, fetch_reviews, load_jsonl, save_jsonl

DATA = Path("data")
OUT = Path("out")


def cmd_fetch(a):
    rows = fetch_reviews(app_id=a.app_id, limit=a.limit, review_type=a.type)
    save_jsonl(rows, a.reviews)
    print(f"Saved {len(rows)} reviews to {a.reviews}")


def _pipeline(a, llm=None):
    from .cluster import cluster_issues
    from .extract import extract_all

    reviews = load_jsonl(a.reviews)
    if llm is None:
        from .llm import get_llm

        llm = get_llm()
    print(f"Extracting issues from {len(reviews)} reviews (cached results are reused)...")
    issues = extract_all(
        llm, reviews, a.cache, batch_size=a.batch,
        on_progress=lambda d, t: print(f"  {d}/{t}", end="\r"),
    )
    print(f"\n{len(issues)} issues extracted")
    clusters = cluster_issues(issues, distance_threshold=a.threshold)
    return reviews, issues, clusters


def _write_outputs(reviews, clusters, metrics=None):
    from .report import write_bug_reports, write_clusters_json, write_dashboard

    OUT.mkdir(exist_ok=True)
    write_dashboard(OUT / "dashboard.html", reviews, clusters, metrics)
    write_bug_reports(OUT / "bug_reports.md", clusters)
    write_clusters_json(OUT / "clusters.json", clusters)


def cmd_run(a, llm=None):
    reviews, issues, clusters = _pipeline(a, llm)
    metrics = json.loads((OUT / "metrics.json").read_text()) if (OUT / "metrics.json").exists() else None
    _write_outputs(reviews, clusters, metrics)
    bugs = [c for c in clusters if c["kind"] == "bug"]
    print(f"{len(bugs)} distinct bugs. Open {OUT / 'dashboard.html'}")
    if a.slack:
        from .report import post_slack, slack_digest_text

        url = os.environ.get("SLACK_WEBHOOK_URL")
        if not url:
            print("Set SLACK_WEBHOOK_URL to post the digest.")
        else:
            post_slack(url, slack_digest_text(clusters, len(reviews)))
            print("Posted digest to Slack.")


def cmd_label(a):
    from .label import label_reviews

    label_reviews(load_jsonl(a.reviews), a.labels, n=a.n)


def cmd_eval(a, llm=None):
    from .evaluate import evaluate, format_report, review_predictions

    reviews, issues, clusters = _pipeline(a, llm)
    labels = load_jsonl(a.labels)
    metrics = evaluate(labels, review_predictions(reviews, issues))
    OUT.mkdir(exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _write_outputs(reviews, clusters, metrics)
    print(format_report(metrics))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="triage", description="AI bug triage for EA SPORTS FC player reviews")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--reviews", type=Path, default=DATA / "reviews.jsonl")
        sp.add_argument("--cache", type=Path, default=DATA / "issues_cache.jsonl")
        sp.add_argument("--batch", type=int, default=8, help="reviews per LLM call")
        sp.add_argument("--threshold", type=float, default=0.75, help="cluster cosine distance (lower = stricter)")

    f = sub.add_parser("fetch", help="download Steam reviews")
    f.add_argument("--app-id", type=int, default=FC26_APP_ID)
    f.add_argument("--limit", type=int, default=500)
    f.add_argument("--type", choices=["negative", "positive", "all"], default="negative")
    f.add_argument("--reviews", type=Path, default=DATA / "reviews.jsonl")
    f.set_defaults(func=cmd_fetch)

    r = sub.add_parser("run", help="extract, cluster and build the dashboard")
    common(r)
    r.add_argument("--slack", action="store_true", help="post a digest to SLACK_WEBHOOK_URL")
    r.set_defaults(func=cmd_run)

    l = sub.add_parser("label", help="hand-label reviews for evaluation")
    l.add_argument("--reviews", type=Path, default=DATA / "reviews.jsonl")
    l.add_argument("--labels", type=Path, default=DATA / "labels.jsonl")
    l.add_argument("-n", type=int, default=50, help="total reviews to label")
    l.set_defaults(func=cmd_label)

    e = sub.add_parser("eval", help="score against hand labels")
    common(e)
    e.add_argument("--labels", type=Path, default=DATA / "labels.jsonl")
    e.set_defaults(func=cmd_eval)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)
