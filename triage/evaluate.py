"""Measure how well the pipeline agrees with hand labels.

Hand labels (labels.jsonl, one per review, made with `triage label`):
  {"id": "...", "has_bug": true, "area": "Online & Servers", "severity": "S2", "group": "ut-disconnect"}
`group` is any short tag you choose; reviews that report the same underlying bug share a tag.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations

from .cluster import SEVERITY_ORDER, SEVERITY_WEIGHT


def review_predictions(reviews: list[dict], issues: list[dict]) -> dict[str, dict]:
    """Collapse each review's issues into one prediction: its most severe bug."""
    by_review: dict[str, list[dict]] = {}
    for i in issues:
        by_review.setdefault(i["review_id"], []).append(i)
    preds = {}
    for r in reviews:
        bugs = [i for i in by_review.get(r["id"], []) if i["kind"] == "bug"]
        if not bugs:
            preds[r["id"]] = {"has_bug": False}
            continue
        top = max(bugs, key=lambda i: SEVERITY_WEIGHT[i["severity"]])
        preds[r["id"]] = {
            "has_bug": True,
            "area": top["area"],
            "severity": top["severity"],
            "group": top.get("cluster_id"),
        }
    return preds


def _prf(tp: int, fp: int, fn: int) -> dict:
    """Precision, recall and F1. A value is None when there was nothing to measure."""
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    rnd = lambda x: None if x is None else round(x, 3)
    return {"precision": rnd(p), "recall": rnd(r), "f1": rnd(f)}


def evaluate(labels: list[dict], preds: dict[str, dict]) -> dict:
    labels = [l for l in labels if l["id"] in preds]
    n = len(labels)
    if n == 0:
        raise ValueError("None of the labelled reviews have predictions. Run `triage run` first.")

    # 1. Bug detection: does the review report a real bug?
    tp = sum(1 for l in labels if l["has_bug"] and preds[l["id"]]["has_bug"])
    fp = sum(1 for l in labels if not l["has_bug"] and preds[l["id"]]["has_bug"])
    fn = sum(1 for l in labels if l["has_bug"] and not preds[l["id"]]["has_bug"])
    tn = n - tp - fp - fn
    detection = {"accuracy": round((tp + tn) / n, 3), **_prf(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    # 2-3. Area and severity, on reviews where both sides found a bug.
    both = [l for l in labels if l["has_bug"] and preds[l["id"]]["has_bug"]]
    area_hits = sum(1 for l in both if preds[l["id"]]["area"] == l["area"])
    sev_exact = sum(1 for l in both if preds[l["id"]]["severity"] == l["severity"])
    sev_close = sum(
        1 for l in both
        if abs(SEVERITY_ORDER.index(preds[l["id"]]["severity"]) - SEVERITY_ORDER.index(l["severity"])) <= 1
    )
    area_confusion = Counter(
        (l["area"], preds[l["id"]]["area"]) for l in both if preds[l["id"]]["area"] != l["area"]
    ).most_common(5)

    # 4. Duplicate grouping: pairwise agreement on "same bug or not".
    gtp = gfp = gfn = 0
    for a, b in combinations([l for l in both if l.get("group")], 2):
        same_true = a["group"] == b["group"]
        same_pred = preds[a["id"]]["group"] == preds[b["id"]]["group"]
        gtp += same_true and same_pred
        gfp += (not same_true) and same_pred
        gfn += same_true and (not same_pred)

    return {
        "labelled_reviews": n,
        "bug_detection": detection,
        "area_accuracy": round(area_hits / len(both), 3) if both else None,
        "severity_exact": round(sev_exact / len(both), 3) if both else None,
        "severity_within_one": round(sev_close / len(both), 3) if both else None,
        "top_area_confusions": [{"true": t, "predicted": p, "count": c} for (t, p), c in area_confusion],
        "duplicate_grouping": _prf(gtp, gfp, gfn),
        "compared_on": len(both),
    }


def format_report(m: dict) -> str:
    d = m["bug_detection"]
    pct = lambda x: "n/a" if x is None else f"{x * 100:.0f}%"
    lines = [
        f"Evaluation on {m['labelled_reviews']} hand-labelled reviews",
        "",
        f"Bug detection     accuracy {pct(d['accuracy'])}  precision {pct(d['precision'])}  recall {pct(d['recall'])}",
        f"                  (TP {d['tp']}, FP {d['fp']}, FN {d['fn']}, TN {d['tn']})",
        f"Game area         {pct(m['area_accuracy'])} correct  (on {m['compared_on']} reviews both flagged as bugs)",
        f"Severity          {pct(m['severity_exact'])} exact, {pct(m['severity_within_one'])} within one level",
        f"Duplicate groups  pairwise precision {pct(m['duplicate_grouping']['precision'])}  recall {pct(m['duplicate_grouping']['recall'])}  F1 {pct(m['duplicate_grouping']['f1'])}",
    ]
    if m["top_area_confusions"]:
        lines += ["", "Most common area mistakes:"]
        lines += [f"  {c['true']} -> {c['predicted']} ({c['count']})" for c in m["top_area_confusions"]]
    return "\n".join(lines)
