"""Group duplicate issue reports and rank the groups.

Runs locally with TF-IDF + agglomerative clustering, so it needs no API key.
Issues are only grouped with others in the same game area and of the same kind.
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer

SEVERITY_WEIGHT = {"S1": 8, "S2": 4, "S3": 2, "S4": 1}
SEVERITY_ORDER = ["S1", "S2", "S3", "S4"]


def _doc(issue: dict) -> str:
    # The title carries the most signal, so it counts twice.
    return f"{issue['title']} {issue['title']} {issue.get('actual', '')}"


def cluster_issues(issues: list[dict], distance_threshold: float = 0.75) -> list[dict]:
    """Return clusters sorted by priority, highest first.

    distance_threshold is a cosine distance (0 = identical, 1 = unrelated).
    Lower values make tighter, smaller clusters.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for issue in issues:
        groups[(issue["kind"], issue["area"])].append(issue)

    clusters = []
    for (kind, area), members in groups.items():
        if len(members) == 1:
            labels = np.array([0])
            X = None
        else:
            vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            X = vec.fit_transform([_doc(m) for m in members]).toarray()
            # Rows with no known words would break cosine distance.
            zero = ~X.any(axis=1)
            X[zero, 0] = 1e-6
            labels = AgglomerativeClustering(
                n_clusters=None,
                metric="cosine",
                linkage="average",
                distance_threshold=distance_threshold,
            ).fit_predict(X)

        for label in sorted(set(labels)):
            idx = [i for i, l in enumerate(labels) if l == label]
            items = [members[i] for i in idx]
            clusters.append(_summarize(kind, area, items, X[idx] if X is not None else None))

    clusters.sort(key=lambda c: (-c["priority"], -c["count"]))
    for n, c in enumerate(clusters, 1):
        c["cluster_id"] = f"C{n:03d}"
        for item in c["issues"]:
            item["cluster_id"] = c["cluster_id"]
    return clusters


def _summarize(kind: str, area: str, items: list[dict], X) -> dict:
    # Representative title = the member closest to the cluster's centre.
    if X is not None and len(items) > 1:
        centre = X.mean(axis=0)
        norms = np.linalg.norm(X, axis=1) * (np.linalg.norm(centre) or 1)
        sims = (X @ centre) / np.where(norms == 0, 1, norms)
        rep = items[int(np.argmax(sims))]
    else:
        rep = items[0]

    sev_counts = Counter(i["severity"] for i in items)
    # Cluster severity = the most common one, ties broken toward the more severe.
    severity = max(SEVERITY_ORDER, key=lambda s: (sev_counts[s], -SEVERITY_ORDER.index(s)))
    reviews = {i["review_id"] for i in items}
    votes = sum(i.get("votes_up", 0) for i in {i["review_id"]: i for i in items}.values())
    priority = sum(SEVERITY_WEIGHT[i["severity"]] for i in items) + min(votes, 50) * 0.1

    steps = max((i["steps"] for i in items), key=len, default=[])
    return {
        "kind": kind,
        "area": area,
        "title": rep["title"],
        "severity": severity,
        "severity_counts": dict(sev_counts),
        "count": len(items),
        "reviews": len(reviews),
        "priority": round(priority, 1),
        "steps": steps,
        "expected": rep.get("expected", ""),
        "actual": rep.get("actual", ""),
        "evidence": [i["evidence"] for i in items if i.get("evidence")][:5],
        "issues": items,
    }
