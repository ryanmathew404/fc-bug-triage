"""Tests use made-up example reviews and a fake LLM, so they need no network or API key."""
import json
import re
from pathlib import Path

import pytest

from triage import fetch as fetch_mod
from triage.cluster import cluster_issues
from triage.evaluate import evaluate, review_predictions
from triage.extract import _normalize_issue, extract_all
from triage.llm import LLM, _parse_json
from triage.report import slack_digest_text, write_dashboard

# Synthetic test fixtures written for these tests, not real player reviews.
REVIEWS = [
    {"id": "1", "text": "Game crashes every time I open the Ultimate Team store.", "votes_up": 4},
    {"id": "2", "text": "Crash when opening the store in Ultimate Team, unplayable.", "votes_up": 1},
    {"id": "3", "text": "The Ultimate Team store crashes the game to desktop.", "votes_up": 0},
    {"id": "4", "text": "Keep getting disconnected from Division Rivals matches.", "votes_up": 2},
    {"id": "5", "text": "Disconnected mid match in Rivals again, lost the win.", "votes_up": 0},
    {"id": "6", "text": "Packs are way too expensive.", "votes_up": 9},
    {"id": "7", "text": "Great game, love it.", "votes_up": 0},
]

RULES = [
    (r"store", dict(kind="bug", title="Game crashes when opening Ultimate Team store", area="Ultimate Team", severity="S1")),
    (r"disconnect", dict(kind="bug", title="Disconnected from Division Rivals matches", area="Online & Servers", severity="S2")),
    (r"expensive", dict(kind="design_complaint", title="Pack prices are too high", area="Monetization & Account", severity="S4")),
]


class FakeLLM(LLM):
    """Answers like a model would, using keyword rules."""

    def __init__(self):
        self.calls = 0

    def complete_json(self, system, user):
        self.calls += 1
        results = []
        for rid, text in re.findall(r'<review id="(\w+)"[^>]*>\n(.*?)\n</review>', user, re.S):
            issues = [
                {**issue, "steps": ["Open the game"], "actual": text[:60], "evidence": text[:40]}
                for pattern, issue in RULES
                if re.search(pattern, text, re.I)
            ]
            results.append({"id": rid, "issues": issues})
        return {"results": results}


def test_parse_json_handles_code_fences():
    assert _parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _parse_json('Sure! {"a": 2} hope that helps') == {"a": 2}


def test_normalize_fixes_bad_values():
    issue = _normalize_issue({"title": "X", "area": "Nonsense", "severity": "s2 major", "kind": "?", "steps": "one"})
    assert issue["area"] == "Other"
    assert issue["severity"] == "S2"
    assert issue["kind"] == "bug"
    assert issue["steps"] == ["one"]
    assert _normalize_issue({"title": "  "}) is None


def test_extract_uses_cache(tmp_path):
    llm = FakeLLM()
    cache = tmp_path / "cache.jsonl"
    issues = extract_all(llm, REVIEWS, cache, batch_size=3)
    assert len(issues) == 6  # review 7 has no issues
    first_calls = llm.calls
    again = extract_all(llm, REVIEWS, cache, batch_size=3)
    assert llm.calls == first_calls  # nothing re-sent
    assert len(again) == len(issues)


def test_clustering_groups_duplicates_and_ranks_blockers_first(tmp_path):
    issues = extract_all(FakeLLM(), REVIEWS, tmp_path / "c.jsonl")
    clusters = cluster_issues(issues)
    bugs = [c for c in clusters if c["kind"] == "bug"]
    assert len(bugs) == 2
    assert bugs[0]["area"] == "Ultimate Team" and bugs[0]["count"] == 3
    assert bugs[0]["severity"] == "S1"
    assert all("cluster_id" in i for i in issues)


def test_evaluate_scores_perfect_agreement(tmp_path):
    issues = extract_all(FakeLLM(), REVIEWS, tmp_path / "c.jsonl")
    cluster_issues(issues)
    labels = [
        {"id": "1", "has_bug": True, "area": "Ultimate Team", "severity": "S1", "group": "store-crash"},
        {"id": "2", "has_bug": True, "area": "Ultimate Team", "severity": "S1", "group": "store-crash"},
        {"id": "4", "has_bug": True, "area": "Online & Servers", "severity": "S2", "group": "rivals-dc"},
        {"id": "5", "has_bug": True, "area": "Online & Servers", "severity": "S2", "group": "rivals-dc"},
        {"id": "6", "has_bug": False},
        {"id": "7", "has_bug": False},
    ]
    m = evaluate(labels, review_predictions(REVIEWS, issues))
    assert m["bug_detection"]["accuracy"] == 1.0
    assert m["area_accuracy"] == 1.0
    assert m["severity_exact"] == 1.0
    assert m["duplicate_grouping"]["f1"] == 1.0


def test_evaluate_counts_mistakes(tmp_path):
    issues = extract_all(FakeLLM(), REVIEWS, tmp_path / "c.jsonl")
    cluster_issues(issues)
    labels = [
        {"id": "6", "has_bug": True, "area": "Monetization & Account", "severity": "S3", "group": "x"},  # missed
        {"id": "7", "has_bug": False},
        {"id": "1", "has_bug": True, "area": "Crashes & Performance", "severity": "S2", "group": "a"},  # wrong area
    ]
    m = evaluate(labels, review_predictions(REVIEWS, issues))
    assert m["bug_detection"]["fn"] == 1
    assert m["area_accuracy"] == 0.0
    assert m["severity_within_one"] == 1.0


def test_dashboard_and_digest(tmp_path):
    issues = extract_all(FakeLLM(), REVIEWS, tmp_path / "c.jsonl")
    clusters = cluster_issues(issues)
    out = tmp_path / "dash.html"
    write_dashboard(out, REVIEWS, clusters)
    page = out.read_text()
    assert "Game crashes when opening Ultimate Team store" in page
    assert "<script" not in page
    text = slack_digest_text(clusters, len(REVIEWS))
    assert text.splitlines()[1].startswith("• `S1`")


def test_dashboard_escapes_review_text(tmp_path):
    issues = [{"kind": "bug", "title": "<img src=x onerror=alert(1)>", "area": "Other", "severity": "S3",
               "steps": [], "expected": "", "actual": "", "evidence": "<b>hi</b>", "review_id": "1", "votes_up": 0}]
    out = tmp_path / "d.html"
    write_dashboard(out, REVIEWS, cluster_issues(issues))
    assert "<img src=x" not in out.read_text()


def test_fetch_follows_cursor_and_stops(monkeypatch):
    pages = [
        {"success": 1, "cursor": "B", "reviews": [{"recommendationid": "1", "review": "a"}, {"recommendationid": "2", "review": "b"}]},
        {"success": 1, "cursor": "C", "reviews": [{"recommendationid": "3", "review": "c"}]},
        {"success": 1, "cursor": "C", "reviews": []},
    ]

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    seen_cursors = []

    def fake_get(url, params, timeout):
        seen_cursors.append(params["cursor"])
        return Resp(pages[len(seen_cursors) - 1])

    monkeypatch.setattr(fetch_mod.requests, "get", fake_get)
    rows = fetch_mod.fetch_reviews(limit=10, sleep_s=0)
    assert [r["id"] for r in rows] == ["1", "2", "3"]
    assert seen_cursors == ["*", "B", "C"]
