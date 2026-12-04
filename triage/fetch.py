"""Download public Steam reviews for a game through Steam's review API.

Docs: https://partner.steamgames.com/doc/store/getreviews
No API key is needed. Each review is saved as one JSON object per line.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

FC26_APP_ID = 3405690  # EA SPORTS FC 26 on Steam
API = "https://store.steampowered.com/appreviews/{app_id}"


def fetch_reviews(
    app_id: int = FC26_APP_ID,
    limit: int = 500,
    review_type: str = "negative",
    language: str = "english",
    sleep_s: float = 1.0,
) -> list[dict]:
    """Return up to `limit` reviews, newest first.

    review_type: "all", "positive" or "negative". Bug reports are mostly in
    negative reviews, so that is the default.
    """
    reviews: list[dict] = []
    seen: set[str] = set()
    cursor = "*"
    while len(reviews) < limit:
        params = {
            "json": 1,
            "filter": "recent",
            "language": language,
            "review_type": review_type,
            "purchase_type": "all",
            "num_per_page": min(100, limit - len(reviews)),
            "cursor": cursor,
        }
        resp = requests.get(API.format(app_id=app_id), params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if data.get("success") != 1:
            raise RuntimeError(f"Steam API returned success={data.get('success')}")
        batch = data.get("reviews", [])
        new = [r for r in batch if r["recommendationid"] not in seen]
        if not new:
            break
        for r in new:
            seen.add(r["recommendationid"])
            reviews.append(
                {
                    "id": r["recommendationid"],
                    "text": r.get("review", "").strip(),
                    "voted_up": r.get("voted_up", False),
                    "votes_up": r.get("votes_up", 0),
                    "playtime_hours": round(
                        r.get("author", {}).get("playtime_at_review", 0) / 60, 1
                    ),
                    "created": r.get("timestamp_created"),
                }
            )
        cursor = data.get("cursor") or ""
        if not cursor:
            break
        time.sleep(sleep_s)
    return reviews[:limit]


def save_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
