"""Interactive hand-labelling in the terminal. Progress is saved after every review."""
from __future__ import annotations

import json
import random
import textwrap
from pathlib import Path

from .extract import AREAS, SEVERITIES


def _ask(prompt: str, valid=None, default=None) -> str:
    while True:
        ans = input(prompt).strip()
        if not ans and default is not None:
            return default
        if valid is None or ans in valid:
            return ans
        print(f"  Please enter one of: {', '.join(valid)}")


def label_reviews(reviews: list[dict], labels_path: Path, n: int = 50, seed: int = 7) -> None:
    done = {}
    if labels_path.exists():
        for line in labels_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    groups = sorted({l["group"] for l in done.values() if l.get("group")})

    pool = [r for r in reviews if r["id"] not in done and r["text"].strip()]
    random.Random(seed).shuffle(pool)
    target = max(0, n - len(done))
    print(f"{len(done)} labelled so far; labelling {min(target, len(pool))} more. Ctrl+C to stop any time.\n")

    area_menu = "\n".join(f"  {i + 1:>2}. {a}" for i, a in enumerate(AREAS))
    sev_menu = "\n".join(f"  {k}: {v}" for k, v in SEVERITIES.items())

    with labels_path.open("a", encoding="utf-8") as f:
        for k, r in enumerate(pool[:target], 1):
            print("=" * 78)
            print(f"[{k}/{target}] review {r['id']}  ({r.get('playtime_hours', '?')} h played)\n")
            print(textwrap.fill(r["text"][:2500], 78))
            print()
            has_bug = _ask("Does it report a real bug (not just an opinion)? [y/n] ", {"y", "n"}) == "y"
            row = {"id": r["id"], "has_bug": has_bug}
            if has_bug:
                print("If it reports several bugs, label the most severe one.")
                print(area_menu)
                a = _ask("Area number: ", {str(i + 1) for i in range(len(AREAS))})
                row["area"] = AREAS[int(a) - 1]
                print(sev_menu)
                row["severity"] = _ask("Severity [S1-S4]: ", set(SEVERITIES)).upper()
                if groups:
                    print("Existing bug tags: " + ", ".join(groups))
                g = _ask("Short tag for this bug (reuse a tag for the same bug): ")
                row["group"] = g.strip().lower().replace(" ", "-")
                if row["group"] and row["group"] not in groups:
                    groups.append(row["group"])
                    groups.sort()
            f.write(json.dumps(row) + "\n")
            f.flush()
            print()
    print(f"Saved to {labels_path}")
