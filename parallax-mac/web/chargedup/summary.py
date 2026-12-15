"""Put a 2023 event's analysed matches together, per team."""
from __future__ import annotations

import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Optional

from web.chargedup.job import load
from web.field.match_order import match_sort_key

SUMS = ("pieces", "auto", "teleop", "cones", "cubes", "high", "mid", "low", "points")


def results(event_key: str, replays_dir, db_path: Optional[str] = None) -> list:
    """The newest chargedup.json of every match of ``event_key``, in match order."""
    root = Path(replays_dir)
    db = Path(db_path) if db_path else Path(__file__).resolve().parents[2] / "frc_scorer.db"
    newest: dict = {}
    if db.is_file():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            ids = con.execute("SELECT id, match_key FROM replays WHERE event_key = ? "
                              "ORDER BY created_at", (event_key,)).fetchall()
        finally:
            con.close()
        for i, key in ids:
            res = load(root / str(i))
            if res:
                newest[key] = {**res, "replay_id": i}
    folder = root / "chargedup" / event_key          # matches analysed without the tracker
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else ():
        import json
        res = json.loads(p.read_text())
        newest.setdefault(res["match_key"], res)
    return [newest[k] for k in sorted(newest, key=match_sort_key)]


def teams(matches: list) -> list:
    """One row per team over ``matches``, most scored points per match first."""
    rows = defaultdict(list)
    for m in matches:
        for t, v in m["teams"].items():
            rows[t].append((m, v))
    out = []
    for t, got in rows.items():
        n = len(got)
        tot = {k: sum(v[k] for _m, v in got) for k in SUMS}
        cycles = [v["cycle_s"] for _m, v in got if v["cycle_s"]]
        spots = [[0] * 9 for _ in range(3)]
        for m, _v in got:
            for p in m["pieces"]:
                if p["team"] == t:
                    spots[("high", "mid", "low").index(p["row"])][p["column"] - 1] += 1
        out.append({"team": t, "matches": n, **{f"{k}_per_match": round(tot[k] / n, 2) for k in SUMS},
                    "cycle_s": round(median(cycles), 1) if cycles else None,
                    "auto_balance": {k: sum(v["auto_balance"] == k for _m, v in got) for k in ("engaged", "docked")},
                    "endgame_balance": {k: sum(v["endgame_balance"] == k for _m, v in got)
                                        for k in ("engaged", "docked")},
                    "left_community": sum(bool(v["left_community"]) for _m, v in got), "spots": spots})
    return sorted(out, key=lambda r: -r["points_per_match"])


def event(event_key: str, replays_dir, db_path: Optional[str] = None) -> dict:
    m = results(event_key, replays_dir, db_path)
    off = [x["official"] for x in m if x.get("official")]
    add = lambda k: sum(o[k] for o in off)
    return {"event_key": event_key, "matches": m, "teams": teams(m),
            "accuracy": {k: [add(f"{k}_right"), add(f"{k}_total")] for k in ("node", "dock", "level")} if off else None}
