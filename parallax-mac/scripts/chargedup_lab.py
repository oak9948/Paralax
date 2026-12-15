#!/usr/bin/env python
"""Try 2023 rules in seconds: no video, no models.

    .venv/bin/python scripts/chargedup_lab.py 2023cur [dev|test|all]

`scripts/chargedup.py score` keeps what it saw in data/obs/<event>/<match>.pkl;
The Blue Alliance's record is read from data/obs/<event>/tba.json (a list of
TBA match objects). Every saved match is concluded again with the rules as they
are now (pieces from the grid readings, if saved) and compared with the record.

Matches are split once: `dev` (the ones to look at while changing a rule; the
file data/obs/<event>/dev.txt, one match number a line) and `test` (all the
others: check a change there only after it is decided). A change is kept when it
helps on test too.
"""
from __future__ import annotations

import copy
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from web.chargedup import field as F  # noqa: E402
from web.chargedup import match as M  # noqa: E402
from web.chargedup import nodes as N  # noqa: E402


def load(event: str, part: str = "all") -> list:
    """[(obs, official)] of the saved matches in ``part``."""
    d = REPO / "data" / "obs" / event
    tba = {m["key"]: m for m in json.loads((d / "tba.json").read_text())}
    dev = {f"{event}_qm{q.strip()}" for q in (d / "dev.txt").read_text().split()} if (d / "dev.txt").exists() else set()
    out = []
    for p in sorted(d.glob(f"{event}_*.pkl")):
        key = p.stem
        if key not in tba or (part == "dev" and key not in dev) or (part == "test" and key in dev):
            continue
        with open(p, "rb") as fh:
            out.append((pickle.load(fh), tba[key]))
    return out


def conclude(obs: dict, official: dict) -> dict:
    """match.conclude() with the pieces worked out again from the grid readings
    (when they were saved), so a change to the fill rules counts too."""
    o = dict(obs)
    if o.get("traces"):
        o["fills"] = N.fills(o["traces"], o["clock"]["start"])
    return M.conclude(o, official=official)


def metrics(pairs: list) -> dict:
    """Right / total for everything The Blue Alliance records."""
    t: Counter = Counter()
    for obs, off in pairs:
        r = conclude(obs, off)
        o, sb = r["official"], off["score_breakdown"]
        t["grid"] += o["node_right"]; t["grid_n"] += o["node_total"]
        floor = [w for w in o["node_wrong"] if w[1] == "low"]
        t["floor"] += 2 * F.COLUMNS - len(floor); t["floor_n"] += 2 * F.COLUMNS
        t["dock"] += o["dock_right"]; t["dock_n"] += o["dock_total"]
        t["level"] += o["level_right"]; t["level_n"] += o["level_total"]
        for al in ("red", "blue"):
            for i, team in enumerate(r["roster"][al], 1):     # "left" said, and right
                if r["left_community"].get(team):
                    t["mobility"] += sb[al].get(f"mobilityRobot{i}") == "Yes"
                    t["mobility_n"] += 1
            got, want = o["alliances"][al]["links"]
            t["links"] += got == want; t["links_n"] += 1
    return {k: (t[k], t[k + "_n"]) for k in ("grid", "floor", "dock", "level", "mobility", "links")}


def show(name: str, m: dict) -> str:
    return f"{name:>6}: " + "  ".join(f"{k} {a}/{n} {100 * a / max(1, n):.1f}%" for k, (a, n) in m.items())


def main(argv=None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    event = argv[0] if argv else "2023cur"
    parts = [argv[1]] if len(argv) > 1 else ["dev", "test"]
    for part in parts:
        t0 = time.time()
        pairs = load(event, part)
        print(show(part, metrics(pairs)), f" ({len(pairs)} matches, {time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
