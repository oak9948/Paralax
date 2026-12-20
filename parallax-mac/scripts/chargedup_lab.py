#!/usr/bin/env python
"""Try 2023 rules in seconds: no video, no models.

    .venv/bin/python scripts/chargedup_lab.py 2023cur [odd|even|dev|test|all]
    .venv/bin/python scripts/chargedup_lab.py 2023cur,2023gal --idea my_rule.py [--diff]

`scripts/chargedup.py score` keeps what it saw in data/obs/<event>/<match>.pkl;
The Blue Alliance's record is read from data/obs/<event>/tba.json (a list of
TBA match objects). Every saved match is concluded again with the rules as they
are now (pieces from the grid readings, if saved) and compared with the record,
one match in memory at a time.

Choose a rule on the odd quals and check it on the even ones (and on another event):
a change is kept when it helps there too. `dev` and `test` split by the file
data/obs/<event>/dev.txt (one match number a line) instead.

--idea FILE: a Python file whose apply() patches the modules in web/chargedup (for
example `nodes.MIN_FILLED_S = {...}`). Each part is shown as it is now and with the
idea; --diff lists the spots and docking calls it fixes and breaks.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from web.chargedup import field as F  # noqa: E402
from web.chargedup import match as M  # noqa: E402
from web.chargedup import nodes as N  # noqa: E402


def matches(event: str, part: str = "all") -> list:
    """[(path, official)] of the saved matches of ``part``: odd, even, dev, test or all."""
    d = REPO / "data" / "obs" / event
    tba = {m["key"]: m for m in json.loads((d / "tba.json").read_text())}
    dev = {f"{event}_qm{q.strip()}" for q in (d / "dev.txt").read_text().split()} if (d / "dev.txt").exists() else set()
    out = []
    for p in sorted(d.glob(f"{event}_*.pkl")):
        key, n = p.stem, int(p.stem.split("qm")[1]) if "_qm" in p.stem else 0
        keep = {"all": True, "odd": n % 2 == 1, "even": n % 2 == 0, "dev": key in dev, "test": key not in dev}[part]
        if key in tba and keep:
            out.append((p, tba[key]))
    return out


def load(event: str, part: str = "all") -> list:
    """[(obs, official)] of the saved matches in ``part`` (all in memory)."""
    out = []
    for p, off in matches(event, part):
        with open(p, "rb") as fh:
            out.append((pickle.load(fh), off))
    return out


def stream(event: str, part: str = "all"):
    """(obs, official), one match in memory at a time."""
    for p, off in matches(event, part):
        with open(p, "rb") as fh:
            yield pickle.load(fh), off


def conclude(obs: dict, official: dict) -> dict:
    """match.conclude() with the pieces worked out again from the grid readings
    (when they were saved), so a change to the fill rules counts too."""
    o = dict(obs)
    if o.get("traces"):
        o["fills"] = N.fills(o["traces"], o["clock"]["start"])
    return M.conclude(o, official=official)


def metrics(pairs, wrong: Optional[list] = None) -> dict:
    """Right / total for everything The Blue Alliance records. ``wrong``: a list to add
    (match, what) to for every disagreement."""
    t: Counter = Counter()
    for obs, off in pairs:
        r = conclude(obs, off)
        if wrong is not None:
            wrong += [(off["key"], json.dumps(w)) for w in r["official"]["node_wrong"] + r["official"]["dock_wrong"]]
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", nargs="?", default="2023cur", help="one or more, joined by commas")
    ap.add_argument("part", nargs="?", choices=("odd", "even", "dev", "test", "all"))
    ap.add_argument("--idea", type=Path)
    ap.add_argument("--diff", action="store_true")
    a = ap.parse_args(argv)
    events = a.events.split(",")
    parts = [a.part] if a.part else ["odd", "even"]
    runs = [(ev, part) for ev in events for part in (parts if ev == events[0] else ["all"])]
    now = {}
    for ev, part in runs:
        t0, wrong = time.time(), []
        now[ev, part] = (metrics(stream(ev, part), wrong), wrong)
        print(show(f"{ev[4:]} {part}", now[ev, part][0]), f" ({time.time() - t0:.1f} s)", flush=True)
    if not a.idea:
        return
    spec = importlib.util.spec_from_file_location("idea", a.idea)
    idea = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(idea)
    idea.apply()
    print(f"with {a.idea.name}:")
    for ev, part in runs:
        wrong = []
        m = metrics(stream(ev, part), wrong)
        base = now[ev, part][0]
        print(f"{ev[4:]:>3} {part:>4}: " + "  ".join(f"{k} {m[k][0] - base[k][0]:+d}" for k in m), flush=True)
        if a.diff:
            old, new = set(now[ev, part][1]), set(wrong)
            for key, w in sorted(old - new):
                print(f"   fixed  {key} {w}")
            for key, w in sorted(new - old):
                print(f"   broken {key} {w}")


if __name__ == "__main__":
    main()
