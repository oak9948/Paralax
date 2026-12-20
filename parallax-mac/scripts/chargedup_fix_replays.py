#!/usr/bin/env python
"""Tracked 2023 replays made while the main camera's calibration did not fit: their
robots' positions worked out again.

    .venv/bin/python scripts/chargedup_fix_replays.py 2023cur [--dry-run]

Somebody re-aims the main camera now and then (calibrate.main_aim). A replay tracked with
the event's calibration after such a move has every robot off by up to half a metre. The
tracker places a robot where its contact point in the main picture meets the carpet, so
each position goes back to that pixel with the calibration the replay used and onto the
carpet again with the one that fits the match. Every "field_pos" in meta.json changes;
the file as it was is kept as meta.json.before_reaim. Then run
`scripts/chargedup.py reconclude <event>` so the results use the new positions."""
from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from web.chargedup import calibrate as C  # noqa: E402
from web.field import store  # noqa: E402
from web.field.match_order import select_epoch  # noqa: E402


def moved_px(a, b, size) -> float:
    """How far apart two calibrations put the field in the picture, pixels."""
    pts = np.array([(x, y, 0.0) for x in np.linspace(1, 15.5, 8) for y in np.linspace(0.5, 7.5, 5)])
    ua, oka = a.project_checked(pts, margin_px=None)
    ub, okb = b.project_checked(pts, margin_px=None)
    ok = oka & okb
    return float(np.median(np.linalg.norm(ua[ok] - ub[ok], axis=1))) if ok.any() else 0.0


def fix(node, old, new) -> int:
    """Every "field_pos" under ``node`` moved from ``old``'s carpet to ``new``'s, in place."""
    n = 0
    if isinstance(node, dict):
        p = node.get("field_pos")
        if isinstance(p, list) and len(p) == 2 and p[0] is not None and p[1] is not None:
            uv, ok = old.project_checked(np.array([[float(p[0]), float(p[1]), 0.0]]), margin_px=None)
            q = new.image_to_field(tuple(uv[0])) if ok[0] else None
            if q is not None:
                node["field_pos"] = [round(float(q[0]), 4), round(float(q[1]), 4)]
                n += 1
        for v in node.values():
            n += fix(v, old, new)
    elif isinstance(node, list):
        for v in node:
            n += fix(v, old, new)
    return n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    versions = [v for v in store.load_versions(a.event, "main") if (v.get("source") or {}).get("method", "").startswith("chargedup")]
    base = [v for v in versions if v["start_match"] is None][-1]["calibration"]
    db = sqlite3.connect(f"file:{REPO / 'frc_scorer.db'}?mode=ro", uri=True)
    rows = db.execute("select match_key, meta_path, created_at, source_video_path from replays "
                      "where status='complete' and event_key=? order by created_at", (a.event,)).fetchall()
    for key, meta_path, created, video in rows:
        meta = Path(meta_path)
        if not meta.is_file() or meta.with_name("meta.json.before_reaim").exists():
            continue
        then = [v for v in versions if (v.get("created_at") or "") <= created] or versions
        used = select_epoch(then, key)["calibration"]
        obs = REPO / "data" / "obs" / a.event / f"{key}.pkl"
        if not obs.is_file():
            continue
        with open(obs, "rb") as fh:
            clock = pickle.load(fh)["clock"]
        fits, moved = C.main_aim(a.event, video, base, clock["start"] + 5, clock["end"] - 5)
        off = moved_px(used, fits, used.image_size)
        if moved is None or off < C.REAIM_PX:
            continue
        data = json.loads(meta.read_text())
        n = fix(data, used, fits)
        print(f"{key}: the calibration it used was {off:.0f} px off; {n} positions moved", flush=True)
        if not a.dry_run:
            meta.with_name("meta.json.before_reaim").write_text(meta.read_text())
            meta.write_text(json.dumps(data))


if __name__ == "__main__":
    main()
