"""Hooks for the app: 2023 events only."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

FILE = "chargedup.json"


def is_2023(event_key) -> bool:
    from web.field.season import season_for_event
    return bool(event_key) and season_for_event(event_key).year == 2023


SAM_BUDGET = 0.1                       # of the frames SAM 2 may follow, in every view


def set_config(config) -> None:
    """Turn off the checks that look for 2026 tags and would drop the corner views,
    and let SAM 2 follow robots in at most SAM_BUDGET of the frames (a job that
    set its own budget keeps it): on a Mac mini M4 that tracked 2023cur qm1 in
    327 s instead of 2006 and qm2 in 376 s instead of 748, with the same robot
    time covered (77-78%, 40%), 93-95% of the shared looks within 1 m, and the
    same scoring and balancing results; the detector-based tracks fill in."""
    for knob in ("corner_per_match_calib", "corner_drop_on_fail", "calib_auto_on_move"):
        setattr(config, knob, False)
    chosen = config.non_defaults() if hasattr(config, "non_defaults") else {}
    for knob in ("selective_sam_budget_frac", "selective_corner_budget_frac"):
        if hasattr(config, knob) and knob not in chosen:
            setattr(config, knob, SAM_BUDGET)


def corner_poses(event_key: str, video, views: dict, t0: float, t1: float) -> dict:
    """{camera: (calibration, grid tags used)} for the tracker. ``views``: {camera:
    (crop, calibration)}. A camera knocked during the match gets the pose it had
    longest; the scoring analysis follows every move itself."""
    from web.chargedup import calibrate
    out = {}
    for cam, (crop, cal) in views.items():
        if cal is None:
            continue
        try:
            seg = max(calibrate.follow(video, crop, cal, t0, t1), key=lambda s: s.t1 - s.t0)
        except Exception as e:
            print(f"[chargedup] {cam}: kept its stored calibration ({type(e).__name__}: {e})")
            continue
        print(f"[chargedup] {cam}: re-posed on {seg.tags} grid tags")
        out[cam] = (seg.cal, seg.tags)
    return out


def calibration_note(event_key: str) -> str:
    from web.chargedup import calibrate
    from web.field import store
    done = all(any((v.get("source") or {}).get("method") == "chargedup"
                   for v in store.load_versions(event_key, c)) for c in ("main", "corner_left", "corner_right"))
    if done:
        return "2023 calibration stored"
    if calibrate.event_file(event_key).is_file():
        return f"run scripts/chargedup.py calibrate {event_key} <match video>"
    return f"not set up yet: add {calibrate.event_file(event_key).name} (docs/CHARGED-UP-2023.md)"


def clock_samples(video, fps: float) -> list:
    """[(frame, seconds on the clock)] from the 2023 score box, the format of the
    app's own clock scan (which looks where the 2026 clock is)."""
    from web.chargedup import scorebox
    rows = scorebox.read_match(video)["readings"]
    return [(int(round(r.t * fps)), r.clock) for r in rows]


def roster(red, blue) -> dict:
    return {"red": [str(t) for t in red if t], "blue": [str(t) for t in blue if t]}


def prepare(match_key: str, video, red, blue, log=print) -> dict:
    """Everything that only needs the video: run before the replay is saved so
    its robots can take the names the corner views read."""
    from web.chargedup import match
    return match.observe(match_key, video, roster(red, blue), log=log)


def finish(obs: dict, frames: list, fps: float, out_dir, official: Optional[dict] = None) -> dict:
    """Score the match with the tracker's final frames and write chargedup.json."""
    from web.chargedup import match
    res = match.conclude(obs, match.tracker_rows({"frames": frames}, fps), official)
    save(res, Path(out_dir) / FILE)
    return res


def save(res: dict, path) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res, indent=1, default=float))
    os.replace(tmp, path)


def load(replay_dir) -> Optional[dict]:
    p = Path(replay_dir) / FILE
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except (OSError, ValueError):
        return None
