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
