"""Give the tracker's unnamed robots the team the corner views read.

The main view is too far from the grids for 2023 bumper numbers, the corner
views are right in front of them. Where a tracked robot and a corner-view robot
of the same alliance stand at the same spot, for long enough, the team carries
over. Only robots without a name get one."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

SPOT_M = 1.0                          # same robot: centres at most this far apart
CLEAR_M = 0.8                         # ... and the next corner robot at least this much further
WINDOW_S = 3.0
MIN_LOOKS, MIN_SHARE = 2, 0.8
TEAM_P = 0.9


def corner_rows(tracks: list) -> dict:
    """{time rounded to 0.2 s: [(alliance, team, xy)]}."""
    out = defaultdict(list)
    for tr in tracks:
        p = tr.probs
        if p and max(p.values()) >= TEAM_P:
            team = max(p, key=p.get)
            for s in tr.rows:
                out[round(s.t * 5)].append((s.alliance, team, s.xy))
    return out


def matches(frames: list, fps: float, tracks: list) -> dict:
    """{(frame index, robot index): team} where the two agree on the spot."""
    rows, out = corner_rows(tracks), {}
    for fi, f in enumerate(frames):
        if f.get("frame_num") is None:
            continue
        k = round(f["frame_num"] / fps * 5)
        here = rows.get(k) or rows.get(k - 1) or rows.get(k + 1) or []
        for ri, r in enumerate(f.get("robots") or []):
            p = r.get("field_pos")
            if not p or p[0] is None:
                continue
            al = r.get("alliance") or {"R": "red", "B": "blue"}.get(str(r.get("slot") or "")[:1])
            d = sorted((float(np.hypot(p[0] - xy[0], p[1] - xy[1])), team)
                       for a, team, xy in here if a == al)
            others = [x for x in d if x[1] != d[0][1]] if d else []
            if d and d[0][0] <= SPOT_M and (not others or others[0][0] >= d[0][0] + CLEAR_M):
                out[(fi, ri)] = d[0][1]
    return out


def fill(frames: list, fps: float, tracks: list) -> dict:
    """Name unnamed robot rows in place. Returns counts, with how often the
    corner name agrees on robots the tracker had already named."""
    got = matches(frames, fps, tracks)
    both = [(str(frames[fi]["robots"][ri]["team_number"]), t) for (fi, ri), t in got.items()
            if frames[fi]["robots"][ri].get("team_number")]
    votes, members = defaultdict(Counter), defaultdict(list)
    for fi, f in enumerate(frames):
        if f.get("frame_num") is None:
            continue
        w = int(f["frame_num"] / fps / WINDOW_S)
        for ri, r in enumerate(f.get("robots") or []):
            key = (r.get("slot"), w)
            members[key].append((fi, ri))
            if (fi, ri) in got:
                votes[key][got[(fi, ri)]] += 1
    n = 0
    for key, v in votes.items():
        team, k = v.most_common(1)[0]
        if k < MIN_LOOKS or k < MIN_SHARE * sum(v.values()):
            continue
        for fi, ri in members[key]:
            rows = frames[fi]["robots"]
            if rows[ri].get("team_number") or any(str(r.get("team_number")) == team for r in rows):
                continue
            rows[ri]["team_number"], rows[ri]["confirmed"] = team, False
            n += 1
    return {"named_frames": n, "agree": sum(a == b for a, b in both), "compared": len(both)}
