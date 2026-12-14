"""Process of elimination: an alliance has three robots, so when two of them are
clearly somewhere else the third is the one without a readable number.

Checked on robots whose number was readable (2023cur qm4, 20, 33, 123): right 75
of 79 times with these settings. Waiting for AWAY_M and MIN_LOOKS is what makes
it work; from any single glimpse it is right 86 % of the time."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

AWAY_M = 2.5                          # a teammate this far off is not this robot
NEAR_S = 0.5                          # ... seen within this long of the look
MIN_LOOKS, MIN_SHARE = 5, 0.8
SURE = 0.9                            # never as good as reading the number
READ = 0.9                            # a number read this well needs no deducing


class Sightings:
    """Where each named robot was: add((t, team, xy)), then ask who is away."""

    def __init__(self, rows=()):
        self.by: dict = defaultdict(list)
        for t, team, xy in rows:
            self.by[team].append((t, xy[0], xy[1]))
        self.by = {k: np.array(sorted(v)) for k, v in self.by.items()}

    def away(self, team: str, t: float, xy) -> bool:
        a = self.by.get(team)
        if a is None:
            return False
        i, j = np.searchsorted(a[:, 0], (t - NEAR_S, t + NEAR_S))
        return bool(j > i and np.hypot(a[i:j, 1] - xy[0], a[i:j, 2] - xy[1]).min() > AWAY_M)


def only_one_left(looks: list, teams: list, seen: Sightings):
    """The team of a robot looked at ``looks`` [(t, xy)], or None."""
    votes: Counter = Counter()
    for t, xy in looks:
        left = [x for x in teams if not seen.away(x, t, xy)]
        if len(left) == 1:
            votes[left[0]] += 1
    if len(teams) != 3 or not votes:
        return None
    team, n = votes.most_common(1)[0]
    return team if n >= MIN_LOOKS and n >= MIN_SHARE * sum(votes.values()) else None


def name_tracks(tracks: list, tracker_rows: list, roster: dict) -> int:
    """Give scoring.Track objects nobody could read their team, in place."""
    def read(tr):
        p = tr.probs
        return max(p, key=p.get) if p and max(p.values()) >= READ else None

    rows = [r for r in tracker_rows if not r[1].startswith("?")]
    rows += [(s.t, read(tr), s.xy) for tr in tracks if read(tr) for s in tr.rows]
    seen, n = Sightings(rows), 0
    for tr in tracks:
        if not tr.rows or read(tr):
            continue
        teams = roster.get(tr.rows[0].alliance) or []
        team = only_one_left([(s.t, s.xy) for s in tr.rows], teams, seen)
        p = tr.probs
        if team and (not p or p.get(team, 0.0) >= 0.05):      # what was read does not rule it out
            tr.logp = {x: float(np.log(SURE if x == team else (1 - SURE) / 2)) for x in teams}
            n += 1
    return n


def name_frames(frames: list, fps: float, roster: dict, window_s: float = 3.0) -> int:
    """The same for the main tracker's robots, per slot and window, in place.
    Returns the number of robot-frames named."""
    rows, groups = [], defaultdict(list)
    for f in frames:
        if f.get("frame_num") is None:
            continue
        t = f["frame_num"] / fps
        for r in f.get("robots") or []:
            p = r.get("field_pos")
            if not p or p[0] is None:
                continue
            if r.get("team_number"):
                rows.append((t, str(r["team_number"]), p))
            else:
                groups[r.get("slot"), int(t / window_s)].append((t, p, r, f))
    seen, n = Sightings(rows), 0
    for (slot, _w), got in groups.items():
        al = {"R": "red", "B": "blue"}.get(str(slot or "")[:1])
        team = only_one_left([(t, p) for t, p, _r, _f in got], (roster or {}).get(al) or [], seen)
        for _t, _p, r, f in got if team else ():
            if not any(str(x.get("team_number")) == team for x in f["robots"]):
                r["team_number"], r["confirmed"], r["deduced"] = team, False, True
                n += 1
    return n
