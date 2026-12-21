"""Charge stations: level or tilted, and which robots are on them.

With nothing on it a charge station sits level, so its empty look in a corner
view is the level look. When it tips, every edge away from the pivot moves in
the picture (3 degrees is about 5 pixels) and its light strip goes out. Small
patches along the platform's near edge and ramp crests are compared with the
level look: enough of them in place means level, whatever robots cover the
rest."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import cv2
import numpy as np

from web.chargedup import calibrate, scoring
from web.chargedup import field as F
from web.chargedup.nodes import VIEW
from web.chargedup.robots import BUMPER_Z, over_platform, robot_centre

HZ = 5.0
PATCH = (13, 9)                       # half size, pixels
MATCH_NCC = 0.80
SEARCH_PX = 1                         # the cameras sway by about a pixel
MIN_TEXTURE = 6.0                     # grey standard deviation a patch needs
# Of the patches in place. A tilted platform leaves none (0.05 at most on four
# stations), a level one at least 0.14 even behind three robots.
LEVEL_SHARE, TILT_SHARE = 0.12, 0.06
AUTO_LOOK_S = (0.3, 2.8)              # after the end of auto: robots stand still until teleop
END_LOOK_S = (0.5, 4.0)               # after the final buzzer: at rest
# Distance from the alliance wall that means "on the platform" in the main view.
# Of 53 clearly numbered robots in 10 matches, those on it were at 3.3-4.1 m (but
# one), those beside it under 2.3 or over 4.9 m (but one, half off a tilted one).
ON_WALL_M = (2.75, 4.55)
# How far a robot's centre may be past the platform's open long edge (y) and still be on
# it. 0.6 m let robots parked just beside the station count as docked (2023cur, all 130
# quals: 0.2 m, chosen on the odd quals, docking calls +9 there and +2 on the even ones).
ON_EDGE_M = 0.2
# In auto the score box shows docking (8, or 12 when level) as one jump around the end of
# auto; 9 is a high piece and a robot leaving. Endgame points are never shown.
AUTO_JUMP_S = (-5.0, 12.0)
LAST_OFF_S = 5.0                      # a robot clearly seen off the station this late did not get on it
# A robot nobody sees after the buzzer, last seen by the corner camera in the match's last
# LAST_SEEN_S more than half a robot outside its community, is not hidden on the station:
# that camera cannot see the far field, so "seen nowhere" does not put it there. Chosen on the
# 2023cur odd quals (+2), checked on the even ones (+1) and on 2023gal (0). The other half,
# "last seen on the platform, so hidden there", gained on 2023cur (+4, +4) but lost 2 of 2 on
# 2023gal, so it is left out.
LAST_SEEN_S = 15.0
CLEAR_READ = 0.70                     # mean reader probability over a place's looks
CLOSE_UP_S = {"auto": (0.6, 1.1, 1.6, 2.1, 2.6), "endgame": (1.0, 1.7, 2.4, 3.1, 3.8)}


@dataclass
class Station:
    alliance: str
    t: np.ndarray
    share: np.ndarray                    # of the patches that look level

    def state(self, t0: float, t1: float) -> tuple:
        """("level" | "tilted" | "unclear", share of the looks that agree)."""
        k = (self.t >= t0) & (self.t <= t1)
        if not k.any():
            return "unclear", 0.0
        level = float((self.share[k] >= LEVEL_SHARE).mean())
        tilt = float((self.share[k] <= TILT_SHARE).mean())
        if level >= 0.6:
            return "level", level
        if tilt >= 0.6:
            return "tilted", tilt
        return "unclear", max(level, tilt)


def patch_points(alliance: str) -> np.ndarray:
    """(N, 3) points on the level platform's near edge and on its two ramp
    crests, away from the pivot line in the middle."""
    a, b = F.CS_PLATFORM_X
    mid, y1, y0, z = (a + b) / 2, F.CS_Y[1], F.CS_Y[0], F.CS_TOP_Z
    half = (b - a) / 2
    pts = [(mid + s * half * k, y1, z - dz) for s in (-1, 1) for k in (0.55, 0.8, 1.0) for dz in (0.0, 0.05)]
    pts += [(x, y1 - d, z) for x in (a, b) for d in (0.35, 0.7, 1.05, 1.4, 1.75, 2.1) if y1 - d > y0]
    return np.array([(F.to_field(alliance, x), y, zz) for x, y, zz in pts])


def _place(cal, alliance: str, size: tuple, masks) -> list:
    uv, ok = cal.project_checked(patch_points(alliance), margin_px=-(PATCH[0] + 3))
    out = []
    for (u, v), k in zip(uv, ok):
        if k and not any(x - PATCH[0] <= u <= x + w + PATCH[0] and y - PATCH[1] <= v <= y + h + PATCH[1]
                         for x, y, w, h in masks or ()):
            p = (int(round(u)), int(round(v)))
            if all(abs(p[0] - q[0]) > 8 or abs(p[1] - q[1]) > 5 for q in out):
                out.append(p)
    return out


def _cut(g, p, m: int = 0):
    (u, v), (a, b) = p, PATCH
    return g[v - b - m:v + b + m + 1, u - a - m:u + a + m + 1]


def watch(video, cals: dict, crops: dict, masks: dict, level_look: dict, t0: float, t1: float,
          hz: float = HZ) -> dict:
    """{alliance: Station}. ``level_look``: {camera: median picture of the view}."""
    use = {}
    for al, cam in VIEW.items():
        if cam not in cals:
            continue
        _x, _y, w, h = crops[cam]
        ref = cv2.cvtColor(level_look[cam], cv2.COLOR_BGR2GRAY)
        pts = [p for p in _place(cals[cam], al, (w, h), masks.get(cam)) if _cut(ref, p).std() >= MIN_TEXTURE]
        use[al] = (cam, ref, pts, [])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    every, i, ts = max(1, int(round(fps / hz))), int(t0 * fps), []
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    while i <= t1 * fps and cap.grab():
        if i % every == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            ts.append(i / fps)
            for cam, ref, pts, share in use.values():
                x, y, w, h = crops[cam]
                g = cv2.cvtColor(f[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                hit = [float(cv2.matchTemplate(_cut(g, p, SEARCH_PX), _cut(ref, p),
                                               cv2.TM_CCOEFF_NORMED).max()) >= MATCH_NCC for p in pts]
                share.append(float(np.mean(hit)) if hit else 0.0)
        i += 1
    cap.release()
    return {al: Station(al, np.array(ts), np.array(s)) for al, (_c, _r, _p, s) in use.items()}


@dataclass
class Balance:
    """One alliance's charge station at the end of auto or of the match."""
    alliance: str
    period: str                          # "auto" | "endgame"
    state: str                           # "level" | "tilted" | "unclear"
    sure: float
    robots: dict = field(default_factory=dict)   # team -> share of the looks it was on
    hidden: list = field(default_factory=list)   # not seen, but nowhere else on the field either
    level_assumed: bool = False                    # the patches could not tell; robots were docked

    @property
    def docked(self) -> list:
        return [t for t, s in self.robots.items() if s >= 0.5 and t not in self.hidden] + self.hidden

    def public(self) -> dict:
        eng = self.state == "level"
        pts = F.DOCK_POINTS[self.period][1 if eng else 0]
        n = min(1, len(self.docked)) if self.period == "auto" else len(self.docked)
        return {"alliance": self.alliance, "period": self.period, "state": self.state,
                "sure": round(self.sure, 2), "docked": self.docked, "engaged": eng and bool(self.docked),
                "points": pts * n, "hidden": self.hidden, "level_assumed": self.level_assumed,
                "looks": {t: round(s, 2) for t, s in self.robots.items()}}


def watch_segments(video, segments: dict, crops: dict, masks: dict, level_looks: dict,
                   t0: float, t1: float, hz: float = HZ) -> dict:
    """watch() with {camera: [calibrate.Segment]}; ``level_looks``: {camera: one
    picture per segment}."""
    out = {}
    for al, cam in VIEW.items():
        parts = []
        for seg, look in zip(segments[cam], level_looks[cam]):
            a, b = max(t0, seg.t0), min(t1, seg.t1)
            if b - a >= 1.0:
                parts.append(watch(video, {cam: seg.cal}, crops, masks, {cam: look}, a, b - 1e-3, hz)[al])
        out[al] = Station(al, np.concatenate([p.t for p in parts]), np.concatenate([p.share for p in parts]))
    return out


def _standing(rows: list) -> list:
    """Main-camera close-up rows -> [{"on", "logp", "looks"}], one per place in the
    picture: the robots stand still, so the same box comes back."""
    places: list = []
    for s in sorted(rows, key=lambda s: s.t):
        cx, cy = (s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2
        w, h = s.box[2] - s.box[0], s.box[3] - s.box[1]
        for p in places:
            if abs(p["cx"] - cx) < 0.30 * w and abs(p["cy"] - cy) < 0.6 * h and 0.6 < w / p["w"] < 1.6:
                p["rows"].append(s)
                break
        else:
            places.append({"cx": cx, "cy": cy, "w": w, "h": h, "rows": [s]})
    out = []
    for p in places:
        if len({s.t for s in p["rows"]}) < 2:
            continue
        logp: dict = {}
        for s in p["rows"]:
            for t, q in s.probs.items():
                logp[t] = logp.get(t, 0.0) + float(np.log(max(q, 0.05)))
        wall = float(np.median([F.from_wall(s.alliance, s.xy[0]) for s in p["rows"]]))
        y = float(np.median([s.xy[1] for s in p["rows"]]))
        on = ON_WALL_M[0] <= wall <= ON_WALL_M[1] and y <= F.CS_Y[1] + ON_EDGE_M
        read = {t: float(np.mean([s.probs.get(t, 0.0) for s in p["rows"]])) for t in logp}
        out.append({**p, "on": on, "logp": logp, "read": read, "looks": len(p["rows"])})
    return out


def _beside(a: dict, b: dict) -> bool:
    """Two places whose boxes touch or overlap."""
    return abs(a["cx"] - b["cx"]) < 0.6 * (a["w"] + b["w"]) and abs(a["cy"] - b["cy"]) < 0.5 * max(a["h"], b["h"])


def _share(logp: dict, teams) -> tuple:
    got = {t: logp[t] for t in teams if t in logp}
    if not got:
        return None, 0.0
    v = np.array(list(got.values()))
    p = np.exp(v - v.max())
    k = int(p.argmax())
    return list(got)[k], float(p[k] / p.sum())


def from_close_ups(rows: list, alliance: str, teams: list, t0: float, t1: float) -> dict:
    """{team: True on the platform / False beside it} from the main camera's
    close-ups, for the teams it places. A place on the platform whose number is
    unclear goes to a team seen nowhere else, when it fits one clearly better
    than the rest."""
    places = _standing([s for s in rows if s.cam == "main" and s.alliance == alliance
                        and t0 <= s.t <= t1 and s.probs])
    out: dict = {}
    free = list(range(len(places)))
    while free:                          # the surest reading first; a team is in one place
        left = [t for t in teams if t not in out]
        best = max(((*_share(places[i]["logp"], left)[::-1], places[i]["looks"], i) for i in free),
                   key=lambda b: (b[0] * min(1.0, b[2] / 3), b[2]))
        q, team, _n, i = best
        if team is None or q < (0.7 if places[i]["on"] else 0.9):
            break
        free.remove(i)
        if places[i]["read"].get(team, 0.0) < CLEAR_READ:
            continue                     # several weak looks do not make a clear one
        out[team] = places[i]["on"]
        # next to it: the other face of the same robot, unless it clearly reads
        # another number
        free = [j for j in free if not _beside(places[j], places[i])
                or max((q for t, q in places[j]["read"].items() if t != team), default=0.0) >= CLEAR_READ]
    return out


def glimpses(rows: list, alliance: str, teams: list, t0: float, t1: float) -> dict:
    """Pooled log score per team from every partly visible number on the platform,
    in both cameras' close-ups."""
    out: dict = {}
    for s in rows:
        if s.alliance == alliance and s.cam != "wide" and t0 <= s.t <= t1 and s.on_platform:
            for t in teams:
                if t in s.probs:
                    out[t] = out.get(t, 0.0) + float(np.log(max(s.probs[t], 0.05)))
    return out


def elsewhere(rows: list, alliance: str, t0: float, t1: float) -> int:
    """How many of the alliance's robots the whole main view shows off its charge
    station (numbers not needed)."""
    places = _standing([s for s in rows if s.cam == "wide" and s.alliance == alliance and t0 <= s.t <= t1
                        and s.box[2] - s.box[0] >= s.box[3] - s.box[1]])      # taller than wide: no bumper
    kept: list = []
    for p in sorted(places, key=lambda p: -p["looks"]):
        if p["looks"] >= 3 and not p["on"] and not any(_beside(p, q) for q in kept):
            kept.append(p)
    return len(kept)


def one_in_auto(robots: dict, looks: dict) -> dict:
    """In auto the station scores for one robot an alliance (Balance.public() counts
    one) and the record names one: of several on it, keep the one the corner camera
    saw on it most (then the surest). ``looks``: team -> (times on it, times seen)."""
    up = [t for t, s in robots.items() if s >= 0.5]
    if len(up) < 2:
        return robots
    corner = {t: len(on) / len(seen) for t, (on, seen) in looks.items() if len(seen) >= 3}
    keep = max(up, key=lambda t: (corner.get(t, -1.0), robots[t]))
    return {t: (s if t == keep or t not in up else 0.0) for t, s in robots.items()}


def _assess(station: Station, period: str, t_end: float, tracks: list,
           tracker_rows: Optional[list] = None, close: Optional[list] = None,
           teams: Optional[list] = None, scored: bool = False, last: Optional[dict] = None) -> Balance:
    """Who is on ``station`` and whether it is level, at ``t_end`` (end of auto or
    final buzzer, video seconds). ``tracks``: scoring.link() of the corner rows;
    ``close``: CornerPass.close_ups() at CLOSE_UP_S after ``t_end``; ``last``: team ->
    its last corner look before the buzzer (robots.Seen), see LAST_SEEN_S."""
    al = station.alliance
    lo, hi = (t_end + s for s in (AUTO_LOOK_S if period == "auto" else END_LOOK_S))
    state, sure = station.state(lo, hi)
    looks, times = {}, set()
    for tr in tracks:
        if not tr.rows or tr.rows[0].alliance != al or tr.rows[0].cam != VIEW[al]:
            continue
        near = [s for s in tr.rows if lo - 0.5 <= s.t <= hi]
        if not near or not tr.probs:
            continue
        team = max(tr.probs, key=tr.probs.get)
        if tr.probs[team] < 0.6:
            continue
        for s in near:
            times.add(s.t)
            on, seen = looks.setdefault(team, (set(), set()))
            seen.add(s.t)
            if s.on_platform and over_platform(s.xy) == al:
                on.add(s.t)
    # of the pictures the team was read in, as robots hide each other up there
    robots = {t: len(on) / len(seen) for t, (on, seen) in looks.items() if len(seen) >= 3}
    for team in {team for _t, team, _xy in tracker_rows or ()}:
        xy = [p for t, u, p in tracker_rows if u == team and lo - 1.0 <= t <= hi]
        if len(xy) >= 3 and team not in robots:
            robots[team] = float(np.mean([over_platform(p, 0.2) == al for p in xy]))
    hidden: list = []
    if close and teams:                  # the main camera, enlarged, has the last word
        for team, on in from_close_ups(close, al, teams, t_end, t_end + 5.0).items():
            robots[team] = 1.0 if on else 0.0
        # robots hide behind each other up there: whoever is missing from the
        # rest of the field is on the platform too
        up = [t for t in teams if robots.get(t, 0.0) >= 0.5]
        missing = [t for t in teams if t not in up and not (t in robots and robots[t] < 0.2)]
        # ... but not on a tilted station: there a missing robot was more often
        # elsewhere (2023cur, 128 quals: 8 right, 15 wrong; level or unclear: 133 / 26)
        if period == "endgame" and missing and state != "tilted":
            away = elsewhere(close, al, t_end, t_end + 5.0)
            room = len(teams) - len(up) - away       # robots of theirs not accounted for
            if len(up) + away > 0 and room >= len(missing):
                hidden = missing
            elif len(up) > 0 and room == 1:          # one of two: whose number shows up there?
                team, q = _share(glimpses(close, al, missing, t_end, t_end + 5.0), missing)
                hidden = [team] if q >= 0.8 else []
            if last is not None:                     # last seen far out in the field: not on it (LAST_SEEN_S)
                hidden = [t for t in hidden if last.get(t) is None or not _outside(al, last[t].xy)]
    if period == "auto" and not scored:  # 2023cur: never two in the record; said 13 times
        robots = one_in_auto(robots, looks)
    out = Balance(al, period, state, sure, {t: s for t, s in robots.items() if s > 0}, hidden)
    if out.state == "unclear" and out.docked:
        # the platform's edges were hidden: a station with robots docked ended level
        # 85% of the time (2023cur quals, auto and endgame alike)
        out.state, out.level_assumed = "level", True
    return out


def assess(station: Station, period: str, t_end: float, tracks: list, rows: Optional[list] = None,
           close: Optional[list] = None, teams: Optional[list] = None, score: Optional[list] = None,
           segments: Optional[dict] = None, last_from: Optional[float] = None) -> Balance:
    """_assess() with two more witnesses: ``score``, the alliance's score box steps, for
    auto, and ``segments`` (the corner cameras' calibrations) for the endgame. 2023cur, all
    130 quals: docking calls +12 (odd +9, even +3) and +18 (odd +11, even +7). ``last_from``:
    the video second LAST_SEEN_S before the end of the match (later where the video skips)."""
    if period == "auto":
        out = _assess(station, period, t_end, tracks, rows, close, teams, scored=bool(score))
        return _scored_in_auto(out, t_end, tracks, score) if score else out
    seen = {t: _last_look(station.alliance, t_end - LAST_SEEN_S if last_from is None else last_from, t_end, tracks, t)
            for t in teams or ()}
    if segments:
        tracks, off = _after_buzzer(station.alliance, t_end, tracks, segments)
        rows = list(rows or []) + [(t_end, t, (F.LENGTH / 2, F.WIDTH / 2)) for t in off for _ in range(3)]
    return _assess(station, period, t_end, tracks, rows, close, teams, last=seen)


def _last_look(al: str, since: float, t_end: float, tracks: list, team: str):
    """The team's last corner look between ``since`` and just after ``t_end``, or None."""
    best = None
    for tr in tracks:
        if not tr.rows or not tr.probs or tr.rows[0].alliance != al or tr.rows[0].cam != VIEW[al]:
            continue
        p = tr.probs
        if max(p, key=p.get) != team or p[team] < 0.6:
            continue
        pre = [s for s in tr.rows if since <= s.t <= t_end + 0.5]
        if pre and (best is None or pre[-1].t > best.t):
            best = pre[-1]
    return best


def _outside(al: str, xy) -> bool:
    """More than half a robot outside the alliance's community."""
    wall, y, m = F.from_wall(al, xy[0]), xy[1], F.ROBOT_HALF_M
    inner, outer = F.COMMUNITY_X
    return not ((wall <= outer + m and y <= F.CS_Y[1] + m) or (wall <= inner + m and y <= F.COMMUNITY_Y + m))


def _scored_in_auto(out: Balance, t_end: float, tracks: list, score: list) -> Balance:
    """``out`` made to fit the score box: no jump, nobody docked; a jump, exactly one robot
    did, the one the corner camera saw on the platform in most pictures."""
    al, n = out.alliance, {}
    for tr in tracks:
        if tr.rows and tr.probs and tr.rows[0].alliance == al and tr.rows[0].cam == VIEW[al]:
            team = max(tr.probs, key=tr.probs.get)
            if tr.probs[team] >= 0.6:
                n.setdefault(team, set()).update(s.t for s in tr.rows if abs(s.t - t_end) <= 5.0
                                                 and s.on_platform and over_platform(s.xy) == al)
    n = {t: len(v) for t, v in n.items() if v}
    up = [t for t, s in out.robots.items() if s >= 0.5]
    if not any(AUTO_JUMP_S[0] <= t - t_end <= AUTO_JUMP_S[1] and d >= 8 and d != 9 for t, d, _total in score):
        up = []
    elif len(up) != 1:
        up = sorted(up or n, key=lambda t: (n.get(t, 0), out.robots.get(t, 0.0)))[-1:]
    out.robots = {t: max(out.robots.get(t, 0.0), 0.5) if t in up else 0.0 for t in {*out.robots, *up}}
    if out.level_assumed and not up:
        out.state, out.level_assumed = "unclear", False
    elif out.state == "unclear" and up:
        out.state, out.level_assumed = "level", True
    return out


def _after_buzzer(al: str, t_end: float, tracks: list, segments: dict) -> tuple:
    """(corner tracks around the buzzer, teams last seen off the station). A half-hidden bumper
    looks small, so the low corner camera puts robots on the platform behind it: a look that
    lands on the platform at platform height is on it. Weakly read tracks are no robots."""
    def settle(s):
        q = robot_centre(calibrate.at(segments[s.cam], s.t), s.box, BUMPER_Z + F.CS_TOP_Z, reach=20.0)
        return replace(s, xy=q, on_platform=True) if q is not None and over_platform(q, 0.0) == al else s

    lo, hi = t_end + END_LOOK_S[0] - 0.5, t_end + END_LOOK_S[1]
    keep, last = [], {}
    for tr in tracks:
        if not tr.rows or not tr.probs or tr.rows[0].alliance != al or tr.rows[0].cam != VIEW[al]:
            continue
        team = max(tr.probs, key=tr.probs.get)
        if tr.probs[team] < 0.6:
            continue
        near, late = ([s for s in tr.rows if a <= s.t <= hi] for a in (lo, t_end - LAST_OFF_S))
        clear = [np.mean([s.probs.get(team, 0.0) for s in r if s.probs] or [0.0]) >= CLEAR_READ for r in (near, late)]
        if near and clear[0]:
            keep.append(scoring.Track([settle(s) for s in near], tr.logp))
        if late and clear[1] and (team not in last or late[-1].t > last[team].t):
            last[team] = settle(late[-1])
    return keep, [t for t, s in last.items() if not (s.on_platform and over_platform(s.xy) == al)]
