"""Who scored each piece, and what it was worth."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from web.chargedup import field as F
from web.chargedup.nodes import Fill, tba_column

LINK_GAP_S, LINK_M, LINK_M_S = 0.9, 0.55, 5.0
BEFORE_S, AFTER_S = 3.0, 0.4          # looks at who is there: around the fill's window
REACH_Y_M = 0.40                      # sideways offset (1 sigma) of a robot scoring on a node
REACH_WALL_M = (1.0, 3.0)             # robot centre, distance from the alliance wall
SURE_SHARE = 0.75                     # of the evidence for the best team
# Nobody near the node then: look wider, from 6 s before to 2 s after, 0.6 m to the side and
# 3.5 m out. Checked against BREAD's own scouting of 2023 Curie: pieces given to the right
# robot 88.3% -> 90.1% on the odd quals, where it was chosen, 85.5% -> 89.4% on the even ones.
WIDE = (6.0, 2.0, 0.60, 3.5)


@dataclass
class Track:
    """One robot followed in one corner view."""
    rows: list = field(default_factory=list)
    logp: dict = field(default_factory=dict)

    @property
    def probs(self) -> dict:
        if not self.logp:
            return {}
        v = np.array(list(self.logp.values()))
        p = np.exp(v - v.max())
        return dict(zip(self.logp, p / p.sum()))

    def add(self, s) -> None:
        self.rows.append(s)
        for t, p in s.probs.items():
            # one picture never counts for more than 20:1
            self.logp[t] = self.logp.get(t, 0.0) + float(np.log(max(p, 0.05)))


def link(seen: list) -> list:
    """Corner-view rows -> [Track]: nearest neighbour in field metres, per camera
    and alliance. Two clearly different numbers never join."""
    done, live = [], []
    for s in sorted(seen, key=lambda s: s.t):
        done += [t for t in live if s.t - t.rows[-1].t > LINK_GAP_S]
        live = [t for t in live if s.t - t.rows[-1].t <= LINK_GAP_S]
        best, at = None, None
        for t in live:
            o = t.rows[-1]
            if o.cam != s.cam or o.alliance != s.alliance or o.t >= s.t:
                continue
            d = float(np.hypot(o.xy[0] - s.xy[0], o.xy[1] - s.xy[1]))
            if d > LINK_M + LINK_M_S * (s.t - o.t):
                continue
            p = t.probs
            if p and s.probs:
                a, b = max(p, key=p.get), max(s.probs, key=s.probs.get)
                if a != b and p[a] > 0.9 and s.probs[b] > 0.9:
                    continue
            if best is None or d < best:
                best, at = d, t
        if at is None:
            at = Track()
            live.append(at)
        at.add(s)
    return done + live


@dataclass
class Score:
    """One scored piece."""
    fill: Fill
    period: str                          # "auto" | "teleop"
    match_s: Optional[float]             # seconds since the match started
    points: int
    team: Optional[str]
    sure: float                          # share of the evidence for that team
    evidence: dict                       # team -> weight
    pictures: int                        # pictures of a robot at the node

    def public(self) -> dict:
        f = self.fill
        return {"alliance": f.alliance, "team": self.team, "sure": round(self.sure, 2),
                "piece": f.piece, "row": F.ROW_NAMES[f.row], "column": tba_column(f.alliance, f.col) + 1,
                "period": self.period, "points": self.points, "video_s": f.t, "view": f.cam,
                "match_s": None if self.match_s is None else round(self.match_s, 1),
                "evidence": {k: round(v, 2) for k, v in self.evidence.items()}}


UNNAMED = "?"                         # evidence for a robot nobody could name


def _who(f: Fill, tracks: list, tracker_rows: Optional[list] = None, teams: Optional[list] = None) -> tuple:
    """(team or None, share, {team: weight}, pictures). ``tracks``: link().
    ``tracker_rows``: match.tracker_rows() of the main tracker, used when the
    corner view saw nobody there. A robot it could not name counts as evidence
    for nobody, so a named one that was only near by does not get the piece.
    ``teams``: the alliance's teams; other names are ignored."""
    y0, lo, hi = F.node_y(f.col), f.t_empty - BEFORE_S, f.t_filled + AFTER_S
    mid = f.t
    ev: dict = {}
    n = 0

    def weight(t, xy):
        wall = F.from_wall(f.alliance, xy[0])
        if not REACH_WALL_M[0] - 0.4 <= wall <= REACH_WALL_M[1]:
            return 0.0
        near = np.exp(-0.5 * ((xy[1] - y0) / REACH_Y_M) ** 2)
        back = 1.0 if wall <= 2.3 else float(np.exp(-(wall - 2.3) / 0.35))
        when = float(np.exp(-abs(t - mid) / 1.5))
        return float(near * back * when)

    for tr in tracks:
        if not tr.rows or tr.rows[0].alliance != f.alliance:
            continue
        p = tr.probs
        if not p:
            continue
        for s in tr.rows:
            if lo <= s.t <= hi:
                w = weight(s.t, s.xy)
                if w > 0.02:
                    n += 1
                    for t, q in p.items():
                        ev[t] = ev.get(t, 0.0) + w * q
    if sum(ev.values()) < 0.15 and tracker_rows:
        for t, team, xy in tracker_rows:
            if team.startswith(UNNAMED):
                if team[1:] != f.alliance:
                    continue
                team = UNNAMED
            elif teams and team not in teams:
                continue
            if lo <= t <= hi:
                w = weight(t, xy)
                if w > 0.02:
                    n += 1
                    ev[team] = ev.get(team, 0.0) + w
    tot = sum(ev.values())
    if tot < 0.05:
        return None, 0.0, ev, n
    best = max((t for t in ev if t != UNNAMED), key=ev.get, default=None)
    if best is None:
        return None, 0.0, ev, n
    share = ev[best] / tot
    return (best if share >= 0.5 else None), float(share), ev, n


def who(f: Fill, tracks: list, tracker_rows: Optional[list] = None, teams: Optional[list] = None) -> tuple:
    """_who(), and when it names nobody, _who() looking further around the node (WIDE)."""
    got = _who(f, tracks, tracker_rows, teams)
    if got[0] is not None:
        return got
    global BEFORE_S, AFTER_S, REACH_Y_M, REACH_WALL_M
    keep = BEFORE_S, AFTER_S, REACH_Y_M, REACH_WALL_M
    BEFORE_S, AFTER_S, REACH_Y_M, REACH_WALL_M = WIDE[0], WIDE[1], WIDE[2], (REACH_WALL_M[0], WIDE[3])
    try:
        wide = _who(f, tracks, tracker_rows, teams)
    finally:
        BEFORE_S, AFTER_S, REACH_Y_M, REACH_WALL_M = keep
    return wide if wide[0] is not None else got


def links(nodes: set) -> int:
    """Links in one alliance's filled {(row, TBA column)}: three in a row side by
    side, each node used once."""
    n = 0
    for r in F.ROWS:
        c = 0
        while c <= F.COLUMNS - 3:
            if all((r, c + k) in nodes for k in range(3)):
                n, c = n + 1, c + 3
            else:
                c += 1
    return n


def score_pieces(fills: list, tracks: list, start_s: Optional[float], auto_end_s: float,
                 tracker_rows: Optional[list] = None, roster: Optional[dict] = None) -> list:
    """[Score] for every fill. ``start_s``: video second the match started;
    ``auto_end_s``: video second up to which a piece counts as auto."""
    out = []
    for f in fills:
        auto = f.t <= auto_end_s
        team, share, ev, n = who(f, tracks, tracker_rows, (roster or {}).get(f.alliance))
        out.append(Score(f, "auto" if auto else "teleop", None if start_s is None else f.t - start_s,
                         (F.POINTS_AUTO if auto else F.POINTS_TELEOP)[f.row], team, share, ev, n))
    return out
