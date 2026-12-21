"""The score on screen as a ledger: which floor pieces were paid for?

For each alliance, the story with the fewest surprises that explains every step of its
score after auto. Steps are paid by pieces seen before them (2/3/5, and 5 for a link they
complete). A late payment costs 3 * ln(1 + lag / S). A surprise costs C: a foul, a
correction, a piece never paid, a piece nobody saw on a floor spot that stopped looking
empty. An odd one costs 2C: points that fit nothing, a mid or high piece never paid, a
floor piece paid before it was seen. A floor piece changes only when every story that
says otherwise costs C / 2 more than the best one.

People enter that score by hand during the match. The Blue Alliance's record is not used.
2023cur, all 130 quals: 40 more floor spots right (odd +22, where S and C were chosen;
even +18). S 5-16 and C 3-6 all gain on the odd quals."""
from __future__ import annotations

import functools
from itertools import combinations
from math import log

import numpy as np

from web.chargedup import nodes as N, scorebox as SB

S, C = 8.0, 4.0
BEAM, DARK_S = 60, 5.0                # stories kept per step; a spot dark for less than this is not looked at
PTS = {"B": 2, "M": 3, "T": 5}


@functools.lru_cache(maxsize=None)
def row_links(m):
    """Links in one row; ``m``: bit per filled column."""
    n = c = 0
    while c <= 6:
        if (m >> c) & 7 == 7: n, c = n + 1, c + 3
        else: c += 1
    return n

def dark(traces, clock):
    """{(alliance, our col): (piece, since)}: floor spots where a piece's patch stopped looking empty for good."""
    last = {}
    for tr in traces:
        if tr.row == "B":
            st = N._states(tr); e = np.nonzero(st < 0)[0]; t = float(tr.t[e[-1]]) if len(e) else 0.0
            last.setdefault((tr.alliance, tr.col), []).append((t, -int(((st > 0) & (tr.t > t)).sum()), tr.piece))
    lim = SB.video_second(clock, DARK_S)
    return {k: (min(v)[2], min(v)[0]) for k, v in last.items() if min(v)[0] < lim}

def stories(al, fills, box, clock, spots):
    """(pieces, [(cost, entered, {open index: step s})]) best first. A piece: (row, col, not before, seen at, pts, open)."""
    tele, end = clock["teleop"], clock["end"]
    P, start = [], [0, 0, 0]
    for f in fills:
        if f.alliance != al: continue
        c = N.tba_column(al, f.col)
        if f.t <= tele and f.row != "B": start["BMT".index(f.row)] |= 1 << c
        else: P.append(("BMT".index(f.row), c, f.t_empty, f.t_filled, PTS[f.row], False, f))
    have = {p[1] for p in P if p[0] == 0}
    P += [(0, N.tba_column(a, col), t, 0.0, 2, True, None) for (a, col), (_p, t) in spots.items() if a == al and N.tba_column(a, col) not in have]
    seen = [p[3] for p in P if not p[5] and p[6].t > tele]
    t0 = max(tele + 1, min(min(seen, default=end), tele + 12) - 0.6)
    @functools.lru_cache(maxsize=None)
    def L(E):
        m = list(start)
        for i in E: m[P[i][0]] |= 1 << P[i][1]
        return sum(map(row_links, m))
    auto = [i for i, p in enumerate(P) if p[0] == 0 and p[2] <= tele]
    st = {}
    for k in range(len(auto) + 1):
        for A in combinations(auto, k):
            o = [i for i in A if P[i][5]]
            if len(o) <= 1: st[frozenset(A)] = (C * len(o), {i: tele for i in o})
    for t, d, _total in box:
        if t <= t0: continue
        new, lim = {}, min(c for c, _w in st.values()) + 4 * C
        def put(E, c, w):
            if E not in new or c < new[E][0] - 1e-9: new[E] = (c, w)
        for E, (c0, w) in st.items():
            if c0 > lim: continue
            if d < 0:
                put(E, c0 + 2 * C, w)
                for k in (1, 2):
                    for A in combinations(sorted(E), k):
                        E1 = E.difference(A)
                        if sum(P[i][4] for i in A) + 5 * (L(E) - L(E1)) == -d: put(E1, c0 + C, w)
                continue
            pay = {}
            for i, p in enumerate(P):
                if i in E or p[4] > d: continue
                if p[2] - 0.6 <= t: pay[i] = C if p[5] else 3 * log(1 + max(0.0, t - p[3]) / S)
                elif p[0] == 0 and not p[5]: pay[i] = 2 * C
            for k in range(5):
                for A in combinations(pay, k):
                    s = sum(P[i][4] for i in A)
                    o = [i for i in A if P[i][5]]
                    if s > d or len(o) > 1: continue
                    c = c0 + sum(pay[i] for i in A)
                    if c > lim + C: continue
                    E1 = E.union(A); u = d - s - 5 * (L(E1) - L(E))
                    if u >= 0: put(E1, c + (C if u in (5, 12) else 2 * C if u else 0), {**w, **{i: t for i in o}} if o else w)
        st = dict(sorted(new.items(), key=lambda kv: kv[1][0])[:BEAM])
    out = []
    for E, (c, w) in st.items():
        for i, p in enumerate(P):
            if i not in E and not p[5]: c += min(C if p[0] == 0 else 2 * C, 2 * log(1 + max(0.0, end + 2.5 - p[3]) / S))
        out.append((c, E, w))
    return P, sorted(out, key=lambda x: x[0])

def settle(fills, score_box, clock, spots):
    """``fills`` with the floor pieces the score on screen rules out left out, and those it
    needs put in. ``score_box``: {alliance: steps}; ``spots``: dark()."""
    out = list(fills)
    for al in ("red", "blue"):
        box = (score_box or {}).get(al) or []
        if not box: continue
        P, res = stories(al, fills, box, clock, spots)
        c, E, w = res[0]
        for i, p in enumerate(P):
            if p[0]: continue
            other = min((r[0] for r in res if (i in r[1]) != (i in E)), default=1e9) - c
            if not p[5] and i not in E and other >= C / 2: out = [f for f in out if f is not p[6]]
            if p[5] and i in E and other >= C / 2:
                col = N.tba_column(al, p[1]); t = max(w[i] - 2.0, clock["start"])
                out.append(N.Fill(al, "B", col, spots[al, col][0], t, p[2], t, 0.0, 0.0, N.VIEW[al]))
    return sorted(out, key=lambda f: f.t)


def paid(fills, score_box, clock, spots) -> set:
    """{(alliance, TBA column)} of floor pieces that were seen and that the score clearly paid
    for: the best story pays them and every story that does not costs C / 2 more."""
    out = set()
    for al in ("red", "blue"):
        box = (score_box or {}).get(al) or []
        if not box:
            continue
        P, res = stories(al, fills, box, clock, spots)
        c, E, _w = res[0]
        for i, p in enumerate(P):
            if p[0] or p[5] or i not in E:
                continue
            if min((r[0] for r in res if (i in r[1]) != (i in E)), default=1e9) - c >= C / 2:
                out.add((al, p[1] + 1))
    return out
