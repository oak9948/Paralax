"""The scoreboard as a second witness: which pieces it confirms, and which
points nobody was seen scoring.

A teleop piece is worth 2 (floor), 3 (mid) or 5 (high) and the score box follows
about 1.8 s later. Links add 5 more and two pieces can share one jump."""
from __future__ import annotations

from itertools import combinations

LAG_S = (0.0, 4.0)                    # from the piece to its points on the screen
LINK = 5


def explains(jump: int, points: list) -> bool:
    """Whether pieces worth ``points`` (and any links) can make up the jump."""
    rest = jump - sum(points)
    return rest >= 0 and rest % LINK == 0 and rest <= LINK * len(points)


def check(pieces: list, box: list, start: float, end: float) -> dict:
    """One alliance's teleop, ``start`` to ``end`` in video seconds. ``pieces``:
    result rows; ``box``: [(t, points added, total)]. -> {"confirmed": [piece
    index], "unconfirmed": [piece index], "unexplained": [(t, points)]}. The
    last seconds are left out: balancing points land there."""
    todo = [i for i, p in enumerate(pieces) if start <= p["video_s"] <= end]
    confirmed, unexplained = set(), []
    for t, d, _total in box:
        if not start + LAG_S[0] <= t <= end + LAG_S[1] or d <= 0:
            continue
        near = [i for i in todo if i not in confirmed and LAG_S[0] <= t - pieces[i]["video_s"] <= LAG_S[1]]
        # the pieces that leave the fewest points to links, then the fewest pieces
        fits = [(d - sum(pieces[i]["points"] for i in c), k, c) for k in (1, 2, 3) for c in combinations(near, k)
                if explains(d, [pieces[i]["points"] for i in c])]
        best = min(fits)[2] if fits else None
        if best:
            confirmed.update(best)
        elif t <= end:
            unexplained.append((t, d))
    return {"confirmed": sorted(confirmed), "unconfirmed": [i for i in todo if i not in confirmed],
            "unexplained": unexplained}


def match_check(res: dict) -> dict:
    """{alliance: check()} with indices into res["pieces"]."""
    out, a, b = {}, res["clock"]["teleop"] + 2.0, res["clock"]["end"] - 12.0
    for al in ("red", "blue"):
        idx = [i for i, p in enumerate(res["pieces"]) if p["alliance"] == al]
        c = check([res["pieces"][i] for i in idx], res["score_box"][al], a, b)
        out[al] = {**c, "confirmed": [idx[i] for i in c["confirmed"]], "unconfirmed": [idx[i] for i in c["unconfirmed"]]}
    return out
