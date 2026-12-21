"""The scoreboard as a second witness: which pieces it confirms, and which
points nobody was seen scoring.

A teleop piece is worth 2 (floor), 3 (mid) or 5 (high) and the score box follows
about 1.8 s later. Links add 5 more and two pieces can share one jump."""
from __future__ import annotations

from itertools import combinations

from web.chargedup.scorebox import video_second

LAG_S = (0.0, 4.0)                    # from the piece to its points on the screen
LINK = 5
ENDGAME_S = 30.0                      # the game's endgame: robots head for the charge station
# A bumper of this alliance's colour can pass for this piece on a floor spot: blue
# bumpers fall inside cube purple (nodes.PURPLE starts at hue 114), red ones match
# neither piece's colour.
LOOKALIKE = {"blue": ("cube",), "red": ()}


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
    out, a, b = {}, res["clock"]["teleop"] + 2.0, video_second(res["clock"], 12.0)
    for al in ("red", "blue"):
        idx = [i for i, p in enumerate(res["pieces"]) if p["alliance"] == al]
        c = check([res["pieces"][i] for i in idx], (res.get("score_box") or {}).get(al) or [], a, b)
        out[al] = {**c, "confirmed": [idx[i] for i in c["confirmed"]], "unconfirmed": [idx[i] for i in c["unconfirmed"]]}
    return out


def lookalikes(res: dict) -> list:
    """Indices of res["pieces"] more likely to be a robot on the charge station
    than a piece: on a floor spot the station's robots hide from the corner camera
    (res["behind_station"]: {alliance: [TBA columns]}), of the colour the
    alliance's bumpers can pass for, first seen in the endgame, and with no score
    box jump for it. 2023cur, 128 quals: of 63 such pieces 50 were not there. A bumper never
    earns points, so a cube the score clearly paid for stays (res["paid_floor"]: ledger.paid()):
    the jump check misses a cube put down while hidden. 2023cur floor +3 on the odd quals,
    where it was chosen, +4 on the even ones; 2023gal +1."""
    behind = res.get("behind_station") or {}
    if not any(behind.values()):
        return []
    ok = {i for al in match_check(res).values() for i in al["confirmed"]}
    endgame = video_second(res["clock"], ENDGAME_S)
    paid = {tuple(x) for x in res.get("paid_floor") or ()}
    return [i for i, p in enumerate(res["pieces"])
            if p["row"] == "low" and p["column"] in behind.get(p["alliance"], ())
            and p["piece"] in LOOKALIKE.get(p["alliance"], ())
            and p["video_s"] >= endgame and i not in ok
            and (p["alliance"], p["column"]) not in paid]
