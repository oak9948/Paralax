"""Watch every grid node in the corner views: when does a cone or a cube appear?

For each node the place a scored piece fills is projected into the view of the
corner camera that faces that grid, and the share of that patch that is cone
yellow or cube purple is followed through the match. Robots in front of the
grid hide nodes, so a fill is dated by the last look at the node empty and the
first look at it filled."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import cv2
import numpy as np

from web.chargedup import field as F

VIEW = {"red": "corner_left", "blue": "corner_right"}
HZ = 5.0
# OpenCV HSV ranges (H 0-180)
YELLOW = ((12, 110, 110), (34, 255, 255))
PURPLE = ((114, 75, 70), (140, 255, 255))
PIECES = ("cone", "cube")


def tba_column(alliance: str, col: int) -> int:
    """Our column (0 at the scoring-table side, y = 0.51 m) -> The Blue Alliance's
    (0 at the left, looking at the grid from the field). Its own inverse."""
    return col if alliance == "blue" else F.COLUMNS - 1 - col


# Where a piece may rest on a node, metres from its centre: (toward the alliance
# wall, sideways). Cones are held by their pole; cubes lie anywhere on their
# shelf and everything lies anywhere on the floor nodes.
RESTS = {"cone": ((0.0, 0.0),),
         "cube": tuple((a, b) for a in (-0.08, 0.0, 0.10, 0.20) for b in (-0.10, 0.0, 0.10)),
         # floor: not out toward the field and at most 7 cm sideways; a piece further out
         # was mostly a tipped cone or a loose piece in front of the grid (chosen on the
         # odd 2023cur quals; all 130 re-scored with it: floor spots wrong 273 -> 262)
         "floor": tuple((a, b) for a in (0.0, 0.10) for b in (-0.07, 0.0, 0.07)),
         "floor_lying": tuple((a, b) for a in (-0.10, 0.0, 0.10) for b in (-0.07, 0.0, 0.07))}


MAIN_SLACK_PX = tuple((a, b) for a in (0, -3, 3) for b in (0, -3, 3))


def patches(cal, alliance: str, row: str, col: int, piece: str) -> list:
    """Polygons (view pixels) the body of a scored ``piece`` can fill, the
    usual one first."""
    c = F.node_xyz(alliance, row, col, piece)
    back = -1.0 if alliance == "blue" else 1.0
    if piece == "cone":                  # a triangle above a square base
        h, b = F.CONE_H / 2, F.CONE_BASE / 2
        body = [(-.62 * b, -.80 * h), (.62 * b, -.80 * h), (.16 * b, .80 * h), (-.16 * b, .80 * h)]
        lying = [(-.14, -h + .02), (.14, -h + .02), (.14, -h + .15), (-.14, -h + .15)]
    else:
        s = 0.36 * F.CUBE_SIZE
        body, lying = [(-s, -s), (s, -s), (s, s), (-s, s)], None
    spots = RESTS["floor" if row == "B" else piece]
    shapes = [(q, body) for q in sorted(spots, key=lambda q: abs(q[0]) + abs(q[1]))]
    if row == "B" and lying:             # a cone that tipped over still counts
        shapes += [(q, lying) for q in RESTS["floor_lying"]]
    out = []
    for (dx, dy), shape in shapes:
        uv, ok = cal.project_checked([(c[0] + back * dx, c[1] + dy + y, c[2] + z) for y, z in shape],
                                     margin_px=2.0)
        if ok.all():
            out.append(uv)
    return out


STATION_ROBOT_Z = 1.4                    # top of a robot standing on the charge station, metres


def behind_station(cal, alliance: str, cam_xyz) -> list:
    """TBA columns (1-9) of the alliance's floor spots that robots on its charge
    station hide from ``cal``'s camera (at ``cam_xyz``, field metres): most of
    the spot's resting places fall inside the station's robot volume (CS_X x
    CS_Y x 0..STATION_ROBOT_Z) as the camera sees it, and the station is nearer
    the camera. Curie's corner cameras stand near the center line: blue 1-4, red 6-9."""
    X = lambda x: F.to_field(alliance, x)
    box = [(X(x), y, z) for x in F.CS_X for y in F.CS_Y for z in (0.0, STATION_ROBOT_Z)]
    uv, ok = cal.project_checked(box, margin_px=None)
    if int(np.sum(ok)) < 4:
        return []
    hull = cv2.convexHull(np.float32(np.asarray(uv)[np.asarray(ok)])).reshape(-1, 2)
    cam = np.asarray(cam_xyz, float)
    station = np.array([X(sum(F.CS_X) / 2), sum(F.CS_Y) / 2, STATION_ROBOT_Z / 2])
    out = []
    for col in range(F.COLUMNS):
        polys = patches(cal, alliance, "B", col, "cube")
        if not polys:
            continue
        inside = np.mean([cv2.pointPolygonTest(hull, (float(c[0]), float(c[1])), False) >= 0
                          for c in (q.mean(axis=0) for q in polys)])
        spot = np.asarray(F.node_xyz(alliance, "B", col, "cube"), float)
        if inside >= 0.5 and np.linalg.norm(spot - cam) > np.linalg.norm(station - cam):
            out.append(tba_column(alliance, col) + 1)
    return sorted(out)


def colour_masks(view: np.ndarray) -> dict:
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    return {"cone": cv2.inRange(hsv, np.array(YELLOW[0]), np.array(YELLOW[1])),
            "cube": cv2.inRange(hsv, np.array(PURPLE[0]), np.array(PURPLE[1]))}


@dataclass
class Trace:
    """One node and piece type through the match."""
    alliance: str
    row: str
    col: int                             # ours; tba_column() for TBA's
    piece: str
    t: np.ndarray                        # video seconds
    share: np.ndarray                    # of the patch in the piece's colour, 0..1
    look: np.ndarray                     # of the patch unchanged from the empty node, 0..1
    cam: str = ""


def _empty_look(px: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The node with nothing on it: the most common look while none of the
    piece's colour is there. Robots come and go, the grid stays."""
    calm = px[share < 0.10]
    return np.median(calm if len(calm) >= 10 else px, axis=0)


def _best_rest(share: np.ndarray, hz: float) -> np.ndarray:
    """(looks, places) -> the best place's share per look. A place that has the
    colour before the match starts and never loses it is something behind the
    grid (a screen, a shirt), not a piece."""
    if hz <= 0:                          # not the start of the match: nothing to compare with
        return share.max(axis=1)
    k = max(1, int(hz))
    early = np.median(share[:2 * k], axis=0)
    ever_clear = np.sort(share, axis=0)[min(k, len(share) - 1)] < 0.15
    keep = (early <= 0.25) | ever_clear
    return share[:, keep].max(axis=1) if keep.any() else np.zeros(len(share))


def watch(video, cals: dict, crops: dict, t0: float, t1: float, hz: float = HZ,
          views: Optional[dict] = None, opening: bool = True) -> list:
    """[Trace] for every node and allowed piece type. ``cals`` / ``crops``: by
    camera name. A node outside its corner view (the cameras get bumped) is
    watched in the main view instead, when ``cals`` has one. ``views``:
    {alliance: camera}, VIEW by default. ``opening``: t0 is before the match,
    when the grids are empty."""
    jobs: dict = {}
    for al, first in (views or VIEW).items():
        for row in F.ROWS:
            for col in range(F.COLUMNS):
                for piece in F.allowed(row, col):
                    for cam in (first, "main"):
                        if cam not in cals:
                            continue
                        _x, _y, w, h = crops[cam]
                        ms = []
                        polys = patches(cals[cam], al, row, col, piece)
                        if cam == "main":        # a cone is 8 px wide there, the calibration
                            polys = [p + d for p in polys for d in MAIN_SLACK_PX]    # good to 3
                        for poly in polys:
                            m = np.zeros((h, w), np.uint8)
                            cv2.fillPoly(m, [np.round(poly * 8).astype(np.int32)], 1, shift=3)
                            if m.sum() >= 12:
                                ms.append(np.nonzero(m))
                        if ms:
                            jobs.setdefault(cam, []).append(((al, row, col, piece), ms, [], []))
                            break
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
            for cam, rows in jobs.items():
                x, y, w, h = crops[cam]
                v = f[y:y + h, x:x + w]
                masks = colour_masks(v)
                for (_al, _row, _col, piece), ms, share, px in rows:
                    share.append([float((masks[piece][m] > 0).mean()) for m in ms])
                    px.append(v[ms[0]].astype(np.int16))
        i += 1
    cap.release()
    t, out = np.array(ts), []
    for cam, rows in jobs.items():
        for (al, row, col, piece), _ms, share, px in rows:
            s, p = _best_rest(np.array(share), hz if opening else 0.0), np.stack(px)
            e = _empty_look(p, s)
            look = (np.abs(p - e).max(axis=2) < 30).mean(axis=1)
            out.append(Trace(al, row, col, piece, t, s, look, cam))
    return out


def watch_segments(video, segments: dict, crops: dict, t0: float, t1: float, hz: float = HZ) -> list:
    """watch() with {camera: [calibrate.Segment]}: each stretch between camera
    moves is watched with its own calibration and the traces joined."""
    cuts = sorted({t0, t1, *(s.t0 for seg in segments.values() for s in seg if t0 < s.t0 < t1)})
    parts: dict = {}
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 1.0:
            continue
        cals = {cam: next((s.cal for s in seg if s.t0 <= (a + b) / 2 < s.t1), seg[-1].cal)
                for cam, seg in segments.items()}
        for tr in watch(video, cals, crops, a, b - 1e-3, hz, opening=a == t0):
            parts.setdefault((tr.alliance, tr.row, tr.col, tr.piece), []).append(tr)
    out = []
    for (al, row, col, piece), trs in parts.items():
        cam = max(trs, key=lambda t: len(t.t)).cam
        out.append(Trace(al, row, col, piece, *(np.concatenate([getattr(t, k) for t in trs])
                                                for k in ("t", "share", "look")), cam))
    return out


# ------------------------------------------------------------------- fills
FILLED = {"cone": 0.45, "cube": 0.45}    # share of the patch in the piece's colour
EMPTY_LOOK = 0.60
# A cone on the floor lies down or is half hidden: less yellow will do. 2023cur, all 130 quals,
# with floor_fill(): 19 more floor spots right (odd +13, where it was chosen; even +6); 15-36%
# and 0.4-10 s alike. Not for purple: blue bumpers look like part of a cube.
FLOOR_YELLOW, CLEAR_S = 0.25, 2.0
FLOOR_SURE = 0.80                        # of the later looks that must agree, floor only
MIN_FILLED_S = {"T": 2.0, "M": 2.0, "B": 2.0}   # time a piece must be seen on the node. The
# floor used to need 7 s (robots, shadows and loose pieces pass by), but a piece put there late is
# soon hidden by robots; FLOOR_SURE keeps out what comes and goes (2023cur, all 130 quals: floor
# spots wrong 262 -> 235; 2 s chosen on the odd quals, +9 on the even ones)

# A cone on a pole can be nowhere else, so a quarter of the patch in yellow is enough when
# it stays 10 s: the camera sways, and part of the patch then misses the cone. 2023cur, all
# 130 quals: 6 more right, none wrong (nor at any of 20-35% and 5-20 s). Not for cubes, which
# can lie anywhere on their shelf: none right, 3 wrong on the odd quals.
STEADY_CONE = (0.25, 10.0)


@dataclass
class Fill:
    """A piece that appeared on a node."""
    alliance: str
    row: str
    col: int
    piece: str
    t: float                             # best estimate, video seconds
    t_empty: float                       # last look at the node still empty
    t_filled: float                      # first look at it filled
    seen_s: float                        # how long it was seen filled afterwards
    sure: float                          # share of later looks that agree, 0..1
    cam: str = ""                        # the view it was seen in

    def public(self) -> dict:
        return {**asdict(self), "tba_column": tba_column(self.alliance, self.col)}


def _states(tr: Trace, filled: Optional[float] = None) -> np.ndarray:
    """+1 filled, -1 empty, 0 hidden, per sample."""
    f = tr.share >= (FILLED[tr.piece] if filled is None else filled)
    e = (tr.share < 0.15) & (tr.look >= EMPTY_LOOK)
    return np.where(f, 1, np.where(e, -1, 0))


def find_fill(tr: Trace, start: Optional[float] = None) -> Optional[Fill]:
    """When the node went from empty to filled for good, or None. A cone on its
    pole also counts with less of the patch in yellow, when it stays (STEADY_CONE)."""
    f = _find_fill(tr, start, FILLED[tr.piece], MIN_FILLED_S[tr.row])
    if f is None and tr.piece == "cone" and tr.row != "B":
        f = _find_fill(tr, start, *STEADY_CONE)
    return f


def _moment(st: np.ndarray) -> int:
    """The index that splits ``st`` best into before and after a piece was placed."""
    up, down = (st > 0).astype(float), (st < 0).astype(float)
    cost = np.concatenate([[0.0], np.cumsum(up)]) + (down.sum() - np.concatenate([[0.0], np.cumsum(down)]))
    k = len(st) - int(np.argmin(cost[::-1]))        # ties: the latest moment
    while k > 0 and st[k - 1] == 1:
        k -= 1
    return k


def _find_fill(tr: Trace, start: Optional[float], filled: float, least_s: float) -> Optional[Fill]:
    """The moment that disagrees with the fewest looks: filled ones before it (a robot
    carrying a piece past) and empty ones after it. ``filled``: share of the patch
    that counts as filled; ``least_s``: seconds it must be seen filled."""
    st = _states(tr, filled)
    if start is not None:                # a title card or a robot parked in the way, not a piece
        st = np.where(tr.t < start, np.minimum(st, 0), st)
    if not len(st):
        return None
    dt = float(np.median(np.diff(tr.t))) if len(tr.t) > 1 else 0.2
    k = _moment(st)
    after = st[k:]
    seen = float((after > 0).sum() * dt)
    if seen < least_s:
        return None
    on = np.nonzero(after > 0)[0]
    first = k + int(on[0])
    before = np.nonzero(st[:first] < 0)[0]
    last_empty = float(tr.t[before[-1]]) if len(before) else float(tr.t[0])
    t_filled = float(tr.t[first])
    agree = float((after > 0).sum() / max(1, (after != 0).sum()))
    return Fill(tr.alliance, tr.row, tr.col, tr.piece, round(max(t_filled - 0.3, (last_empty + t_filled) / 2), 2),
                round(last_empty, 2), round(t_filled, 2), round(seen, 1), round(agree, 2), tr.cam)


def floor_fill(spot: dict, start: Optional[float] = None, next_cone_t: Optional[float] = None) -> Optional[Fill]:
    """The piece on one floor spot, or None. ``spot``: {piece: Trace}. A cone there may lie
    down or be half hidden, so FLOOR_YELLOW of the patch is enough, unless the next spot
    toward the camera has one since ``next_cone_t`` (it shows in both patches). The spot is
    empty only when the cone's and the cube's patch both look it; when the last CLEAR_S of
    clear looks are empty, the piece is gone. Of two pieces, the one with the most colour x time."""
    states: dict = {}
    for piece, tr in spot.items():
        st = _states(tr)
        if piece == "cone":
            part = tr.share >= FLOOR_YELLOW
            st = np.where(part if next_cone_t is None else part & (tr.t < next_cone_t), 1, st)
        states[piece] = st if start is None else np.where(tr.t < start, np.minimum(st, 0), st)
    both = len(states) == 2 and len({len(st) for st in states.values()}) == 1
    best, most = None, 0.0
    for piece, tr in spot.items():
        st = states[piece]
        if len(st) < 2:
            continue
        empty = np.all([x < 0 for x in states.values()], axis=0) if both else st < 0
        dt, k = float(np.median(np.diff(tr.t))), _moment(st)
        on = k + np.nonzero(st[k:] > 0)[0]
        seen, sure = len(on) * dt, len(on) / max(1, len(on) + int(empty[k:].sum()))
        if seen < MIN_FILLED_S["B"] or sure < FLOOR_SURE:    # on and off: a loose piece or a robot
            continue
        clear, n = np.nonzero((st > 0) | empty)[0], int(round(CLEAR_S / dt))
        if both and len(clear) >= n and empty[clear[-n:]].all():
            continue
        colour = float(tr.share[on].sum() * dt)
        if colour <= most:
            continue
        before = np.nonzero(st[:on[0]] < 0)[0]
        t0, t1 = float(tr.t[before[-1]]) if len(before) else float(tr.t[0]), float(tr.t[on[0]])
        best, most = Fill(tr.alliance, tr.row, tr.col, piece, round(max(t1 - 0.3, (t0 + t1) / 2), 2), round(t0, 2),
                          round(t1, 2), round(seen, 1), round(sure, 2), tr.cam), colour
    return best


def fills(traces: list, start: Optional[float] = None) -> list:
    """One Fill at most per node. Nothing is scored before ``start`` (video seconds), the
    match's first."""
    best, floor, cones = {}, {}, {}
    for tr in traces:
        f = find_fill(tr, start)
        key = (tr.alliance, tr.row, tr.col)
        if tr.row == "B":
            floor.setdefault(key, {})[tr.piece] = tr
            if f and f.sure < FLOOR_SURE:
                continue
        if f and (key not in best or f.seen_s * f.sure > best[key].seen_s * best[key].sure):
            best[key] = f
    for (al, row, col), spot in floor.items():   # the cameras stand past our last column
        near = best.get((al, row, col + 1))
        cones[al, row, col] = near.t_filled if near and near.piece == "cone" else None
    for key, spot in floor.items():
        best[key] = floor_fill(spot, start, cones[key])
    return sorted((f for f in best.values() if f), key=lambda f: f.t)
