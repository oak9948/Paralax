"""2023 CHARGED UP field geometry, in the field frame the tag layout uses:
metres, origin at the blue alliance wall / scoring-table corner, x toward red,
y toward the loading-zone side, z up. Red's half mirrors x.

Dimensions: the 2023 game manual / official field drawings (as published in
FRC 6328's 2023 FieldConstants). Nodes are numbered as in The Blue Alliance's
score breakdown: see ``tba_column``."""
from __future__ import annotations

import functools

import numpy as np

IN = 0.0254
LENGTH, WIDTH = 16.54175, 8.0137
TAG_SIZE_M = 6.0 * IN                 # black square of the 2023 16h5 tags
TAG_FAMILY = "tag16h5"

# Grid, from the blue alliance wall
GRID_DEPTH = 54.25 * IN               # front of the hybrid (floor) nodes
ROW_X = {"B": GRID_DEPTH - 14.25 * IN / 2, "M": GRID_DEPTH - 22.75 * IN, "T": GRID_DEPTH - 39.75 * IN}
FIRST_NODE_Y, NODE_STEP_Y = 20.19 * IN, 22.0 * IN
COLUMNS, CUBE_COLUMNS = 9, (1, 4, 7)
GRID_WIDTH = 216.0 * IN               # community wall side: y 0 .. 5.49 m
CONE_POLE_Z = {"M": 34.0 * IN, "T": 46.0 * IN}
CUBE_SHELF_Z = {"M": 20.5 * IN, "T": 32.5 * IN}
CONE_H, CONE_BASE = 12.8 * IN, 8.4 * IN
CUBE_SIZE = 9.5 * IN
ROWS = ("B", "M", "T")
ROW_NAMES = {"B": "low", "M": "mid", "T": "high"}

# Charge station, from the blue alliance wall
CS_X = (115.125 * IN, 191.25 * IN)    # ramp bottoms, grid side .. field side
CS_Y = (59.36 * IN, 156.61 * IN)
CS_PLATFORM_X = ((115.125 + 14.0) * IN, (191.25 - 14.0) * IN)   # level part, ramps off
CS_TOP_Z = 9.125 * IN                 # platform height when level
COMMUNITY_X = (132.25 * IN, 193.25 * IN)   # boundary: inner part / past the charge station
COMMUNITY_Y = GRID_WIDTH
LOADING_X = (132.25 * IN, 264.25 * IN)     # from the far wall
LOADING_MID_Y = WIDTH - 50.5 * IN

POINTS_AUTO = {"B": 3, "M": 4, "T": 6}
POINTS_TELEOP = {"B": 2, "M": 3, "T": 5}
LINK_POINTS = 5
MOBILITY_POINTS, PARK_POINTS = 3, 2
DOCK_POINTS = {"auto": (8, 12), "endgame": (6, 10)}   # (docked, engaged)


def to_field(alliance: str, x: float) -> float:
    """Distance from the alliance's own wall -> field x."""
    return x if alliance == "blue" else LENGTH - x


def from_wall(alliance: str, x: float) -> float:
    return x if alliance == "blue" else LENGTH - x


ROBOT_HALF_M = 0.38                   # centre to bumper edge, at its smallest
SLIP_M = 0.75                         # further in than this is no small error


def drivable(x: float, y: float):
    """The nearest place a robot's centre can be, or None when (x, y) is too far
    inside a grid or outside the field to be a small error. The main camera is
    about 0.4 m off, so robots pressed against a grid can come out inside it."""
    r, gx, gy = ROBOT_HALF_M, GRID_DEPTH + ROBOT_HALF_M, GRID_WIDTH + ROBOT_HALF_M
    nx, ny = min(max(x, r), LENGTH - r), min(max(y, r), WIDTH - r)
    wall = min(nx, LENGTH - nx)
    if wall < gx and ny < gy:            # inside a grid: out by the nearer side
        if gx - wall <= gy - ny:
            nx = gx if nx < LENGTH / 2 else LENGTH - gx
        else:
            ny = gy
    return (nx, ny) if float(np.hypot(nx - x, ny - y)) <= SLIP_M else None


def node_y(col: int) -> float:
    return FIRST_NODE_Y + NODE_STEP_Y * col


def allowed(row: str, col: int) -> tuple:
    """Piece types that can score on a node."""
    if row == "B":
        return ("cone", "cube")
    return ("cube",) if col in CUBE_COLUMNS else ("cone",)


def node_xyz(alliance: str, row: str, col: int, piece: str) -> np.ndarray:
    """Centre of a scored ``piece`` on a node."""
    x, y = to_field(alliance, ROW_X[row]), node_y(col)
    if row == "B":
        z = CONE_H / 2 if piece == "cone" else CUBE_SIZE / 2
    elif piece == "cone":                # the pole goes up inside, to the tip
        z = CONE_POLE_Z[row] - CONE_H / 2
    else:
        z = CUBE_SHELF_Z[row] + CUBE_SIZE / 2
    return np.array([x, y, z])


def charge_station(alliance: str) -> dict:
    """Footprint corners (4, 2) and the level platform's (4, 2)."""
    def rect(xs):
        a, b = sorted(to_field(alliance, x) for x in xs)
        return np.array([[a, CS_Y[0]], [b, CS_Y[0]], [b, CS_Y[1]], [a, CS_Y[1]]])
    return {"footprint": rect(CS_X), "platform": rect(CS_PLATFORM_X)}


def tag_corners(tag_id: int, centre) -> np.ndarray:
    """(4, 3) corners of a grid tag in the order pupil_apriltags returns them
    (bottom-left, bottom-right, top-right, top-left as seen from the field)."""
    s, (x, y, z) = TAG_SIZE_M / 2, centre
    left = s if tag_id in (1, 2, 3, 4) else -s     # red-wall tags face -x: image left is +y
    return np.array([[x, y + left, z - s], [x, y - left, z - s],
                     [x, y - left, z + s], [x, y + left, z + s]])


def _seg(*pts) -> list:
    return [list(map(float, a)) + list(map(float, b)) for a, b in zip(pts, pts[1:])]


@functools.lru_cache(maxsize=1)
def wireframe() -> dict:
    """{group: [[x0, y0, z0, x1, y1, z1], ...]} for the overlay and the map."""
    g: dict = {"red": [], "blue": [], "black": [], "white": [], "other": []}
    for al in ("blue", "red"):
        X = functools.partial(to_field, al)
        cs = charge_station(al)
        for z, key in ((0.0, "footprint"), (CS_TOP_Z, "platform")):
            c = [(*p, z) for p in cs[key]]
            g[al] += _seg(*c, c[0])
        g[al] += [list((*a, 0.0)) + list((*b, CS_TOP_Z))
                  for a, b in zip(cs["footprint"], cs["platform"])]
        inner, outer = COMMUNITY_X
        mid = CS_Y[1] + 0.05
        g[al] += _seg((X(outer), 0, 0), (X(outer), mid, 0), (X(inner), mid, 0),
                      (X(inner), COMMUNITY_Y, 0), (X(GRID_DEPTH), COMMUNITY_Y, 0))
        far = functools.partial(to_field, "red" if al == "blue" else "blue")
        g[al] += _seg((far(LOADING_X[1]), WIDTH, 0), (far(LOADING_X[1]), LOADING_MID_Y, 0),
                      (far(LOADING_X[0]), LOADING_MID_Y, 0), (far(LOADING_X[0]), COMMUNITY_Y, 0))
        g["black"] += _seg((X(GRID_DEPTH), 0, 0), (X(GRID_DEPTH), GRID_WIDTH, 0))
        for c in range(COLUMNS):
            y = node_y(c)
            if c:
                g["black"] += _seg((X(GRID_DEPTH), y - NODE_STEP_Y / 2, 0), (X(0), y - NODE_STEP_Y / 2, 0))
            for r in ("M", "T"):
                x = X(ROW_X[r])
                if c in CUBE_COLUMNS:
                    z, h = CUBE_SHELF_Z[r], 0.2
                    g["other"] += _seg((x, y - h, z), (x, y + h, z))
                else:
                    g["white"] += _seg((x, y, 0.0), (x, y, CONE_POLE_Z[r]))
    g["white"] += _seg((LENGTH / 2, 0, 0), (LENGTH / 2, WIDTH, 0))
    return g
