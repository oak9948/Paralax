"""Robots in the two corner views: where each one is on the field and which team.

The corner cameras look straight at the grids and the charge stations, so a
robot that scores or balances is large there and its number is usually
readable, while in the main view it is a few pixels of bumper. This pass runs
the same detector and digit reader as the tracker on those views and returns
one row per robot and picture; ``team_at`` then says who was at a spot."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from web.chargedup import field as F
from web.chargedup.nodes import VIEW

HZ = 5.0
# The bumper-only detectors trained on several seasons. On 32 corner pictures of
# 2023 matches they find 65 bumpers; the tracker's own corner model (2026
# robots only) finds 54, only 7 of them blue, and is 9 times slower.
DETECTORS = ("runs/train/frc_bumpers/weights/best.pt",
             "runs/train/frc_bumpers_offpalette_v1/weights/best.pt")
DET_SIZE = 640
CORNER_SIZE = 512                     # the pass over the whole match: 30% faster than 640, as
                                      # many robots named (2023cur, 5 of the worst quals)
BATCH = 16                            # pictures per detector call
BUMPER_CONF = 0.20
SAME_BOX = 0.60                       # of the smaller box inside the larger: one bumper
BUMPER_Z = 0.12                       # middle of a bumper above the carpet
BUMPER_FOOT_Z = 0.05                  # its lower edge
HALF_ROBOT = 0.45                     # near bumper face -> robot centre
MIN_BUMPER_PX = 12
BUMPER_LOOK_M = 0.24                  # height of a detected bumper box, metres at its distance
PLATFORM_MARGIN_M = 0.45              # a robot may hang over the platform's edge
MAIN_MARGIN_M = 0.15                  # the main camera places robots better than that along the field
CLOSE_UP_W, CLOSE_UP_CONF = 960, 0.15
WIDE_TILE, WIDE_CONF = 360, 0.35      # the whole main view in tiles, main-view pixels


@dataclass
class Seen:
    """One robot in one picture."""
    t: float
    cam: str
    alliance: str
    xy: tuple                            # robot centre, field metres
    box: tuple                           # bumper box, view pixels
    conf: float
    probs: dict = field(default_factory=dict)   # team -> reader probability (its alliance)
    read: str = ""
    on_platform: bool = False            # on a charge station (its height fits, not the carpet's)


def ground_point(cal, uv, z: float = BUMPER_Z) -> Optional[np.ndarray]:
    """Field (x, y) of a pixel on the horizontal plane at height ``z``."""
    K, D = np.asarray(cal.K, float), np.asarray(cal.D, float)
    n = cv2.undistortPoints(np.array([[uv]], float), K, D).ravel()
    R = cv2.Rodrigues(np.asarray(cal.rvec, float))[0]
    ray = R.T @ np.array([n[0], n[1], 1.0])
    c = -R.T @ np.asarray(cal.tvec, float).ravel()
    if abs(ray[2]) < 1e-6:
        return None
    k = (z - c[2]) / ray[2]
    return (c + k * ray)[:2] if k > 0 else None


def robot_centre(cal, box, z: float = BUMPER_Z, reach: float = 14.0) -> Optional[tuple]:
    """Centre of the robot whose bumper box is ``box``: the near bumper face's
    middle, pushed half a robot away from the camera. None beyond ``reach``
    metres or off the field."""
    x0, y0, x1, y1 = box
    p = ground_point(cal, ((x0 + x1) / 2, (y0 + y1) / 2), z)
    if p is None:
        return None
    R = cv2.Rodrigues(np.asarray(cal.rvec, float))[0]
    c = (-R.T @ np.asarray(cal.tvec, float).ravel())[:2]
    d = p - c
    r = float(np.linalg.norm(d))
    if r < 0.3 or r > reach:
        return None
    q = p + d / r * HALF_ROBOT
    inside = -0.5 < q[0] < F.LENGTH + 0.5 and -0.8 < q[1] < F.WIDTH + 0.8
    return (float(q[0]), float(q[1])) if inside else None


def _distance(cal, p, z: float) -> float:
    c = (-cv2.Rodrigues(np.asarray(cal.rvec, float))[0].T @ np.asarray(cal.tvec, float)).ravel()
    return float(np.linalg.norm(np.array([p[0], p[1], z]) - c))


def over_platform(xy, margin: float = PLATFORM_MARGIN_M) -> Optional[str]:
    """The alliance whose charge-station platform ``xy`` is on, or None."""
    a, b = F.CS_PLATFORM_X
    for al in ("blue", "red"):
        if a - 0.30 <= F.from_wall(al, xy[0]) <= b + 0.30 \
                and F.CS_Y[0] - margin <= xy[1] <= F.CS_Y[1] + margin:
            return al
    return None


def _carpet_cost(xy) -> float:
    """Extra cost of a carpet position a robot cannot have: inside a charge
    station, inside a grid or through the guardrail. It grows with how deep
    inside, as positions are only good to a few tens of centimetres."""
    deep = max(0.10 - xy[1], xy[1] - (F.WIDTH - 0.10), 0.0)
    for al in ("blue", "red"):
        wall = F.from_wall(al, xy[0])
        deep = max(deep, min(wall - F.CS_X[0], F.CS_X[1] - wall, xy[1] - F.CS_Y[0], F.CS_Y[1] - xy[1]))
        if xy[1] < F.GRID_WIDTH:
            deep = max(deep, 1.15 - wall)
    return 0.35 * min(1.0, deep / 0.25)


def _platform_cost(xy) -> float:
    """Extra cost of a platform position whose centre is off the platform: a
    robot may hang over an edge, but one beside a corner stands on the carpet."""
    a, b = F.CS_PLATFORM_X
    off = min(np.hypot(max(a - w, w - b, 0.0), max(F.CS_Y[0] - xy[1], xy[1] - F.CS_Y[1], 0.0))
              for w in (F.from_wall(al, xy[0]) for al in ("blue", "red")))
    return 0.7 * float(off)


def locate(cal, box) -> Optional[tuple]:
    """(centre, on_platform). The corner cameras are low, so a robot on the
    platform would land metres too far away if it were taken to be on the
    carpet. Carpet and a few platform heights (it tilts, and robots hang off
    it) are tried; the one that gives the bumper its usual size wins."""
    got = []
    for up in (0.0, 0.10, 0.17, F.CS_TOP_Z):
        z = BUMPER_Z + up
        q = robot_centre(cal, box, z)
        if q is None or (up and over_platform(q) is None):
            continue
        face = ground_point(cal, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), z)
        look = (box[3] - box[1]) * _distance(cal, face, z) / float(cal.K[0, 0])
        cost = abs(float(np.log(max(look, 1e-3) / BUMPER_LOOK_M)))
        # a middle height only settles what carpet and level platform cannot
        cost += 0.0 if up in (0.0, F.CS_TOP_Z) else 0.08
        got.append((cost + (_platform_cost(q) if up else _carpet_cost(q)), q, up > 0))
    return min(got)[1:] if got else None


def locate_main(cal, box) -> Optional[tuple]:
    """locate() for the main camera. It is 2.7 m up and looks across the field, so
    the platform's height only moves a robot away from or toward it (y); where the
    robot is along the field (x) hardly changes, and that tells a robot on the
    platform from one parked beside it."""
    x0, _y0, x1, y1 = box                # its lower edge: enlarged boxes vary in height
    box = (x0, y1, x1, y1)
    up = robot_centre(cal, box, BUMPER_FOOT_Z + F.CS_TOP_Z, reach=20.0)
    if up is not None and over_platform(up, MAIN_MARGIN_M) is not None:
        a, b = F.CS_PLATFORM_X
        if any(a - MAIN_MARGIN_M <= F.from_wall(al, up[0]) <= b + MAIN_MARGIN_M for al in ("blue", "red")):
            return up, True
    q = robot_centre(cal, box, BUMPER_FOOT_Z, reach=20.0)
    return (q, False) if q is not None else None


def station_area(cal, alliance: str, size: tuple) -> Optional[tuple]:
    """(x, y, w, h) of a view that holds a charge station and robots on and
    beside it, clamped to the view."""
    c = F.charge_station(alliance)["footprint"]
    lo, hi = c.min(axis=0) - 0.6, c.max(axis=0) + 0.6
    pts = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (0.0, 0.9)]
    uv, ok = cal.project_checked(pts, margin_px=None)
    if ok.sum() < 4:
        return None
    x0, y0 = np.maximum(uv[ok].min(axis=0), 0)
    x1, y1 = np.minimum(uv[ok].max(axis=0), size)
    if x1 - x0 < 60 or y1 - y0 < 30:
        return None
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def merge(bumpers: list) -> list:
    """[(box, colour, conf)] with repeats of one bumper (two models, or a face
    inside the whole bumper) reduced to the largest. Neighbours that only
    overlap a little stay apart: robots touch on the charge station."""
    out: list = []
    for box, colour, conf in sorted(bumpers, key=lambda b: -(b[0][2] - b[0][0]) * (b[0][3] - b[0][1])):
        x0, y0, x1, y1 = box
        area = (x1 - x0) * (y1 - y0)
        for k, (o, c, p) in enumerate(out):
            w = min(x1, o[2]) - max(x0, o[0])
            h = min(y1, o[3]) - max(y0, o[1])
            if c == colour and w > 0 and h > 0 and w * h >= SAME_BOX * area:
                out[k] = (o, c, max(p, conf))
                break
        else:
            out.append((tuple(box), colour, conf))
    return out


def place(seen: list, segments: dict) -> list:
    """``seen`` with field positions; boxes that fit nowhere on the field go.
    ``segments``: {camera: [calibrate.Segment]}."""
    from web.chargedup.calibrate import at as calibration_at
    out = []
    for s in seen:
        at = locate(calibration_at(segments[s.cam], s.t), s.box)
        if at is not None:
            out.append(replace(s, xy=at[0], on_platform=at[1]))
    return out


class CornerPass:
    """Detector + digit reader. ``device``: best available by default."""

    def __init__(self, device: Optional[str] = None):
        from ultralytics import YOLO
        from web.devices import best_device
        from web.students.digit_reader import DigitReader
        self.device = device or best_device()
        root = Path(__file__).resolve().parents[2]
        self.dets = [YOLO(str(root / p)) for p in DETECTORS]
        self.reader = DigitReader(device=self.device)

    def detect(self, view, conf: float = BUMPER_CONF) -> list:
        """[(box, colour, conf)] of the bumpers in a picture."""
        return self.detect_many([view], conf)[0]

    def detect_many(self, views: list, conf: float = BUMPER_CONF, size: int = DET_SIZE) -> list:
        """detect() for several pictures of the same size at once: the same boxes,
        about 1.6 times faster on a Mac than one picture at a time."""
        got = [[] for _ in views]
        for det in self.dets:
            for g, r in zip(got, det(list(views), imgsz=size, conf=conf, device=self.device, verbose=False)):
                for b, k, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    n = str(det.names[int(k)]).lower()
                    if b[3] - b[1] >= MIN_BUMPER_PX and n.startswith(("red", "blue")):
                        g.append((tuple(b), "red" if n.startswith("red") else "blue", float(p)))
        return [merge(g) for g in got]

    def run(self, video, segments: dict, crops: dict, roster: dict, t0: float, t1: float,
            hz: float = HZ, masks: Optional[dict] = None, progress=None) -> list:
        """[Seen] over the match. ``roster``: {"red": [teams], "blue": [teams]}."""
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        every, i, out, crops_in = max(1, int(round(fps / hz))), int(t0 * fps), [], []
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        batch = []                       # (time, {cam: view}) waiting for the detector

        def flush():
            if not batch:
                return
            for cam in VIEW.values():
                hide = (masks or {}).get(cam, ())
                found = self.detect_many([views[cam] for _t, views in batch], size=CORNER_SIZE)
                for (t, views), boxes in zip(batch, found):
                    for box, colour, conf in boxes:
                        u, vv = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                        if any(mx <= u <= mx + mw and my <= vv <= my + mh for mx, my, mw, mh in hide):
                            continue
                        out.append(Seen(t, cam, colour, (np.nan, np.nan), box, conf))
                        crops_in.append(_number_crops(views[cam], box))
            if progress:
                progress(batch[-1][0])
            batch.clear()

        while i <= t1 * fps and cap.grab():
            if i % every == 0:
                ok, f = cap.retrieve()
                if not ok:
                    break
                views = {}
                for cam in VIEW.values():
                    x, y, w, h = crops[cam]
                    views[cam] = f[y:y + h, x:x + w]
                batch.append((round(i / fps, 2), views))
                if len(batch) >= BATCH:
                    flush()
            i += 1
        flush()
        order = sorted(range(len(out)), key=lambda k: (out[k].t, list(VIEW.values()).index(out[k].cam)))
        out[:], crops_in[:] = [out[k] for k in order], [crops_in[k] for k in order]   # as before batching
        cap.release()
        self._read(out, crops_in, roster)
        self._release()
        return place(out, segments)

    def close_ups(self, video, cals: dict, crops: dict, roster: dict, times: list) -> list:
        """The charge stations enlarged, in the corner view and in the main view,
        at ``times``: [Seen], ``xy`` / ``on_platform`` set for both cameras. Call
        it for moments when the robots stand still."""
        cap, out, cuts = cv2.VideoCapture(str(video)), [], []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            if not ok:
                continue
            for al, corner in VIEW.items():
                for cam in (corner, "main"):
                    x, y, w, h = crops[cam]
                    area = station_area(cals[cam], al, (w, h))
                    if area is None:
                        continue
                    ax, ay, aw, ah = area
                    v = f[y + ay:y + ay + ah, x + ax:x + ax + aw]
                    k = CLOSE_UP_W / aw
                    big = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
                    for box, colour, conf in self.detect(big, CLOSE_UP_CONF):
                        if colour != al:
                            continue
                        b = (box[0] / k + ax, box[1] / k + ay, box[2] / k + ax, box[3] / k + ay)
                        out.append(Seen(round(t, 2), cam, al, (np.nan, np.nan), b, conf))
                        cuts.append(_number_crops(big, box))
            self._whole_field(f, crops["main"], cals["main"], round(t, 2), out, cuts)
        cap.release()
        self._read(out, cuts, roster)
        self._release()
        done = []
        for s in out:
            at = locate(cals[s.cam], s.box) if s.cam in cals and s.cam != "main" \
                else locate_main(cals["main"], s.box)
            if at is not None:
                done.append(replace(s, xy=at[0], on_platform=at[1]))
        return done

    def _whole_field(self, frame, crop, cal, t: float, out: list, cuts: list) -> None:
        """Every robot in the main view ("wide" rows), enlarged tile by tile."""
        x, y, w, h = crop
        field = [(a, b, c) for a in (0, F.LENGTH) for b in (0, F.WIDTH) for c in (0.0, 0.6)]
        uv, ok = cal.project_checked(field, margin_px=None)
        x0, y0 = np.maximum(uv[ok].min(axis=0), 0).astype(int)
        x1, y1 = np.minimum(uv[ok].max(axis=0), (w, h)).astype(int)
        k = CLOSE_UP_W / WIDE_TILE
        found = []
        for left in range(x0, max(x0 + 1, x1 - WIDE_TILE // 3), WIDE_TILE * 2 // 3):
            v = frame[y + y0:y + y1, x + left:x + min(left + WIDE_TILE, x1)]
            if v.shape[1] < 60:
                continue
            big = cv2.resize(v, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            for box, colour, conf in self.detect(big, WIDE_CONF):
                edge = (box[0] < 6 and left > x0) or (box[2] > big.shape[1] - 6 and left + WIDE_TILE < x1)
                if not edge:             # cut by the tile: whole in the next one
                    b = (box[0] / k + left, box[1] / k + y0, box[2] / k + left, box[3] / k + y0)
                    found.append((b, colour, conf, _number_crops(big, box)))
        keep = merge([(b, c, p) for b, c, p, _n in found])
        for b, colour, conf in keep:
            out.append(Seen(t, "wide", colour, (np.nan, np.nan), b, conf))
            cuts.append(next(n for bb, c, _p, n in found if tuple(bb) == tuple(b) and c == colour))

    def _release(self) -> None:
        """Give cached GPU memory back: on a Mac it is the system's, and over a few
        matches it pushes everything else into swap."""
        import gc
        from web.devices import empty_cache
        gc.collect()
        empty_cache(self.device)

    def _read(self, seen: list, crops_in: list, roster: dict) -> None:
        flat = [(k, c) for k, cs in enumerate(crops_in) for c in cs]
        for s in range(0, len(flat), 256):
            part = flat[s:s + 256]
            reads = self.reader.read([c for _k, c in part], [roster] * len(part),
                                     [seen[k].alliance for k, _c in part])
            for (k, _c), r in zip(part, reads):
                o = seen[k]
                mine = {str(t): float(r["probs"].get(str(t), 0.0)) for t in roster[o.alliance]}
                tot = sum(mine.values())
                if tot <= 0:
                    continue
                # the reader's probabilities are at temperature 4; squared fits best
                # (web/field/window_looks.py)
                p = {t: (v / tot) ** 2 for t, v in mine.items()}
                z = sum(p.values())
                p = {t: v / z for t, v in p.items()}
                if not o.probs or max(p.values()) > max(o.probs.values()):
                    o.probs, o.read = p, str(r.get("read") or "")


def _number_crops(v: np.ndarray, box) -> list:
    """The bumper, padded the way the digit reader was trained. A robot seen on
    a corner shows its number twice, so wide boxes are also read in halves."""
    h, w = v.shape[:2]
    x0, y0, x1, y1 = box
    parts = [(x0, y0, x1, y1)]
    if (x1 - x0) > 4.2 * (y1 - y0):
        m = (x0 + x1) / 2
        parts += [(x0, y0, m, y1), (m, y0, x1, y1)]
    out = []
    for a, b, c, d in parts:
        px, py = 0.25 * (c - a), 0.25 * (d - b)
        p = v[int(max(0, b - py)):int(min(h, d + py)), int(max(0, a - px)):int(min(w, c + px))]
        if min(p.shape[:2]) >= 6:
            out.append(p.copy())
    return out
