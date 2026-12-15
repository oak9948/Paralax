"""Camera calibration for 2023 events.

The grids' AprilTags (16h5, 6 in) are big enough to decode in the two corner
views, so those solve themselves for every match. The main camera is too far
away to decode any, so it is solved once per event from landmarks clicked on an
empty-field frame: data/field/chargedup/<event>.json. ``install`` writes both
as ordinary calibration versions, which the tracker then uses as they are."""
from __future__ import annotations

import functools
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from web.chargedup import field as F
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel

LAYOUT = "2023-chargedup"
DATA = Path(__file__).resolve().parents[2] / "data" / "field" / "chargedup"
BAND_TOP_Z = {"M": 26.125 * F.IN, "T": 45.875 * F.IN}    # white bands on the cone poles
TAG_SCALE = 3                         # the tags are ~20 px: upsample before decoding
TAG_MIN_MARGIN = 40.0
MIN_TAGS = 2
MOVE_PX, MOVE_LOOKS = 3.0, 3          # the cameras sway by a pixel or two


def event_file(event_key: str) -> Path:
    return DATA / f"{event_key}.json"


def load_event(event_key: str) -> dict:
    p = event_file(event_key)
    if not p.is_file():
        raise FileNotFoundError(f"no 2023 landmarks for {event_key}: add {p} "
                                f"(see docs/CHARGED-UP-2023.md)")
    return json.loads(p.read_text())


@functools.lru_cache(maxsize=1)
def _tags() -> dict:
    return FieldModel.load(LAYOUT).tags


def landmark_xyz(name: str) -> np.ndarray:
    """Field position of a named landmark:
    ``tag:<id>`` (centre) | ``pole:<alliance>:<M|T>:<column>`` (top of the white
    band) | ``cs:<alliance>:<field|grid>:<near|far>`` (charge-station corner on the
    carpet) | ``mid:<near|far>`` (centre line at the guardrail) |
    ``loading:<alliance>`` (loading-zone line at the near guardrail)."""
    kind, *a = name.split(":")
    if kind == "tag":
        return np.asarray(_tags()[int(a[0])]["t"], float)
    if kind == "pole":
        return np.array([F.to_field(a[0], F.ROW_X[a[1]]), F.node_y(int(a[2])), BAND_TOP_Z[a[1]]])
    if kind == "cs":
        return np.array([F.to_field(a[0], F.CS_X[1 if a[1] == "field" else 0]),
                         F.CS_Y[1 if a[2] == "near" else 0], 0.0])
    if kind == "mid":
        return np.array([F.LENGTH / 2, F.WIDTH if a[0] == "near" else 0.0, 0.0])
    if kind == "loading":                    # an alliance's loading zone is at the far end
        return np.array([F.to_field("red" if a[0] == "blue" else "blue", F.LOADING_X[1]), F.WIDTH, 0.0])
    raise ValueError(f"unknown landmark {name!r}")


_DETECTING = threading.Lock()           # the apriltag library crashes when two threads detect at once,
                                       # even with a detector each


@functools.lru_cache(maxsize=1)
def _detector():
    import pupil_apriltags
    # 4 threads inside: the same tags, 2.5 times faster (43 -> 18 ms a picture)
    return pupil_apriltags.Detector(families=F.TAG_FAMILY, quad_decimate=1.0, quad_sigma=0.4, nthreads=4)


def decode_tags(view_bgr: np.ndarray) -> dict:
    """{tag id: (4, 2) corners} decoded in one camera view (view pixels)."""
    g = view_bgr if view_bgr.ndim == 2 else cv2.cvtColor(view_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=TAG_SCALE, fy=TAG_SCALE, interpolation=cv2.INTER_CUBIC)
    best: dict = {}
    with _DETECTING:
        found = _detector().detect(np.ascontiguousarray(g))
    for d in found:
        if d.hamming == 0 and d.decision_margin >= TAG_MIN_MARGIN and d.tag_id in _tags():
            if d.tag_id not in best or d.decision_margin > best[d.tag_id][0]:
                best[d.tag_id] = (d.decision_margin, np.asarray(d.corners) / TAG_SCALE)
    return {i: c for i, (_m, c) in best.items()}


def empty_field(video, crop, t0: float = 3.0, t1: float = 165.0, n: int = 36) -> np.ndarray:
    """Median picture of a view: robots and people disappear, the field stays."""
    x, y, w, h = crop
    cap, rows = cv2.VideoCapture(str(video)), []
    try:
        for t in np.linspace(t0, t1, n):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            if ok:
                rows.append(f[y:y + h, x:x + w])
    finally:
        cap.release()
    if not rows:
        raise OSError(f"cannot read {video}")
    return np.median(np.stack(rows), axis=0).astype(np.uint8)


def _look_at(at, look) -> tuple:
    at, look = np.asarray(at, float), np.asarray(look, float)
    z = (look - at) / np.linalg.norm(look - at)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return cv2.Rodrigues(R)[0].ravel(), -R @ at


def solve(points: list, lens: dict, pose: tuple, size: tuple, fit_lens: bool = True,
          main: bool = False) -> CameraCalibration:
    """Pose (and lens) from ``points``: [(uv, xyz, weight)]. The lens is held near
    ``lens``, or fixed to it. ``pose``: (rvec, tvec) to start from."""
    from scipy.optimize import least_squares
    U = np.array([p[0] for p in points], float)
    O = np.array([p[1] for p in points], float).reshape(-1, 1, 3)
    W = np.array([p[2] for p in points], float)[:, None]
    L0 = np.array([lens[k] for k in ("f", "cx", "cy", "k1", "k2")], float)
    sd = np.array([150.0, 100.0 if main else 40.0, 150.0 if main else 60.0, 0.2, 0.1])

    def unpack(p):
        f, cx, cy, k1, k2 = p[6:] if fit_lens else L0
        return (np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), np.array([k1, k2, 0, 0, 0]),
                p[:3], p[3:6])

    def project(p):
        K, D, r, t = unpack(p)
        return cv2.projectPoints(O, r, t, K, D)[0].reshape(-1, 2)

    def residual(p):
        e = ((project(p) - U) * W).ravel()
        return np.concatenate([e, (p[6:] - L0) / sd]) if fit_lens else e

    p0 = np.concatenate([np.ravel(pose[0]), np.ravel(pose[1])] + ([L0] if fit_lens else []))
    scale = np.array([.1, .1, .1, 1, 1, 1] + ([100, 50, 50, .1, .1] if fit_lens else []))
    s = least_squares(residual, p0, loss="soft_l1", f_scale=2.0, x_scale=scale, max_nfev=600)
    K, D, r, t = unpack(s.x)
    err = np.linalg.norm(project(s.x) - U, axis=1)
    return CameraCalibration(K=K, D=D, rvec=r.reshape(3, 1), tvec=t.reshape(3, 1), image_size=size,
                             field_season=LAYOUT, mode="pinhole",
                             rms_error=float(np.sqrt(np.median(err ** 2))))


def tag_points(tags: dict, weight: float = 1.0) -> list:
    return [(uv, xyz, weight) for i, c in tags.items()
            for uv, xyz in zip(c, F.tag_corners(i, _tags()[i]["t"]))]


def solve_event(event_key: str, video) -> dict:
    """{camera: CameraCalibration} for an event from its landmark file and one
    match video (the tags)."""
    ev, out = load_event(event_key), {}
    for name, cam in ev["cameras"].items():
        x, y, w, h = cam["crop"]
        pts = [((u - x, v - y), landmark_xyz(k), 1.0 if name == "main" else 0.5)
               for k, u, v in cam["landmarks"]]
        if name != "main":
            tags = decode_tags(empty_field(video, cam["crop"]))
            if len(tags) < MIN_TAGS:
                raise RuntimeError(f"{name}: only {len(tags)} grid tags decoded")
            pts += tag_points(tags)
        out[name] = solve(pts, cam["lens"], _look_at(cam["seed"]["at"], cam["seed"]["look"]),
                          (w, h), main=name == "main")
    return out


@dataclass
class Segment:
    """A stretch of the match during which a corner camera stood still."""
    t0: float
    t1: float
    cal: CameraCalibration
    tags: int                            # grid tags it was re-posed on


def split_moves(times: list, tags: list) -> list:
    """[(first, last)] sample index ranges between camera moves. ``tags``: per
    sample {id: (4, 2)}. A move is every tag shifting by more than MOVE_PX for
    MOVE_LOOKS samples in a row."""
    spans, start, ref, off = [], 0, {}, []
    for i, seen in enumerate(tags):
        centre = {k: c.mean(axis=0) for k, c in seen.items()}
        both = [np.linalg.norm(centre[k] - np.median(ref[k], axis=0)) for k in centre if k in ref]
        if both and np.median(both) > MOVE_PX:
            off.append(i)
            if len(off) < MOVE_LOOKS:
                continue
            spans.append((start, off[0] - 1))
            start, ref = off[0], {}
            for j in off:
                for k, c in tags[j].items():
                    ref.setdefault(k, []).append(c.mean(axis=0))
            off = []
            continue
        if both:
            off = []
        for k, c in centre.items():
            ref.setdefault(k, []).append(c)
    spans.append((start, len(tags) - 1))
    return [(a, b) for a, b in spans if b >= a]


def follow(video, crop, base: CameraCalibration, t0: float, t1: float, step: float = 1.5) -> list:
    """[Segment] covering t0..t1: ``base`` re-posed on the tags of each stretch
    between camera moves. Robots hide tags for a while, so every sample counts."""
    x, y, w, h = crop
    times, tags = [], []
    cap = cv2.VideoCapture(str(video))
    try:
        for t in np.arange(t0, t1, step):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            if ok:
                times.append(float(t))
                tags.append(decode_tags(f[y:y + h, x:x + w]))
    finally:
        cap.release()
    if not times:
        return [Segment(t0, t1, base, 0)]
    out, last = [], base
    spans = split_moves(times, tags)
    for a, b in spans:
        got: dict = {}
        for seen in tags[a:b + 1]:
            for k, c in seen.items():
                got.setdefault(k, []).append(c)
        med = {k: np.median(np.stack(c), axis=0) for k, c in got.items() if len(c) >= 2}
        last, n = repose(last, med)
        out.append(Segment(t0 if a == 0 else (times[a - 1] + times[a]) / 2,
                           t1 if b == len(times) - 1 else (times[b] + times[b + 1]) / 2, last, n))
    return out


def repose(cal: CameraCalibration, tags: dict) -> tuple:
    """(calibration, tags used): ``cal`` re-posed on {id: (4, 2) corners}. The
    corner cameras hang on the guardrail and get knocked. Unchanged with fewer
    than MIN_TAGS tags or an implausible move."""
    if len(tags) < MIN_TAGS:
        return cal, len(tags)
    lens = dict(f=cal.K[0, 0], cx=cal.K[0, 2], cy=cal.K[1, 2], k1=cal.D[0], k2=cal.D[1])
    new = solve(tag_points(tags), lens, (cal.rvec, cal.tvec), cal.image_size, fit_lens=False)
    moved = float(np.linalg.norm(camera_xyz(new) - camera_xyz(cal)))
    return (new, len(tags)) if new.rms_error < 2.0 and moved < 0.6 else (cal, len(tags))


def at(segments: list, t: float) -> CameraCalibration:
    return next((s.cal for s in segments if s.t0 <= t < s.t1), segments[-1].cal)


def camera_xyz(cal: CameraCalibration) -> np.ndarray:
    R = cv2.Rodrigues(np.asarray(cal.rvec, float))[0]
    return (-R.T @ np.asarray(cal.tvec, float)).ravel()


def install(event_key: str, video, cals: Optional[dict] = None) -> dict:
    """Solve an event and store its layout and calibrations where the tracker
    looks for them (web/uploads). Returns {camera: version id}."""
    from web.field import composite_layout, store
    ev = load_event(event_key)
    cals = cals or solve_event(event_key, video)
    composite_layout.save_event_layout(event_key, ev, status="confirmed", source="chargedup")
    return {n: store.save_version(event_key, n, c, label="2023 landmarks + tags",
                                  source={"method": "chargedup"}) for n, c in cals.items()}


def draw(view_bgr: np.ndarray, cal: CameraCalibration) -> np.ndarray:
    """The 2023 field drawn over a view, to check a calibration by eye."""
    out = view_bgr.copy()
    colours = {"red": (60, 60, 255), "blue": (255, 140, 60), "black": (0, 255, 255),
               "white": (255, 255, 255), "other": (0, 200, 0)}
    for g, segs in F.wireframe().items():
        for s in segs:
            uv, ok = cal.project_checked(np.linspace(s[:3], s[3:], 24), margin_px=None)
            for a, b, ka, kb in zip(uv, uv[1:], ok, ok[1:]):
                if ka and kb:
                    cv2.line(out, tuple(int(v) for v in a), tuple(int(v) for v in b),
                             colours[g], 1, cv2.LINE_AA)
    return out
