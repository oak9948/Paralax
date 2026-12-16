"""Camera calibration for 2023 events.

The grids' AprilTags (16h5, 6 in) are big enough to decode in the two corner
views, so those solve themselves for every match. The main camera is too far
away to decode any, so it is solved once per event from landmarks clicked on an
empty-field frame: data/field/chargedup/<event>.json. ``install`` writes both
as ordinary calibration versions, which the tracker then uses as they are.
When somebody re-aimed the main camera before a match, ``main_aim`` turns its
calibration by what the two pictures of the field have in common."""
from __future__ import annotations

import functools
import json
import threading
from dataclasses import dataclass, replace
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
MOVED_M = 2.0                         # a corner camera further off than this is a wrong solution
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
    far = MOVED_M if len(tags) > MIN_TAGS else 0.6      # three tags leave no doubt: 2023gal's red camera
    return (new, len(tags)) if new.rms_error < 2.0 and moved < far else (cal, len(tags))     # stood 0.7 m off from qual 73


# ------------------------------------------------------- main camera re-aimed
REAIM_FEATURES = 40                   # picture features that must agree on one turn of the camera
REAIM_PX = 1.0                        # the field moved by less than this: the camera was not touched


def main_picture(event_key: str) -> Path:
    """The empty field the event's main landmarks were clicked on (``calibrate`` keeps it).
    It shows people, so it stays on this computer: web/uploads is not in git."""
    return DATA.parents[2] / "web" / "uploads" / f"chargedup_{event_key}_main_empty.png"


def main_aim(event_key: str, video, cal: CameraCalibration, t0: float, t1: float) -> tuple:
    """(calibration of the main camera for this match, pixels the field moved in the picture
    or None when that could not be told). Somebody re-aims it now and then: 57 px between
    2023gal quals 27 and 53, 21 px in 2023cur qual 24."""
    cam, ref = load_event(event_key)["cameras"]["main"], cv2.imread(str(main_picture(event_key)), cv2.IMREAD_GRAYSCALE)
    if ref is None:
        return cal, None
    now = cv2.cvtColor(empty_field(video, cam["crop"], t0, t1, n=15), cv2.COLOR_BGR2GRAY)
    x, y, w, _h = cam["crop"]
    points = [((u - x, v - y), landmark_xyz(k), 1.0) for k, u, v in cam["landmarks"]]
    return reaim(cal, ref, now, points, [tuple(m) for m in cam["masks"]] + [(0, 0, w, 52)])     # logos, title bar


def _bearings(uv, cal: CameraCalibration) -> np.ndarray:
    """Unit vectors from the camera through the pixels ``uv``."""
    n = cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), cal.K, cal.D).reshape(-1, 2)
    b = np.column_stack([n, np.ones(len(n))])
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def _rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The rotation that takes bearings ``a`` to ``b`` (Kabsch)."""
    u, _s, vt = np.linalg.svd(a.T @ b)
    return vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T


def turned(cal: CameraCalibration, ref: np.ndarray, now: np.ndarray, masks=()) -> tuple:
    """(rotation, zoom, how many picture features agree) between two grey pictures taken
    from one spot. The zoom changes a little too: 1-2% on 2023cur from qual 70."""
    from scipy.optimize import least_squares
    m = np.full(ref.shape[:2], 255, np.uint8)
    for x, y, w, h in masks:
        m[y:y + h, x:x + w] = 0
    sift = cv2.SIFT_create(5000)
    (ka, da), (kb, db) = (sift.detectAndCompute(g, m) for g in (ref, now))
    pairs = [] if da is None or db is None or len(kb) < 2 else [
        q[0] for q in cv2.BFMatcher().knnMatch(da, db, k=2) if len(q) == 2 and q[0].distance < 0.75 * q[1].distance]
    if len(pairs) < REAIM_FEATURES:
        return np.eye(3), 1.0, len(pairs)
    f, rng, best = float(cal.K[0, 0]), np.random.default_rng(0), (0, None, 1.0)
    a = _bearings([ka[p.queryIdx].pt for p in pairs], cal)
    uv = np.array([kb[p.trainIdx].pt for p in pairs], float)
    off = lambda R, z: np.linalg.norm(a @ R.T - _bearings(uv, zoomed(cal, z)), axis=1) * f     # pixels, about
    for z in np.arange(0.95, 1.051, 0.01):
        b = _bearings(uv, zoomed(cal, z))
        for _ in range(250):
            i = rng.choice(len(a), 2, replace=False)
            R = _rotation(a[i], b[i])
            n = int((np.linalg.norm(a @ R.T - b, axis=1) * f < 2.5).sum())
            if n > best[0]:
                best = (n, R, float(z))
    _n, R, z = best
    for _ in range(3):                   # turn and zoom together, on the features that agree
        ok = off(R, z) < 2.5
        g = least_squares(lambda q: ((a[ok] @ cv2.Rodrigues(q[:3])[0].T - _bearings(uv[ok], zoomed(cal, q[3]))) * f).ravel(),
                          np.append(cv2.Rodrigues(R)[0].ravel(), z), loss="soft_l1", x_scale=[0.01, 0.01, 0.01, 0.01])
        R, z = cv2.Rodrigues(g.x[:3])[0], float(g.x[3])
    return R, z, int((off(R, z) < 2.5).sum())


def zoomed(cal: CameraCalibration, z: float) -> CameraCalibration:
    """``cal`` with its focal length times ``z``."""
    return replace(cal, K=np.asarray(cal.K, float) * np.array([[z, 1, 1], [1, z, 1], [1, 1, 1]]))


def reaim(cal: CameraCalibration, ref: np.ndarray, now: np.ndarray, points: list, masks=()) -> tuple:
    """``cal``, solved from ``points`` [(uv in ``ref``, xyz, weight)] on the picture ``ref``, for
    the picture ``now``: turned and zoomed by what the pictures have in common, then solved
    again on the landmarks, each looked for where that puts it. (calibration, px moved or None)"""
    R, z, n = turned(cal, ref, now, masks)
    if n < REAIM_FEATURES:
        return cal, None
    out = zoomed(cal, z)
    uv0 = np.array([p[0] for p in points], float)
    uv = cv2.projectPoints((_bearings(uv0, cal) @ R.T).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), out.K, out.D)[0].reshape(-1, 2)
    moved = round(float(np.median(np.linalg.norm(uv - uv0, axis=1))), 1)
    if moved < REAIM_PX:
        return cal, moved
    rvec, tvec = cv2.Rodrigues(R @ cv2.Rodrigues(np.asarray(cal.rvec, float))[0])[0], R @ np.asarray(cal.tvec, float).reshape(3)
    found = [(spot, xyz, w) for p0, p1, (_uv, xyz, w) in zip(uv0, uv, points)
             if (spot := _same_spot(ref, p0, now, p1)) is not None]
    if len(found) >= 8:
        lens = dict(f=out.K[0, 0], cx=out.K[0, 2], cy=out.K[1, 2], k1=out.D[0], k2=out.D[1])
        new = solve(found, lens, (rvec, tvec), cal.image_size, fit_lens=False, main=True)
        if new.rms_error < 3.0 and np.linalg.norm(camera_xyz(new) - camera_xyz(cal)) < 0.5:
            return new, moved
    return replace(out, rvec=np.asarray(rvec).reshape(3, 1), tvec=np.asarray(tvec).reshape(3, 1)), moved


def _same_spot(ref: np.ndarray, p0, now: np.ndarray, p1, half: int = 12, search: int = 6):
    """Where the patch of ``ref`` around ``p0`` is in ``now``, close to ``p1`` (part of a pixel), or None."""
    (a0, b0), (a1, b1) = (np.round(p).astype(int) for p in (p0, p1))
    k = half + search
    t, g = ref[b0 - half:b0 + half + 1, a0 - half:a0 + half + 1], now[b1 - k:b1 + k + 1, a1 - k:a1 + k + 1]
    if min(a0, b0) < half or min(a1, b1) < k or t.shape != (2 * half + 1,) * 2 or g.shape != (2 * k + 1,) * 2:
        return None
    r = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
    _lo, q, _at, (i, j) = cv2.minMaxLoc(r)
    if q < 0.6 or not (0 < i < 2 * search and 0 < j < 2 * search):
        return None
    part = lambda lo, mid, hi: (hi - lo) / (2 * (2 * mid - lo - hi) + 1e-9)
    return (a1 + i - search + part(r[j, i - 1], q, r[j, i + 1]) + p0[0] - a0,
            b1 + j - search + part(r[j - 1, i], q, r[j + 1, i]) + p0[1] - b0)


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
    if Path(video).stem.endswith(f"_{ev.get('landmarks_from')}"):      # the picture main_aim() compares with
        main_picture(event_key).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(main_picture(event_key)), empty_field(video, ev["cameras"]["main"]["crop"]))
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
