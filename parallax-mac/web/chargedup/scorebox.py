"""Read the 2023 broadcast score box: clock, both scores, links and the
charge-station and co-op icons, over a whole match.

The box is found by its colours (a solid blue panel and a solid red panel of
the same width, one above the other), so its place on the screen can differ
between events. Only crops that changed are read again."""
from __future__ import annotations

import functools
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DIGITS_PNG = Path(__file__).resolve().parents[2] / "data" / "field" / "chargedup" / "scorebox_digits.png"
DIGIT_MIN = 0.85                      # similarity to the nearest font digit
STEP_S = 0.5
CHANGE_TOL = 6.0                      # mean grey difference that means "the crop changed"
# Regions of the box, as fractions of one alliance panel (w, h)
SCORE = (0.02, 0.22, 0.33, 0.98)
LINKS = (0.66, 0.60, 0.92, 0.95)
CHARGE_ICON = (0.83, 0.20, 1.00, 0.55)
COOP_ICON = (0.68, 0.20, 0.83, 0.55)


@dataclass
class Box:
    """Panels in frame pixels: (x, y, w, h)."""
    blue: tuple
    red: tuple
    clock: tuple


def _panel(mask: np.ndarray) -> Optional[tuple]:
    n, _l, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    best = None
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 180 <= w <= 800 and 60 <= h <= 260 and a > 0.35 * w * h and 2 <= w / h <= 5:
            if best is None or a > best[4]:
                best = (int(x), int(y), int(w), int(h), int(a))
    return best[:4] if best else None


def find_box(frames: list) -> Optional[Box]:
    """The score box from a few frames spread over the match."""
    med = np.median(np.stack(frames), axis=0).astype(np.uint8)
    still = np.max(np.stack([cv2.absdiff(f, med).max(axis=2) for f in frames]), axis=0) < 40
    hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    vivid = (s > 170) & (v > 60) & still
    k = np.ones((5, 5), np.uint8)
    close = lambda m: cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k)
    blue = _panel(close(vivid & (h > 95) & (h < 115)))
    red = _panel(close(vivid & ((h < 6) | (h > 172))))
    if not blue or not red or abs(blue[0] - red[0]) > 25 or abs(blue[2] - red[2]) > 40:
        return None
    top = min(blue, red, key=lambda p: p[1])
    x, y, w, hh = top
    return Box(blue=blue, red=red, clock=(int(x + 0.80 * w), int(y - 0.62 * hh), int(0.20 * w), int(0.52 * hh)))


def _crop(frame, rect):
    x, y, w, h = rect
    return frame[max(0, y):y + h, max(0, x):x + w]


def _part(panel, f):
    x, y, w, h = panel
    return (int(x + f[0] * w), int(y + f[1] * h), int((f[2] - f[0]) * w), int((f[3] - f[1]) * h))


def _prep(crop: np.ndarray, dark_text: bool = False) -> np.ndarray:
    """A crop as tesseract reads it best: black text on white, x3, with a margin."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if not dark_text:                    # white digits on a coloured panel
        sat = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 1], (g.shape[1], g.shape[0]),
                         interpolation=cv2.INTER_CUBIC)
        g = np.where((g > 150) & (sat < 110), 0, 255).astype(np.uint8)
    else:
        g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.copyMakeBorder(g, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)


def _allowed(slash: bool) -> str:
    return "0123456789" + ("/:" if slash else ":")


def read_number(crop: np.ndarray, dark_text: bool = False, slash: bool = False) -> Optional[str]:
    import pytesseract
    txt = pytesseract.image_to_string(
        _prep(crop, dark_text), config="--psm 7 -c tessedit_char_whitelist=" + _allowed(slash))
    return txt.strip().replace(" ", "") or None


def read_many(items: list, workers: int = 8) -> list:
    """read_number() for many crops: [(_prep(crop), slash)] -> [text or None].
    Each is still read alone (tesseract reads a page of them differently), but
    several at a time: most of a read is starting tesseract (~60 ms), and the
    cores are idle while the score box is read."""
    from concurrent.futures import ThreadPoolExecutor
    import pytesseract

    def one(item):
        img, slash = item
        txt = pytesseract.image_to_string(img, config="--psm 7 -c tessedit_char_whitelist=" + _allowed(slash))
        return txt.strip().replace(" ", "") or None

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def _ink(crop: np.ndarray, dark_text: bool = False) -> np.ndarray:
    """White text on a coloured panel (or dark text on white) as a 0/1 mask, x3."""
    c = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    if dark_text:
        return (g < 110).astype(np.uint8)
    return ((g > 150) & (cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1] < 110)).astype(np.uint8)


def glyphs(crop: np.ndarray) -> list:
    """The digits of a score crop, left to right, each scaled to 24 x 32."""
    m = _ink(crop)
    n, lab, st, _c = cv2.connectedComponentsWithStats(m)
    H = m.shape[0]
    got = [(st[i][0], i) for i in range(1, n)
           if 0.25 * H <= st[i][3] <= 0.9 * H and st[i][2] < 0.9 * st[i][3] + 4 and st[i][4] > 60]
    if not got:
        return []
    tall = max(st[i][3] for _x, i in got)
    out = []
    for _x, i in sorted(got):
        x, y, w, h, _a = st[i]
        if h < 0.8 * tall:
            continue
        g = (lab[y:y + h, x:x + w] == i).astype(np.float32)
        k = 32.0 / h                     # keep the shape: "1" is narrow
        g = cv2.resize(g, (max(1, min(24, int(round(w * k)))), 32), interpolation=cv2.INTER_AREA)
        pad = np.zeros((32, 24), np.float32)
        x0 = (24 - g.shape[1]) // 2
        pad[:, x0:x0 + g.shape[1]] = g
        out.append(pad)
    return out


@functools.lru_cache(maxsize=1)
def _digits() -> np.ndarray:
    """(10, 32 * 24) unit vectors: the score font's 0-9 (DIGITS_PNG)."""
    t = cv2.imread(str(DIGITS_PNG), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    v = np.stack([t[:, 24 * d:24 * (d + 1)].ravel() for d in range(10)])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def read_score(crop: np.ndarray) -> Optional[int]:
    """The number in a score crop; None when a shape is not one of the font's."""
    out = ""
    for g in glyphs(crop):
        c = _digits() @ (g.ravel() / (np.linalg.norm(g) + 1e-9))
        if c.max() < DIGIT_MIN:
            return None
        out += str(int(c.argmax()))
    return int(out) if 0 < len(out) <= 3 else None


def _lit(crop: np.ndarray) -> float:
    """How bright an icon's disc is against the panel (0..1): the icons turn from
    dim to solid white when the bonus is reached."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(float)
    return float((g > 170).mean())


@dataclass
class Reading:
    t: float                            # video seconds
    clock: Optional[int] = None         # seconds shown
    blue: Optional[int] = None
    red: Optional[int] = None
    blue_links: Optional[int] = None
    red_links: Optional[int] = None
    blue_charge: float = 0.0
    red_charge: float = 0.0


def read_match(video, t0: float = 0.0, t1: Optional[float] = None, step: float = STEP_S,
               batch: bool = True) -> dict:
    """{"box": ..., "readings": [Reading]} over the video, or box None. ``batch``:
    the clock and links read all at once at the end (read_many)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps
    t1 = dur if t1 is None else min(t1, dur)
    picks = []
    for t in np.linspace(t0 + 0.25 * (t1 - t0), t0 + 0.75 * (t1 - t0), 9):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if ok:
            picks.append(f)
    box = find_box(picks) if picks else None
    if box is None:
        cap.release()
        return {"box": None, "readings": []}
    spots = {"clock": (box.clock, True, False)}
    for al in ("blue", "red"):
        p = getattr(box, al)
        spots[al] = (_part(p, SCORE), False, False)
        spots[f"{al}_links"] = (_part(p, LINKS), False, True)
    last: dict = {}
    pending: list = []
    out, every, i = [], max(1, int(round(step * fps))), int(t0 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    while i <= t1 * fps:
        if not cap.grab():
            break
        if i % every == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            r = Reading(t=round(i / fps, 3))
            for k, (rect, dark, slash) in spots.items():
                c = _crop(f, rect)
                g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
                old = last.get(k)
                if old is None or np.abs(g - old[0]).mean() > CHANGE_TOL / 3 and \
                        np.percentile(np.abs(g - old[0]), 98) > 40:
                    if k in ("blue", "red"):
                        old = (g, read_score(c))
                    elif batch:          # read later, all at once
                        pending.append((_prep(c, dark), slash))
                        old = (g, _Later(len(pending) - 1))
                    else:
                        old = (g, _parse(read_number(c, dark, slash), k))
                    last[k] = old
                setattr(r, k, old[1])
            for al in ("blue", "red"):
                setattr(r, f"{al}_charge", _lit(_crop(f, _part(getattr(box, al), CHARGE_ICON))))
            out.append(r)
        i += 1
    cap.release()
    if pending:
        texts = read_many(pending)
        for r in out:
            for k in spots:
                v = getattr(r, k)
                if isinstance(v, _Later):
                    setattr(r, k, _parse(texts[v.i], k))
    return {"box": asdict(box), "readings": clean(out)}


@dataclass(frozen=True)
class _Later:
    """A crop waiting in read_match's batch."""
    i: int


def _parse(txt: Optional[str], key: str) -> Optional[int]:
    if not txt:
        return None
    if key.endswith("links"):
        txt = txt.split("/")[0]
    elif key == "clock" and ":" in txt:
        m, _, s = txt.partition(":")
        return int(m or 0) * 60 + int(s) if s.isdigit() and (m.isdigit() or not m) else None
    return int(txt) if txt.isdigit() else None


def clean(rows: list) -> list:
    """Drop misreads: a score never falls by more than a correction and never
    jumps by more than one refresh can add."""
    for k, jump in (("blue", 45), ("red", 45), ("blue_links", 3), ("red_links", 3)):
        vals = [getattr(r, k) for r in rows]
        good, prev = [], None
        for i, v in enumerate(vals):
            ahead = [w for w in vals[i:i + 4] if w is not None]
            steady = v is not None and ahead.count(v) >= min(2, len(ahead))
            if v is not None and steady and (prev is None or -12 <= v - prev <= jump):
                prev = v
            good.append(prev)
        for r, v in zip(rows, good):
            setattr(r, k, v)
    return rows


def steps(rows: list, alliance: str) -> list:
    """[(video s, points added, score after)] each time a score changes."""
    out, prev = [], None
    for r in rows:
        v = getattr(r, alliance)
        if v is None:
            continue
        if prev is not None and v != prev:
            out.append((r.t, v - prev, v))
        prev = v
    return out


def match_seconds(clock: dict, t: float) -> float:
    """Seconds since the match started at video second ``t``. ``clock``: match.match_clock();
    the stretches missing from the video (``cuts``) count too."""
    return t - clock["start"] + sum(c["lost"] for c in clock.get("cuts") or () if c["t"] <= t)


def video_second(clock: dict, left: float) -> float:
    """The video second when ``left`` seconds of the match remain; where the video
    skips, if it skips over that moment."""
    t = clock["end"] - left
    for c in sorted(clock.get("cuts") or (), key=lambda c: -c["t"]):
        if t >= c["t"]:
            break
        t = min(t + c["lost"], c["t"])
    return t
