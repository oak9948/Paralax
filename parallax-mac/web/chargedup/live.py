"""A live stream (or a long recording) -> when each match starts, and a clip of
every match, cut while the stream is still being recorded.

The stream is copied, never re-encoded, into short segments on disk (ffmpeg's
segment muxer). Each finished segment is looked at twice a second: the score
box's clock (web/chargedup/scorebox.py) shows when a match runs (15..0 in auto,
then 135..0 in teleop) and the strip above it names the match ("Qualification
88 of 130"). Once the final buzzer is a few seconds behind, the segments around
the match are joined into one clip, again without re-encoding, so the whole
thing costs little more than reading the stream: no model runs here.

    .venv/bin/python scripts/chargedup.py live 2023cur https://www.youtube.com/watch?v=...
    .venv/bin/python scripts/chargedup.py live 2023cur day1.mp4 --realtime   # a recording, played as if live

Clips land in data/live/<event>/clips/<match key>.mp4 (data/live is not in git:
broadcast pictures show people), events in events.jsonl, the state in status.json.
"""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

AUTO_S, TELEOP_S = 15.0, 135.0
PAUSE_S = 3.3                 # end of auto -> teleop's first second (Curie: 3.1-3.5 s)
STEP_S = 0.5                  # looks at the clock: twice a second
AGREE_S = 1.2                 # readings of one running clock agree on its zero within this
NEED = 3                      # readings, of at least two values, that make a running clock
WINDOW_S = 4.0                # ... within this long
CONFIRM_S = 10.0              # after auto, teleop's clock must show within this: else it was
                              # the last 15 s of a match, not a start
PRE_S, POST_S = 10.0, 15.0    # clip: before the start, after the final buzzer
SEGMENT_S = 4.0
KEEP_S = 600.0                # recorded stream kept that no match needs, seconds
GIVE_UP_S = 900.0             # a live address that stays down this long: the broadcast is over
FIND_EVERY_S = 10.0           # looking for the score box (a median of 1080p frames) costs ~1 s
POOL_EVERY_S = 2.0            # frames for that, this far apart ...
POOL = 9                      # ... this many
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
REPO = Path(__file__).resolve().parents[2]

LEVELS = (("qualification", "qm{n}"), ("qual", "qm{n}"), ("practice", "pm{n}"),
          ("playoff", "sf{n}m1"), ("semifinal", "sf{n}m1"), ("match", "sf{n}m1"),
          ("final", "f1m{n}"), ("tiebreaker", "f1m{n}"))


# --- when matches start and end: the clock's readings in, events out --------------

def zero_of(readings, lo: int, hi: int, total: float) -> Optional[float]:
    """When a clock counting down from ``total`` showed ``total``, if the readings
    in [lo, hi] agree on it: NEED or more of them, at least two different values.
    Same estimate as web/chargedup/match.py match_clock(), so a clip's own score
    agrees with the stream's."""
    pts = [(t, c) for t, c in readings if lo <= c <= hi]
    if len(pts) < NEED or len({c for _t, c in pts}) < 2:
        return None
    zero = np.array([t - (total - c) for t, c in pts])
    med = float(np.median(zero))
    good = zero[np.abs(zero - med) <= AGREE_S]
    return float(np.median(good)) if len(good) >= NEED else None


@dataclass
class LiveMatch:
    start: float                          # stream seconds
    teleop: Optional[float] = None
    late: bool = False                    # auto was missed: start estimated from teleop
    confirmed: bool = False               # teleop seen: a match, not the end of one
    labels: Counter = field(default_factory=Counter)
    seen_at: float = 0.0                  # stream seconds when the start was noticed
    teles: list = field(default_factory=list)   # every agreeing estimate of teleop's zero

    @property
    def end(self) -> float:
        tele = self.teleop if self.teleop is not None else self.start + AUTO_S + PAUSE_S
        return tele + TELEOP_S

    @property
    def label(self) -> Optional[str]:
        return self.labels.most_common(1)[0][0] if self.labels else None

    def public(self) -> dict:
        return {"start": round(self.start, 2), "teleop": None if self.teleop is None else round(self.teleop, 2),
                "end": round(self.end, 2), "late": self.late, "confirmed": self.confirmed,
                "label": self.label, "noticed_s": round(self.seen_at - self.start, 1)}


class MatchWatch:
    """feed(t, clock, label) -> [(kind, LiveMatch)], kind one of "start" (a
    clock started counting down from 15), "teleop" (its teleop clock: it is a
    real match), "end" (final buzzer + POST_S has gone by: cut the clip now),
    "cancel" (no teleop followed: it was the end of a match after all)."""

    def __init__(self, post_s: float = POST_S):
        self.post_s = post_s
        self.recent: deque = deque()      # (t, clock) of the last WINDOW_S
        self.match: Optional[LiveMatch] = None
        self.last_end = -1e9

    def feed(self, t: float, clock: Optional[int], label: Optional[str] = None) -> list:
        if clock is not None:
            self.recent.append((t, clock))
        while self.recent and t - self.recent[0][0] > WINDOW_S:
            self.recent.popleft()
        if self.match is None:
            return self._idle(t, label)
        if label:
            self.match.labels[label] += 1
        return self._running(t, self.match)

    def finish(self, t: float) -> list:
        """The stream ended: a match that had reached its final buzzer is still clipped."""
        m, self.match = self.match, None
        if m is not None and m.confirmed and t >= m.end:
            self.last_end = m.end
            return [("end", m)]
        return [("cancel", m)] if m is not None else []

    def _idle(self, t: float, label: Optional[str]) -> list:
        auto = zero_of(self.recent, 1, 15, AUTO_S)
        if auto is not None and auto > self.last_end + 5:
            self.match = LiveMatch(start=auto, seen_at=t)
            if label:
                self.match.labels[label] += 1
            return [("start", self.match)]
        tele = zero_of(self.recent, 16, 135, TELEOP_S)
        if tele is not None and tele - AUTO_S - PAUSE_S > self.last_end + 5:   # joined after auto
            self.match = LiveMatch(start=tele - AUTO_S - PAUSE_S, teleop=tele, late=True,
                                   confirmed=True, seen_at=t, teles=[tele])
            if label:
                self.match.labels[label] += 1
            return [("start", self.match), ("teleop", self.match)]
        return []

    def _running(self, t: float, m: LiveMatch) -> list:
        ev = []
        tele = zero_of(self.recent, 16, 135, TELEOP_S)
        auto = zero_of(self.recent, 1, 15, AUTO_S)
        if tele is not None and m.teleop is None:
            if AUTO_S + PAUSE_S - 3 <= tele - m.start <= AUTO_S + PAUSE_S + 6:
                m.teleop, m.confirmed = tele, True
            else:                         # a teleop that is not this start's: its auto was missed
                m.start, m.teleop, m.late, m.confirmed = tele - AUTO_S - PAUSE_S, tele, True, True
            m.teles = [tele]
            ev.append(("teleop", m))
        elif tele is not None and abs(tele - m.teleop) <= 2:
            m.teles.append(tele)          # the whole teleop's readings: a closer final buzzer
            m.teleop = float(np.median(m.teles))
            if m.late:
                m.start = m.teleop - AUTO_S - PAUSE_S
        elif auto is not None and m.teleop is None and abs(auto - m.start) <= 2:
            m.start = auto                # later, fuller readings of the same countdown
        elif auto is not None and auto > m.start + 20:
            # 15..1 again: teleop's last 15 s (zero at teleop + 120), or a restarted match
            final = m.teleop is not None and abs(auto - (m.teleop + TELEOP_S - AUTO_S)) <= 2
            if not final and auto < m.end:
                self.match = LiveMatch(start=auto, seen_at=t)
                return [("cancel", m), ("start", self.match)]
        if not m.confirmed and t > m.start + AUTO_S + PAUSE_S + CONFIRM_S:
            self.match = None
            return ev + [("cancel", m)]
        if m.confirmed and t >= m.end + self.post_s:
            self.match, self.last_end = None, m.end
            ev.append(("end", m))
        return ev


def match_key(event: str, label: Optional[str]) -> Optional[str]:
    """"Qualification 88 of 130" -> "<event>_qm88" (2023 keys: playoffs sf<n>m1, finals f1m<n>)."""
    if not label:
        return None
    m = re.search(r"([A-Za-z]+)[^0-9A-Za-z]*(\d{1,3})", label)
    if not m:
        return None
    word, n = m.group(1).lower(), int(m.group(2))
    for name, fmt in LEVELS:
        if word.startswith(name) and n > 0:
            return f"{event}_{fmt.format(n=n)}"
    return None


# --- the score box in single frames ----------------------------------------------

class ClockReader:
    """The clock and the match's name off the score box, one frame at a time.
    The box is found once from frames a few seconds apart and kept: between
    matches it may be hidden, and it comes back in the same place."""

    def __init__(self):
        self.box = None
        self.pool: deque = deque(maxlen=POOL)
        self.pooled_at = self.tried_at = -1e9
        self.read_at = -1e9               # last time the clock was read
        self.cache: dict = {}

    def read(self, t: float, frame) -> tuple:
        """(clock seconds or None, label or None)."""
        from web.chargedup import scorebox
        if t - self.pooled_at >= POOL_EVERY_S:
            self.pool.append(frame)
            self.pooled_at = t
        stale = t - self.read_at > 60.0   # gone for a minute: perhaps it moved
        # no box yet: try early, from a few frames, and keep it only if its clock reads
        enough, every = (3, 3.0) if self.box is None else (POOL - 2, FIND_EVERY_S)
        if (self.box is None or stale) and len(self.pool) >= enough and t - self.tried_at >= every:
            self.tried_at = t
            box = scorebox.find_box(list(self.pool)[-enough:])    # the latest: the box may have just come up
            if box is not None and box != self.box:
                c = scorebox._crop(frame, box.clock)
                if c.size and _on_white(c) and scorebox._parse(scorebox.read_number(c, True, False), "clock") is not None:
                    self.box, self.cache = box, {}
        if self.box is None:
            return None, None
        clock = self._spot("clock", frame, self.box.clock, lambda c: scorebox._parse(
            scorebox.read_number(c, True, False), "clock") if _on_white(c) else None)
        if clock is None:                 # no score box on screen: nothing more to read
            return None, None
        self.read_at = t
        return clock, self._spot("label", frame, self._label_rect(),
                                 lambda c: read_label(c) if _on_white(c) else None)

    def _label_rect(self) -> tuple:
        top = min(self.box.blue, self.box.red, key=lambda p: p[1])
        cx, cy, _cw, ch = self.box.clock
        return (int(top[0]), int(cy), int(cx - top[0] - 0.02 * top[2]), int(ch))

    def _spot(self, key: str, frame, rect, parse: Callable):
        """Read a spot again only when it changed (the score box's own rule)."""
        import cv2
        from web.chargedup import scorebox
        c = scorebox._crop(frame, rect)
        if c.size == 0:
            return None
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
        old = self.cache.get(key)
        if old is None or old[0].shape != g.shape or (
                np.abs(g - old[0]).mean() > scorebox.CHANGE_TOL / 3 and np.percentile(np.abs(g - old[0]), 98) > 40):
            old = (g, parse(c))
            self.cache[key] = old
        return old[1]


def _on_white(crop) -> bool:
    """The clock and the match name are dark on a white strip: anything else
    (a replay, the crowd) is not worth reading."""
    return float(crop.mean()) > 140.0


def read_label(crop) -> Optional[str]:
    """"Qualification 88 of 130" from the strip above the scores (dark on white)."""
    import cv2
    import pytesseract
    g = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if (g < 128).mean() > 0.5:            # white text on dark: make it dark on white
        g = 255 - g
    g = cv2.copyMakeBorder(g, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    txt = pytesseract.image_to_string(g, config="--psm 7").strip()
    m = re.search(r"([A-Za-z]{4,})\s*(\d{1,3})", txt)
    return f"{m.group(1).capitalize()} {int(m.group(2))}" if m else None


# --- the stream on disk ------------------------------------------------------------

@dataclass
class Segment:
    path: Path
    t0: float                             # stream seconds
    t1: float


class Recorder:
    """ffmpeg copying the stream into SEGMENT_S pieces. A web page (YouTube, Twitch,
    ...) is read through yt-dlp; .m3u8/rtmp/srt/udp addresses and files go straight
    to ffmpeg. A live address that drops is opened again; its pieces carry on the
    same timeline (the gap is logged)."""

    def __init__(self, source: str, folder: Path, segment_s: float = SEGMENT_S,
                 realtime: bool = False, log: Callable = print):
        self.source, self.folder, self.segment_s, self.realtime, self.log = source, folder, segment_s, realtime, log
        self.is_file = Path(source).expanduser().exists()
        self.procs: list = []
        self.part, self.offset, self.read_lines, self.done = 0, 0.0, 0, False
        self.last_t1 = 0.0
        self.last_new = time.time()
        self.stopping = False

    def _inputs(self) -> list:
        if self.is_file:
            return (["-re"] if self.realtime else []) + ["-i", str(Path(self.source).expanduser())]
        if re.match(r"^(rtmp|rtsp|srt|udp|tcp)://", self.source) or re.search(r"\.(m3u8|ts|flv)(\?|$)", self.source):
            return ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10",
                    "-i", self.source] if self.source.startswith("http") else ["-i", self.source]
        return ["-i", "pipe:0"]

    def start(self) -> None:
        self.part += 1
        d = self.folder / f"part{self.part:03d}"
        d.mkdir(parents=True, exist_ok=True)
        self.csv, self.read_lines = d / "segments.csv", 0
        inputs = self._inputs()
        feeder = None
        if inputs[-1] == "pipe:0":
            # yt-dlp's own downloader copes with YouTube's throttling and with live
            # playlists; no cookies, so a page that wants a sign-in just fails.
            # Video only: one stream, nothing to merge, and scoring needs no sound
            feeder = subprocess.Popen(
                [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--no-part",
                 "-f", "bv*[height<=1080][vcodec^=avc1]/b[height<=1080]/b", "-o", "-", self.source],
                stdout=subprocess.PIPE, stderr=open(d / "yt-dlp.log", "w"))
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-nostdin", *inputs,
               "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
               "-f", "segment", "-segment_time", str(self.segment_s), "-segment_format", "mpegts",
               "-segment_list", str(self.csv), "-segment_list_type", "csv", "-reset_timestamps", "1",
               str(d / "seg%06d.ts")]
        ff = subprocess.Popen(cmd, stdin=feeder.stdout if feeder else subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=open(d / "ffmpeg.log", "w"))
        if feeder:
            feeder.stdout.close()         # ffmpeg owns the pipe now
        self.procs = [p for p in (feeder, ff) if p]
        self.first = None
        self.offset = self.last_t1

    def poll(self) -> list:
        """[Segment] finished since the last call."""
        out = []
        if self.csv.exists():
            lines = self.csv.read_text().splitlines()
            for row in csv.reader(io.StringIO("\n".join(lines[self.read_lines:]))):
                if len(row) < 3:
                    continue
                name, a, b = row[0], float(row[1]), float(row[2])
                if self.first is None:
                    self.first = a
                s = Segment(self.csv.parent / name, self.offset + a - self.first, self.offset + b - self.first)
                self.last_t1 = s.t1
                out.append(s)
            self.read_lines = len(lines)
        if out:
            self.last_new = time.time()
        ff = self.procs[-1] if self.procs else None
        if not out and ff is not None and ff.poll() is not None and not self.stopping:
            if self.is_file:
                self.done = True
            elif time.time() - self.last_new > GIVE_UP_S:
                self.log(f"[live] nothing new for {GIVE_UP_S / 60:.0f} min: the stream is over")
                self.done = True
            else:                         # the stream dropped: open it again
                self.log(f"[live] stream ended or dropped (ffmpeg {ff.returncode}); reopening in 10 s")
                time.sleep(10)
                self.start()
        return out

    def stop(self) -> None:
        self.stopping = True
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


def frames(seg: Segment, next_t: float, step: float = STEP_S):
    """(t, frame) every ``step`` seconds of the stream's timeline, from ``next_t`` on."""
    import cv2
    cap = cv2.VideoCapture(str(seg.path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while cap.grab():
        t = seg.t0 + i / fps
        if t >= next_t:
            ok, f = cap.retrieve()
            if ok:
                yield t, f
            next_t += step * max(1, int((t - next_t) // step) + 1)
        i += 1
    cap.release()


def cut(segments: list, t0: float, t1: float, out: Path) -> Optional[tuple]:
    """Join the pieces that cover [t0, t1] into ``out`` (mp4, copied, not
    re-encoded: it starts on a piece's first frame, at or before t0).
    (path, stream seconds at the clip's first frame) or None."""
    use = [s for s in segments if s.t1 > t0 and s.t0 < t1 and s.path.exists()]
    if not use:
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".txt")
    lst.write_text("".join("file '{}'\n".format(str(s.path).replace("'", "'\\''")) for s in use))
    r = subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                        "-movflags", "+faststart", str(out)], capture_output=True, text=True)
    lst.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"cutting {out.name} failed: {r.stderr.strip()[-300:]}")
    return out, use[0].t0


# --- all of it -------------------------------------------------------------------------

class Live:
    """Record ``source``, find the matches, clip them, optionally score each clip."""

    def __init__(self, event: str, source: str, out: Optional[Path] = None, realtime: bool = False,
                 score: bool = False, notify: bool = False, pre_s: float = PRE_S, post_s: float = POST_S,
                 segment_s: float = SEGMENT_S, keep_s: float = KEEP_S, log: Optional[Callable] = None,
                 keep_buffer: bool = False):
        self.event, self.source = event, source
        self.log = log or (lambda *a: print(*a, flush=True))     # a log file sees each line as it happens
        self.keep_buffer = keep_buffer
        self.out = Path(out) if out else REPO / "data" / "live" / event
        self.clips_dir = self.out / "clips"
        self.pre_s, self.post_s, self.keep_s = pre_s, post_s, keep_s
        self.score, self.notify = score, notify
        self.rec = Recorder(source, self.out / "buffer", segment_s, realtime, self.log)
        self.reader, self.watch = ClockReader(), MatchWatch(post_s)
        self.segments: list = []
        self.clips: list = []
        self.next_t = 0.0
        self.t = 0.0
        self.queue: deque = deque()
        self.scored: list = []
        self._scorer: Optional[threading.Thread] = None

    def run(self, stop: Optional[Callable[[], bool]] = None) -> list:
        """Until the stream (or file) ends or ``stop()``: the clips made."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.log(f"[live] {self.event}: recording {self.source} -> {self.out}")
        self.rec.start()
        try:
            while not (stop and stop()):
                new = self.rec.poll()
                if not new:
                    if self.rec.done:
                        break
                    time.sleep(0.5)
                    continue
                for seg in new:
                    self._look(seg)
                self._tidy()
                self._status()
            for kind, m in self.watch.finish(self.t):
                self._on(kind, m)
        finally:
            self.rec.stop()
            if not self.keep_buffer:      # the clips are cut: the recording is not needed
                shutil.rmtree(self.out / "buffer", ignore_errors=True)
            self._status(final=True)
        if self._scorer is not None:
            self._scorer.join()
        return self.clips

    def _look(self, seg: Segment) -> None:
        self.segments.append(seg)
        for t, f in frames(seg, self.next_t):
            self.t, self.next_t = t, t + STEP_S
            clock, label = self.reader.read(t, f)
            for kind, m in self.watch.feed(t, clock, label):
                self._on(kind, m)
        self.t = max(self.t, seg.t1)

    def _on(self, kind: str, m: LiveMatch) -> None:
        key = match_key(self.event, m.label)
        row = {"event": kind, "at_stream_s": round(self.t, 2), "wall": time.strftime("%Y-%m-%d %H:%M:%S"),
               "match": key, **m.public()}
        with open(self.out / "events.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        name = m.label or "a match"
        if kind == "start":
            msg = f"{name} started at {fmt(m.start)}" + (" (joined during teleop)" if m.late else "")
        elif kind == "teleop":
            msg = f"{name}: teleop from {fmt(m.teleop)}"
        elif kind == "cancel":
            msg = f"{name}: not a match start after all (no teleop followed)"
        else:
            msg = f"{name} ended at {fmt(m.end)}"
        self.log(f"[live] {msg}")
        if self.notify and kind in ("start", "end"):
            notify("Parallax", msg)
        if kind == "end":
            self._clip(m, key)

    def _clip(self, m: LiveMatch, key: Optional[str]) -> None:
        stem = (key or f"{self.event}_at{int(m.start)}s")
        out = self.clips_dir / f"{stem}.mp4"
        n = 2
        while out.exists():                # a replayed match keeps both clips
            out, n = self.clips_dir / f"{stem}_{n}.mp4", n + 1
        try:
            got = cut(self.segments, m.start - self.pre_s, m.end + self.post_s, out)
        except RuntimeError as e:
            self.log(f"[live] {e}")
            return
        if got is None:
            self.log(f"[live] {stem}: its stream is no longer on disk")
            return
        path, t_first = got
        info = {"match": key, "label": m.label, "clip": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path),
                "stream_start": round(m.start, 2), "start_in_clip": round(m.start - t_first, 2),
                "end_in_clip": round(m.end - t_first, 2), "late": m.late,
                "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        path.with_suffix(".json").write_text(json.dumps(info, indent=1))
        self.clips.append(info)
        self.log(f"[live] clip {path.name}: match from {fmt(info['start_in_clip'])} to {fmt(info['end_in_clip'])}")
        if self.score and key:
            self.queue.append((key, path))
            if self._scorer is None or not self._scorer.is_alive():
                self._scorer = threading.Thread(target=self._score_all, daemon=True)
                self._scorer.start()

    def _score_all(self) -> None:
        """One clip at a time (the models want the whole Mac): about 2.5 min each,
        less than the time between two matches."""
        while self.queue:
            key, path = self.queue.popleft()
            t = time.time()
            r = subprocess.run([sys.executable, str(REPO / "scripts" / "chargedup.py"), "score", key, str(path)],
                               cwd=REPO, capture_output=True, text=True)
            last = (r.stdout.strip().splitlines() or [""])[-1]
            ok = r.returncode == 0
            self.scored.append({"match": key, "ok": ok, "seconds": round(time.time() - t), "summary": last if ok else r.stderr[-300:]})
            self.log(f"[live] scored {key} in {time.time() - t:.0f} s: {last if ok else 'FAILED ' + r.stderr.strip()[-200:]}")
            self._status()

    def _tidy(self) -> None:
        """Delete recorded pieces nobody needs: older than keep_s and not part of a running match."""
        m = self.watch.match
        need_from = min(self.t - self.keep_s, (m.start - self.pre_s) if m else 1e18)
        keep = []
        for s in self.segments:
            if s.t1 < need_from:
                s.path.unlink(missing_ok=True)
            else:
                keep.append(s)
        self.segments = keep

    def _status(self, final: bool = False) -> None:
        m = self.watch.match
        st = {"event": self.event, "source": self.source, "stream_s": round(self.t, 1),
              "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "running": not final,
              "score_box_found": self.reader.box is not None,
              "match": ({"match": match_key(self.event, m.label), **m.public()} if m else None),
              "clips": self.clips, "scored": self.scored, "waiting_to_score": [k for k, _p in self.queue]}
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps(st, indent=1))
        tmp.replace(self.out / "status.json")


def fmt(t: Optional[float]) -> str:
    if t is None:
        return "?"
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:04.1f}" if t >= 3600 else f"{int(t // 60)}:{t % 60:04.1f}"


def notify(title: str, text: str) -> None:
    """A macOS notification (nothing elsewhere)."""
    if sys.platform == "darwin" and shutil.which("osascript"):
        safe = text.replace("\\", "").replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{safe}" with title "{title}"'],
                       capture_output=True)
