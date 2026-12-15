"""Live stream: match starts from the clock's readings, match keys, cutting clips."""
import math
import shutil
import subprocess

import pytest

from web.chargedup import live as L


def shown(t, start, teleop=None):
    """What the score box's clock shows at stream second t (None between periods)."""
    teleop = start + L.AUTO_S + 3.4 if teleop is None else teleop
    if start <= t < start + L.AUTO_S:
        return math.ceil(L.AUTO_S - (t - start))
    if start + L.AUTO_S <= t < teleop:
        return 0
    if teleop <= t < teleop + L.TELEOP_S:
        return math.ceil(L.TELEOP_S - (t - teleop))
    if t >= teleop + L.TELEOP_S:
        return 0
    return 15                              # before the start it waits on 15


def run(watch, t0, t1, clock, label=None, step=L.STEP_S):
    out, t = [], t0
    while t < t1:
        for kind, m in watch.feed(t, clock(t), label):
            out.append((kind, round(t, 1), m))
        t += step
    return out


def kinds(ev):
    return [k for k, _t, _m in ev]


def test_one_match():
    w = L.MatchWatch()
    ev = run(w, 0, 260, lambda t: shown(t, 30.0), "Qualification 7")
    assert kinds(ev) == ["start", "teleop", "end"]
    (_, t_start, m), (_, t_tele, _), (_, t_end, _) = ev
    assert abs(m.start - 30.0) <= 0.6 and t_start - 30.0 <= 2.0          # noticed within 2 s
    assert abs(m.teleop - 48.4) <= 0.6 and m.confirmed and not m.late
    assert abs(m.end - (48.4 + 135)) <= 0.6 and t_end >= m.end + L.POST_S
    assert L.match_key("2023cur", m.label) == "2023cur_qm7"


def test_waiting_on_15_is_not_a_start():
    w = L.MatchWatch()
    assert run(w, 0, 60, lambda t: 15) == []


def test_two_matches_back_to_back():
    w = L.MatchWatch()
    clock = lambda t: shown(t, 20.0) if t < 250 else shown(t, 400.0)
    ev = run(w, 0, 650, clock)
    assert kinds(ev) == ["start", "teleop", "end", "start", "teleop", "end"]
    assert abs(ev[3][2].start - 400.0) <= 0.6


def test_joined_during_teleop():
    w = L.MatchWatch()
    ev = run(w, 90, 260, lambda t: shown(t, 30.0))
    assert kinds(ev) == ["start", "teleop", "end"]
    m = ev[0][2]
    assert m.late and abs(m.teleop - 48.4) <= 1.0 and abs(m.start - 30.0) <= 1.0   # whole seconds shown


def test_last_15_s_alone_is_cancelled():
    # the clock only seen from teleop's last 15 s on: it counts 15..1 like auto,
    # but no teleop follows
    w = L.MatchWatch()
    ev = run(w, 0, 80, lambda t: shown(t, 0.0, teleop=-110.0) if t < 25 else None)
    assert kinds(ev) == ["start", "cancel"]


def test_readings_that_drop_out():
    w = L.MatchWatch()
    # every third look misses the clock (a replay over the overlay, a misread)
    ev = run(w, 0, 260, lambda t: None if int(t * 2) % 3 == 0 else shown(t, 30.0))
    assert kinds(ev) == ["start", "teleop", "end"]
    assert abs(ev[0][2].start - 30.0) <= 0.8


def test_teleop_last_countdown_is_not_a_restart():
    w = L.MatchWatch()
    ev = run(w, 0, 260, lambda t: shown(t, 30.0))
    assert "cancel" not in kinds(ev)


def test_restart_during_auto():
    # a field fault: the match is stopped 10 s in and started again 40 s later
    w = L.MatchWatch()
    clock = lambda t: shown(t, 30.0) if t < 40 else (None if t < 70 else shown(t, 70.0))
    ev = run(w, 0, 300, clock)
    assert kinds(ev) == ["start", "cancel", "start", "teleop", "end"]
    assert abs(ev[-1][2].start - 70.0) <= 0.6


def test_stream_ends_after_the_buzzer():
    w = L.MatchWatch()
    run(w, 0, 185, lambda t: shown(t, 30.0))        # ends 1.6 s after the buzzer
    assert kinds([(k, 0, m) for k, m in w.finish(185.0)]) == ["end"]


@pytest.mark.parametrize("label,key", [("Qualification 88", "2023cur_qm88"), ("Playoff 5", "2023cur_sf5m1"),
                                       ("Final 2", "2023cur_f1m2"), ("Practice 3", "2023cur_pm3"),
                                       (None, None), ("CURIE", None)])
def test_match_key(label, key):
    assert L.match_key("2023cur", label) == key


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg")
def test_record_and_cut(tmp_path):
    """A small made-up stream through the recorder and the cutter, as for a file."""
    src = tmp_path / "src.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=320x180:rate=30:duration=21", "-c:v", "libx264", "-g", "30",
                    "-pix_fmt", "yuv420p", str(src)], check=True)
    rec = L.Recorder(str(src), tmp_path / "buf", segment_s=2.0)
    rec.start()
    segs = []
    for _ in range(200):
        segs += rec.poll()
        if rec.done:
            break
        import time
        time.sleep(0.1)
    rec.stop()
    assert rec.done and abs(segs[-1].t1 - 21.0) < 0.2
    assert all(abs(a.t1 - b.t0) < 1e-6 for a, b in zip(segs, segs[1:]))   # one timeline
    path, first = L.cut(segs, 6.5, 12.0, tmp_path / "clip.mp4")
    d = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                              str(path)], capture_output=True, text=True).stdout)
    assert first <= 6.5 and first + d >= 12.0 and d < 10.0
    frames = list(L.frames(segs[1], segs[1].t0))
    assert frames and abs(frames[1][0] - frames[0][0] - L.STEP_S) < 0.05
