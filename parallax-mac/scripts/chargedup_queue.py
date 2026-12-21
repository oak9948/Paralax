#!/usr/bin/env python
"""Score a 2023 event's quals unattended, one model job at a time, and track another
event's quals in between.

    .venv/bin/python scripts/chargedup_queue.py 2023gal [--matches 4 17 30] [--track 2023cur]
                                                [--videos /Volumes/Drive/videos]

Each round it does one thing, in this order:
1. tries to download one match video (The Blue Alliance's YouTube key), at most every
   PACE_S; after YouTube asks for a sign-in it waits HOLD_S and puts that match last.
   No cookies and no way around the check: it just asks again later.
2. scores a downloaded match that has no result yet (scripts/chargedup.py score);
3. otherwise tracks the next untracked match of --track: the app is started fresh for it
   and stopped after, so its memory goes back.
It stops when free disk falls under MIN_FREE_MB, when data/queue/STOP exists, at
--stop-at (local time; no tracking starts in the last TRACK_MIN of it, no scoring in the
last SCORE_MIN), or when everything is done. Log: data/queue/<event>.log. Videos go to --videos (an external
drive, say) with a link in data/videos."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = str(REPO / ".venv" / "bin" / "python")
QUEUE = REPO / "data" / "queue"
PACE_S, HOLD_S = 240, 1800
TRACK_MIN, SCORE_MIN = 15, 8          # minutes a tracking or scoring job needs before --stop-at
MIN_FREE_MB, MIN_TRACK_MB = 2500, 5500
TRACK_CFG = {"sam3_track_fps": 3, "selective_corner_budget_frac": 0.1, "selective_sam_budget_frac": 0.1,
             "corner_per_match_calib": False, "corner_drop_on_fail": False, "calib_auto_on_move": False}


def free_mb() -> int:
    return shutil.disk_usage("/System/Volumes/Data" if Path("/System/Volumes/Data").exists() else "/").free // 2 ** 20


def log(event: str, *a) -> None:
    line = time.strftime("%F %T ") + " ".join(map(str, a))
    print(line, flush=True)
    with open(QUEUE / f"{event}.log", "a") as fh:
        fh.write(line + "\n")


def video_keys(event: str) -> dict:
    """{qual number: YouTube key} from The Blue Alliance."""
    sys.path.insert(0, str(REPO))
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    from web import tba
    out = {}
    for m in asyncio.run(tba.get_event_matches(event)):
        yt = [v["key"] for v in m.get("videos") or [] if v.get("type") == "youtube"]
        if m["comp_level"] == "qm" and yt:
            out[m["match_number"]] = yt[0]
    return out


def spread(numbers: list) -> list:
    """Numbers in an order that covers the event early: every 13th, then the gaps."""
    out, step = [], 13
    for start in range(step):
        out += [n for n in numbers[start::step] if n not in out]
    return out


def scored(event: str, q: int) -> bool:
    return all(p.is_file() for p in (REPO / "web" / "replays" / "chargedup" / event / f"{event}_qm{q}.json",
                                     REPO / "data" / "obs" / event / f"{event}_qm{q}.pkl"))


def tracked() -> set:
    db = sqlite3.connect(f"file:{REPO / 'frc_scorer.db'}?mode=ro", uri=True, timeout=30)
    try:
        return {r[0] for r in db.execute("select match_key from replays where status='complete'")}
    finally:
        db.close()


def download(key: str, dest: Path) -> str:
    """'' when it worked, else the reason."""
    code = (f"import sys; sys.path.insert(0, {str(REPO)!r}); from pathlib import Path; "
            f"from web.field.auto_calibrate import download_match_video as d; d({key!r}, Path({str(dest)!r}))")
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=900, cwd=REPO)
    if dest.is_file() and dest.stat().st_size > 1e6:
        return ""
    return ((r.stderr or r.stdout).strip().splitlines() or ["?"])[-1][-160:]


def track(event: str, key: str) -> str:
    """Track one match with the app, started fresh; the outcome."""
    env = {**os.environ, "SAM2_MEMORY_FRAMES": "4", "MAC_TRACK_FPS": "3"}
    subprocess.run(["bash", "scripts/mac/stop.sh"], cwd=REPO, capture_output=True)
    subprocess.run(["bash", "scripts/mac/start.sh"], cwd=REPO, env=env, capture_output=True)
    for _ in range(60):
        if subprocess.run(["curl", "-sf", "-m", "5", "-o", "/dev/null", "localhost:8004/"]).returncode == 0:
            break
        time.sleep(2)
    job = subprocess.Popen([PY, "deploy/runpod/pod_job.py", "--video", f"data/videos/{key}.mp4", "--match-key", key,
                            "--event", event, "--config-json", json.dumps(TRACK_CFG), "--out", str(QUEUE / f"job_{key}.json"),
                            "--no-profile", "--final-timeout", "9000"], cwd=REPO,
                           stdout=open(QUEUE / f"job_{key}.log", "w"), stderr=subprocess.STDOUT)
    t, why = time.time(), ""
    while job.poll() is None:
        if free_mb() < MIN_FREE_MB:
            job.terminate()
            why = f"stopped: {free_mb()} MB free"
            break
        time.sleep(5)
    job.wait()
    subprocess.run(["bash", "scripts/mac/stop.sh"], cwd=REPO, capture_output=True)    # give its memory back
    return why or f"rc {job.returncode} in {(time.time() - t) / 60:.1f} min"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--matches", nargs="*", type=int, help="qual numbers, in this order (default: all, spread)")
    ap.add_argument("--track", help="events, joined by commas, whose downloaded quals are tracked in between")
    ap.add_argument("--no-download", action="store_true", help="use only the videos already here")
    ap.add_argument("--min-track-mb", type=int, default=MIN_TRACK_MB, help="free disk a tracking job needs to start")
    ap.add_argument("--offload", type=Path, help="after each tracked match, move its replay video there (scripts/mac/offload.py)")
    ap.add_argument("--videos", type=Path, default=REPO / "data" / "videos")
    ap.add_argument("--stop-at", help="local time HH:MM to end by, e.g. 05:45")
    a = ap.parse_args(argv)
    QUEUE.mkdir(parents=True, exist_ok=True)
    (QUEUE / "STOP").unlink(missing_ok=True)
    keys = video_keys(a.event)
    todo = [q for q in (a.matches or spread(sorted(keys))) if q in keys]
    log(a.event, f"queue: {len(todo)} quals of {a.event}" + (f", tracking {a.track} between" if a.track else ""))
    next_try, refused = 0.0, []

    def left_min() -> float:
        """Minutes until --stop-at (the next one), or infinity."""
        if not a.stop_at:
            return float("inf")
        h, m = map(int, a.stop_at.split(":"))
        now = time.localtime()
        d = (h * 60 + m) - (now.tm_hour * 60 + now.tm_min + now.tm_sec / 60)
        return d if d >= 0 else d + 24 * 60
    if a.stop_at:
        log(a.event, f"ends by {a.stop_at} ({left_min():.0f} min from now)")
    while True:
        if left_min() < 1:
            log(a.event, f"{a.stop_at}: ending")
            break
        if (QUEUE / "STOP").exists():
            log(a.event, "STOP file: ending")
            break
        if free_mb() < MIN_FREE_MB:
            log(a.event, f"low disk ({free_mb()} MB free): ending")
            break
        left = [q for q in todo if not scored(a.event, q)]
        have = lambda q: (REPO / "data" / "videos" / f"{a.event}_qm{q}.mp4").exists()
        want = [q for q in left if not have(q)]
        if want and time.time() >= next_try and not a.no_download:
            q = next((q for q in want if q not in refused), want[0])
            dest = a.videos / f"{a.event}_qm{q}.mp4"
            dest.parent.mkdir(parents=True, exist_ok=True)
            why = download(keys[q], dest)
            if not why:
                link = REPO / "data" / "videos" / dest.name
                if link.resolve() != dest.resolve():
                    link.unlink(missing_ok=True)
                    link.symlink_to(dest)
                log(a.event, f"qm{q} downloaded")
                next_try = time.time() + PACE_S
            else:
                log(a.event, f"qm{q} refused: {why}")
                next_try, refused = time.time() + HOLD_S, refused + [q]
        ready = [q for q in left if have(q)]
        if ready and left_min() >= SCORE_MIN:
            q, t = ready[0], time.time()
            out = subprocess.run([PY, "scripts/chargedup.py", "score", f"{a.event}_qm{q}", f"data/videos/{a.event}_qm{q}.mp4"],
                                 cwd=REPO, capture_output=True, text=True)
            line = next((x for x in out.stdout.splitlines() if x.startswith("official")), out.stderr.strip()[-200:])
            log(a.event, f"qm{q} scored in {time.time() - t:.0f} s: {line.split('  ->')[0]}")
            continue
        nxt = None
        if a.track:
            done = tracked()
            nxt = next(((ev, n) for ev in a.track.split(",") for n in range(1, 200) if f"{ev}_qm{n}" not in done
                        and (REPO / "data" / "videos" / f"{ev}_qm{n}.mp4").exists()
                        and (REPO / "data" / "obs" / ev / f"{ev}_qm{n}.pkl").exists()), None)
            if nxt and free_mb() >= a.min_track_mb and left_min() >= TRACK_MIN:
                ev, n = nxt
                log(a.event, f"{ev}_qm{n} tracked: {track(ev, f'{ev}_qm{n}')}")
                if a.offload:
                    subprocess.run([PY, "scripts/mac/offload.py", str(a.offload)], cwd=REPO, capture_output=True)
                continue
        if not left or (a.no_download and not ready and not nxt):
            log(a.event, "all done")
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
