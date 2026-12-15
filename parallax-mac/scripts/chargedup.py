#!/usr/bin/env python
"""2023 CHARGED UP from the command line.

    .venv/bin/python scripts/chargedup.py calibrate 2023cur data/videos/2023cur_qm4.mp4
        Solve the event's cameras from data/field/chargedup/<event>.json and the
        grid tags, store them for the tracker, and write overlay pictures to check.

    .venv/bin/python scripts/chargedup.py score 2023cur_qm4 data/videos/2023cur_qm4.mp4
        Score one match (about 3 minutes on a Mac mini M4) without the full-field
        tracker: pieces, who scored them, balancing. Compared with The Blue
        Alliance when its key is set. The app does this by itself for every 2023
        match it tracks.

    .venv/bin/python scripts/chargedup.py reconclude 2023cur
        After a rule changes: every match kept in data/obs/<event>/ (score saves
        what it saw there) is concluded again in seconds, without the video. It
        rewrites the scored results and each tracked replay's chargedup.json (with
        its tracker's robots).

    .venv/bin/python scripts/chargedup.py teams 2023cur
        Table of every team over the event's analysed matches.

    .venv/bin/python scripts/chargedup.py live 2023cur <YouTube/Twitch page, .m3u8 or video file> [--score]
        Watch a live stream: says when each match starts (from the score box's
        clock, a second or two after it does) and cuts a clip of every match into
        data/live/<event>/clips/<match key>.mp4 as soon as it is over. --score
        scores each clip as it comes (about 2.5 min a match). A recording works
        too (--realtime plays it at its own speed, as if it were live).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
REPLAYS = REPO / "web" / "replays"


def calibrate(event: str, video: str) -> None:
    import cv2
    from web.chargedup import calibrate as C
    ev, cals = C.load_event(event), C.solve_event(event, video)
    for name, cal in cals.items():
        out = REPO / "web" / "uploads" / f"chargedup_{event}_{name}.jpg"
        cv2.imwrite(str(out), C.draw(C.empty_field(video, ev["cameras"][name]["crop"]), cal))
        print(f"{name}: typical error {cal.rms_error:.2f} px, camera at "
              f"{[round(float(v), 2) for v in C.camera_xyz(cal)]} m -> {out.relative_to(REPO)}")
    print("stored:", C.install(event, video, cals))


def score(match_key: str, video: str) -> None:
    from web import tba
    from web.chargedup import job, match
    official = asyncio.run(tba.get_match(match_key))
    roster = {a: [str(k)[3:] for k in official["alliances"][a]["team_keys"]] for a in ("red", "blue")}
    obs = match.observe(match_key, video, roster)
    res = match.conclude(obs, official=official)
    keep = REPO / "data" / "obs" / match_key.split("_")[0] / f"{match_key}.pkl"   # to try new rules on
    keep.parent.mkdir(parents=True, exist_ok=True)
    import pickle
    with open(keep, "wb") as fh:
        pickle.dump(obs, fh)
    out = REPLAYS / "chargedup" / match_key.split("_")[0] / f"{match_key}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    job.save(res, out)
    for p in res["pieces"]:
        print(f"{p['match_s']:6.1f} s  {p['alliance']:4}  {p['team'] or '?':>5}  {p['piece']} "
              f"{p['row']} {p['column']}  +{p['points']} {p['period']}")
    for b in res["balance"]:
        print(f"{b['alliance']} {b['period']}: {b['state']}, on it: {', '.join(b['docked']) or 'nobody'}")
    o = res["official"]
    print(f"official: grid spots {o['node_right']}/{o['node_total']}, docked {o['dock_right']}/"
          f"{o['dock_total']}, level {o['level_right']}/{o['level_total']}  -> {out.relative_to(REPO)}")


def reconclude(event: str) -> None:
    import pickle
    import sqlite3
    import cv2
    from web.chargedup import job, match, nodes
    d = REPO / "data" / "obs" / event
    try:
        from web import tba
        official = {m["key"]: m for m in asyncio.run(tba.get_event_matches(event))}
    except Exception as e:               # offline or no key: the copy kept with the observations
        cached = d / "tba.json"
        official = {m["key"]: m for m in json.loads(cached.read_text())} if cached.is_file() else {}
        print(f"The Blue Alliance: {type(e).__name__}; " + ("using the copy in data/obs" if official else "no comparison"))
    tracked = {}
    db = REPO / "frc_scorer.db"
    if db.is_file():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            for rid, key, video in con.execute("SELECT id, match_key, source_video_path FROM replays "
                                               "WHERE event_key = ? ORDER BY created_at", (event,)):
                if (REPLAYS / str(rid) / job.FILE).is_file():
                    tracked[key] = (REPLAYS / str(rid), video)    # the newest, as summary.results() reads
        finally:
            con.close()
    tot = {"node": [0, 0], "dock": [0, 0], "level": [0, 0]}
    done = [0, 0]
    for p in sorted(d.glob(f"{event}_*.pkl")):
        with open(p, "rb") as fh:
            obs = pickle.load(fh)
        key, off = obs["match_key"], official.get(obs["match_key"])
        if obs.get("traces"):            # the pieces from the grid readings, with today's rules
            obs["fills"] = nodes.fills(obs["traces"], obs["clock"]["start"])
        res = match.conclude(dict(obs), official=off)
        job.save(res, REPLAYS / "chargedup" / event / f"{key}.json")
        done[0] += 1
        for k, v in tot.items():
            if res.get("official"):
                v[0] += res["official"][f"{k}_right"]; v[1] += res["official"][f"{k}_total"]
        if key in tracked:
            folder, video = tracked[key]
            cap = cv2.VideoCapture(str(video))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            if not fps:                  # the tracker's frames are numbered in the video's frames
                print(f"{key}: tracked replay left as it was (cannot open {video} for its frame rate)")
                continue
            meta = json.loads((folder / "meta.json").read_text())
            job.save(match.conclude(dict(obs), match.tracker_rows(meta, fps), off), folder / job.FILE)
            done[1] += 1
    print(f"{done[0]} matches concluded again ({done[1]} tracked replays too)")
    if tot["node"][1]:
        print("  ".join(f"{k} {a}/{n} ({100 * a / n:.1f}%)" for k, (a, n) in
                        zip(("grid spots", "docked", "level"), tot.values()) if n))


def teams(event: str) -> None:
    from web.chargedup import summary
    e = summary.event(event, REPLAYS)
    print(f"{'team':>6} {'played':>6} {'pieces':>7} {'points':>7} {'high':>5} {'mid':>5} {'low':>5} "
          f"{'cycle':>6}  balanced (auto / end)")
    for r in e["teams"]:
        print(f"{r['team']:>6} {r['matches']:>6} {r['pieces_per_match']:>7} {r['points_per_match']:>7} "
              f"{r['high_per_match']:>5} {r['mid_per_match']:>5} {r['low_per_match']:>5} "
              f"{r['cycle_s'] or '-':>6}  {r['auto_balance']['engaged']} / {r['endgame_balance']['engaged']}")
    print(json.dumps({"accuracy": e["accuracy"]}))


def live(a) -> None:
    import signal
    from web.chargedup.live import Live
    run = Live(a.event, a.source, out=a.out, realtime=a.realtime, score=a.score, notify=a.notify,
               pre_s=a.pre, post_s=a.post, segment_s=a.segment)
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):  # Ctrl-C or kill: finish cleanly (a background job
        signal.signal(sig, lambda *_: stop.append(1))   # ignores Ctrl-C unless asked)
    clips = run.run(stop=lambda: bool(stop))
    print(f"{len(clips)} clip(s):")
    for c in clips:
        print(f"  {c['match'] or c['label'] or '?':>16}  {c['clip']}  (match {c['start_in_clip']}-{c['end_in_clip']} s)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, args in (("calibrate", ("event", "video")), ("score", ("match_key", "video")),
                       ("reconclude", ("event",)), ("teams", ("event",))):
        p = sub.add_parser(name)
        for a in args:
            p.add_argument(a)
    p = sub.add_parser("live", help="match starts and clips from a live stream")
    p.add_argument("event")
    p.add_argument("source", help="YouTube/Twitch page, .m3u8/rtmp/srt address or a video file")
    p.add_argument("--out", help="folder (default data/live/<event>)")
    p.add_argument("--realtime", action="store_true", help="play a file at its own speed")
    p.add_argument("--score", action="store_true", help="score each clip when it is cut")
    p.add_argument("--notify", action="store_true", help="macOS notification at each start and end")
    p.add_argument("--pre", type=float, default=10.0, help="seconds kept before the start")
    p.add_argument("--post", type=float, default=15.0, help="seconds kept after the final buzzer")
    p.add_argument("--segment", type=float, default=4.0, help="seconds per recorded piece")
    a = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    {"calibrate": lambda: calibrate(a.event, a.video), "score": lambda: score(a.match_key, a.video),
     "reconclude": lambda: reconclude(a.event), "teams": lambda: teams(a.event), "live": lambda: live(a)}[a.cmd]()


if __name__ == "__main__":
    main()
