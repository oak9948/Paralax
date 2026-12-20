#!/usr/bin/env python
"""Build the data behind the explorer (web/static/explorer/index.html): every
analysed match and robot of the events given, how accurate it was, and a picture
of the moment each 2023 piece was scored.

    .venv/bin/python scripts/explorer.py 2023cur 2026arc
    .venv/bin/python scripts/explorer.py 2023cur 2026arc --no-pictures

Writes data.json and <match>.webp next to the page; the app then serves it at
/static/explorer/index.html. Needs TBA_API_KEY for names, scores and video links.
2023 pictures need the match videos in data/videos/ (or web/uploads/)."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT = REPO / "web" / "static" / "explorer"
REPLAYS = REPO / "web" / "replays"
DB = REPO / "frc_scorer.db"
PIC, COLS = (288, 180), 6             # one picture, pictures per row of a match's sheet
PATH_HZ = 2.0
# Matches used to find and fix mistakes: every other one is the fair sample.
TUNED = {"2023cur": {f"qm{n}" for n in (1, 4, 14, 33, 42, 54, 56, 63, 71, 81, 95, 98, 108, 118, 123)}}


def rows(sql: str, *args) -> list:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(sql, args)]
    finally:
        con.close()


def paths(meta: dict, start: float, end: float, place=lambda x, y: (x, y)) -> dict:
    """{team: [[match second, x, y], ...]} at PATH_HZ, and {team: seconds seen,
    metres driven} from a replay's frames. ``place``: the position a robot can
    really be in, or None."""
    fps = float(meta.get("_fps") or 30.0)
    got: dict = {}
    for f in meta["frames"]:
        t = f["frame_num"] / fps - start
        if not -1 <= t <= end - start + 1:
            continue
        for r in f.get("robots") or []:
            p = r.get("field_pos")
            p = place(float(p[0]), float(p[1])) if r.get("team_number") and p and p[0] is not None else None
            if p:
                got.setdefault(str(r["team_number"]), []).append((t, *p))
    out = {}
    for team, pts in got.items():
        pts.sort()
        step = [b[0] - a[0] for a, b in zip(pts, pts[1:])]
        dt = sorted(step)[len(step) // 2] if step else 0.33
        dist = sum(math.dist(a[1:], b[1:]) for a, b, s in zip(pts, pts[1:], step)
                   if s <= 1.0 and math.dist(a[1:], b[1:]) / max(s, 1e-3) < 7.0)
        line, last = [], -9.0
        for t, x, y in pts:
            if t - last >= 1.0 / PATH_HZ - 0.05:
                line.append([round(t, 1), round(x, 2), round(y, 2)])
                last = t
        out[team] = {"seen": round(len(pts) * dt, 1), "metres": round(dist), "path": line}
    return out


def tracked(meta: dict, f0: int, f1: int) -> tuple:
    """(share of robot time followed, share of that with a team)."""
    fr = [f for f in meta["frames"] if f0 <= f["frame_num"] <= f1]
    t = sum(len(f.get("robots") or []) for f in fr)
    n = sum(bool(r.get("team_number")) for f in fr for r in f.get("robots") or [])
    return (round(t / max(1, len(fr)) / 6, 4), round(n / max(1, t), 4))


def video_fps(path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        return cap.get(cv2.CAP_PROP_FPS) or 30.0
    finally:
        cap.release()


def newest_replay(match_key: str):
    r = rows("SELECT id, meta_path, source_video_path FROM replays WHERE match_key = ? ORDER BY created_at DESC LIMIT 1",
             match_key)
    return r[0] if r and Path(r[0]["meta_path"]).is_file() else None


def base(tba_match: dict) -> dict:
    a = tba_match["alliances"]
    vids = [v["key"] for v in tba_match.get("videos") or [] if v.get("type") == "youtube"]
    return {"key": tba_match["key"], "n": tba_match["match_number"], "yt": vids[0] if vids else None,
            **{al: [str(k)[3:] for k in a[al]["team_keys"]] for al in ("red", "blue")},
            "score": [a["red"]["score"], a["blue"]["score"]]}


def match_2023(res: dict, tba_match: dict) -> dict:
    from web.chargedup import field as F
    from web.chargedup.match import match_seconds
    off, sb = res["official"], tba_match["score_breakdown"]
    low = sum(w[1] == "low" for w in off["node_wrong"])
    high = len(off["node_wrong"]) - low
    out = base(tba_match)
    docked = lambda al, key: [t for i, t in enumerate(out[al], 1) if sb[al].get(f"{key}{i}") == "Docked"]
    out.update({
        "clock": res["clock"],
        "pieces": [{"al": p["alliance"], "team": p["team"], "sure": p["sure"], "piece": p["piece"], "row": p["row"],
                    "col": p["column"], "auto": p["period"] == "auto", "pts": p["points"], "v": round(p["video_s"], 1),
                    "t": max(0, round(p["match_s"], 1)), "ev": {k: v for k, v in p["evidence"].items() if v >= 0.05},
                    "view": p.get("view", "")} for p in res["pieces"]],
        "wrong": off["node_wrong"],
        "balance": [{"al": b["alliance"], "auto": b["period"] == "auto", "state": b["state"], "on": b["docked"],
                     "hidden": b.get("hidden", []),
                     "real": docked(b["alliance"], "autoChargeStationRobot" if b["period"] == "auto"
                                    else "endGameChargeStationRobot"),
                     "real_level": sb[b["alliance"]].get("autoBridgeState" if b["period"] == "auto"
                                                         else "endGameBridgeState") == "Level"}
                    for b in res["balance"]],
        "acc": {"high": [36 - high, 36], "low": [18 - low, 18], "level": [off["level_right"], off["level_total"]],
                "dock": [off["dock_right"], off["dock_total"]],
                "named": [sum(p["team"] is not None for p in res["pieces"]), len(res["pieces"])]},
        "links": [[res["links"][al], len(sb[al].get("links") or [])] for al in ("red", "blue")],
        "line": {al: [[round(max(0, match_seconds(res["clock"], t)), 1), s] for t, _d, s in res["score_box"][al]]
                 for al in ("red", "blue")},
        "teams": {t: {k: v[k] for k in ("pieces", "auto", "points", "high", "mid", "low", "cones", "cubes", "cycle_s",
                                        "auto_balance", "endgame_balance")} for t, v in res["teams"].items()}})
    rep = newest_replay(tba_match["key"])
    if rep and Path(rep["meta_path"]).parent.joinpath("chargedup.json").is_file():
        meta = json.loads(Path(rep["meta_path"]).read_text())
        meta["_fps"] = video_fps(rep["source_video_path"])
        c = res["clock"]
        out["tracked"] = tracked(meta, int(c["start"] * meta["_fps"]), int(c["end"] * meta["_fps"]))
        out["paths"] = paths(meta, c["start"], c["end"], F.drivable)
    return out


def match_2026(tba_match: dict, rep: dict, marks: dict) -> dict:
    meta = json.loads(Path(rep["meta_path"]).read_text())
    meta["_fps"] = video_fps(rep["source_video_path"])
    out = base(tba_match)
    r = rows("SELECT red_score, blue_score FROM replays WHERE id = ?", rep["id"])[0]
    out["read"] = [r["red_score"], r["blue_score"]]
    t0, t1 = marks["match_start"]["t"], marks["match_end"]["t"]
    out["tracked"] = tracked(meta, 0, 10 ** 9)
    out["paths"] = paths(meta, t0, t1)
    return out


def pictures(event: str, match: dict) -> bool:
    """<match>.webp: the spot of every piece at the moment it was scored."""
    import cv2
    import numpy as np
    from web.chargedup import calibrate as C, field as F, nodes as N
    from web.field import store
    key = match["key"]
    video = REPO / "data" / "videos" / f"{key}.mp4"
    if not video.is_file():
        rep = newest_replay(key)
        video = Path(rep["source_video_path"]) if rep else video
    if not video.is_file() or not match["pieces"]:
        return False
    ev = C.load_event(event)
    segs = {}
    for cam in N.VIEW.values():
        vs = [v for v in store.load_versions(event, cam) if (v.get("source") or {}).get("method") == "chargedup"]
        segs[cam] = C.follow(video, ev["cameras"][cam]["crop"], vs[-1]["calibration"],
                             match["clock"]["start"] - 2, match["clock"]["end"] + 2, 3.0)
    n = len(match["pieces"])
    sheet = np.full((PIC[1] * math.ceil(n / COLS), PIC[0] * COLS, 3), 235, np.uint8)
    cap, code = cv2.VideoCapture(str(video)), {"low": "B", "mid": "M", "high": "T"}
    for i, p in enumerate(match["pieces"]):
        cam = N.VIEW[p["al"]]
        x, y, w, h = ev["cameras"][cam]["crop"]
        cap.set(cv2.CAP_PROP_POS_MSEC, (p["v"] + 0.1) * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        v = f[y:y + h, x:x + w].copy()
        spot = F.node_xyz(p["al"], code[p["row"]], N.tba_column(p["al"], p["col"] - 1), p["piece"])
        u, vv = C.at(segs[cam], p["v"]).field_to_image(spot)
        cw, ch = 400, 250
        # the score box covers the inner edge of both corner views
        left, right = (0, 772) if cam == "corner_left" else (145, w)
        x0 = int(np.clip(u - cw / 2, left, max(left, min(right, w) - cw)))
        y0 = int(np.clip(vv - ch * 0.42, 0, h - ch))
        cv2.circle(v, (int(u), int(vv)), 22, (40, 190, 60), 2, cv2.LINE_AA)
        pic = cv2.resize(v[y0:y0 + ch, x0:x0 + cw], PIC, interpolation=cv2.INTER_AREA)
        r, c = divmod(i, COLS)
        sheet[r * PIC[1]:(r + 1) * PIC[1], c * PIC[0]:(c + 1) * PIC[0]] = pic
    cap.release()
    cv2.imwrite(str(OUT / f"{key}.webp"), sheet, [cv2.IMWRITE_WEBP_QUALITY, 70])
    return True


TUNED = {**TUNED, "2023cur": {*TUNED.get("2023cur", ()), *(f"qm{n}" for n in range(1, 131, 2))}}   # rules are chosen on the odd quals


# A team's own hand scouting of an event, to check who scored each piece (chargedup_scouts.py).
# Local only: the sheets hold people's names.
SCOUTING = {"2023cur": REPO / "data" / "scouting" / "2023cmp_bread.csv"}


def event_2023(event: str, tba_matches: dict, with_pictures: bool) -> dict:
    from web.chargedup import summary
    got = summary.results(event, REPLAYS)
    out = [match_2023(r, tba_matches[r["match_key"]]) for r in got if r.get("official")]
    for m in out:
        pic = OUT / f"{m['key']}.webp"
        m["pics"] = pictures(event, m) if with_pictures else pic.is_file()
        print(f"  {m['key']}: {len(m['pieces'])} pieces{', pictures' if m['pics'] else ''}", flush=True)
    body = {"matches": out, "teams": summary.teams(got)}
    sheet = SCOUTING.get(event)
    if sheet and sheet.is_file():                  # the sheet stays here; only the totals go in data.json
        sys.path.insert(0, str(REPO / "scripts"))
        import chargedup_scouts
        t, _teams = chargedup_scouts.compare(event, sheet)
        body["scouts"] = {"right": t["right_count"], "pieces": t["scouted"], "named": t["ours_named"], "robots": t["robot_matches_checked"],
                          "alliances": t["robot_matches_checked"] // 3, "unnamed": t["ours_unnamed"]}
    return {**body, "untouched": [f"qm{m['n']}" for m in out if f"qm{m['n']}" not in TUNED.get(event, ())]}


def event_2026(event: str, tba_matches: dict) -> dict:
    import subprocess
    import tempfile
    tmp = Path(tempfile.mkdtemp()) / "export.json"
    subprocess.run([sys.executable, str(REPO / "scripts" / "export_scouting.py"), event, "--no-paths",
                    "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    exp = json.loads(tmp.read_text())
    tmp.unlink()
    out = []
    for m in exp["matches"]:
        rep = newest_replay(m["match_key"])
        if rep:
            out.append(match_2026(tba_matches[m["match_key"]], rep, m["timeline"]["marks"]))
            print(f"  {m['match_key']}", flush=True)
    E = {e["metric"]: e.get("teams") or {} for e in exp["envelopes"]}
    pick = {"matches": ("cycles", "n_matches"), "coverage": ("cycles", "coverage"),
            "auto_cycles": ("cycles", "cycles_auto_per_match"), "cycles_per_min": ("cycles", "cycles_per_min"),
            "opp_side_s": ("defense", "opp_side_s_per_match"), "defense_s": ("defense_types", "def_s_per_match"),
            "moving": ("movement", "moving_frac"), "speed": ("movement", "avg_speed_mps"),
            "top_speed": ("movement", "max_sustained_mps")}
    num = lambda v: round(v, 3) if isinstance(v, float) else v
    teams = [{"team": str(t), **{k: num(E[a].get(t, {}).get(b)) for k, (a, b) in pick.items()}} for t in E["cycles"]]
    return {"matches": sorted(out, key=lambda m: m["n"]), "teams": teams}


async def official(event: str) -> tuple:
    from web import tba
    ev, ms, teams = await asyncio.gather(tba.get_event(event), tba.get_event_matches(event), tba.get_event_teams(event))
    return ev, {m["key"]: m for m in ms}, {str(t["team_number"]): t.get("nickname") or "" for t in teams}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("events", nargs="+")
    ap.add_argument("--no-pictures", action="store_true", help="keep the pictures that are there")
    ap.add_argument("--team", default="5940", help="the home team the page opens on")
    a = ap.parse_args(argv)
    from dotenv import load_dotenv
    load_dotenv(REPO / ".env")
    OUT.mkdir(parents=True, exist_ok=True)
    data = {"team": a.team, "pic": [*PIC, COLS], "events": []}
    for event in a.events:
        ev, ms, names = asyncio.run(official(event))
        print(event, ev.get("name"))
        year = int(event[:4])
        body = event_2023(event, ms, not a.no_pictures) if year == 2023 else event_2026(event, ms)
        used = {t for m in body["matches"] for t in (*m["red"], *m["blue"])}
        data["events"].append({"key": event, "name": ev.get("name"), "year": year, "quals": sum(
            m["comp_level"] == "qm" for m in ms.values()), "names": {t: n for t, n in names.items() if t in used}, **body})
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":"), default=float))
    print(f"data.json {(OUT / 'data.json').stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
