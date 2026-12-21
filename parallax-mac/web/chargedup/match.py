"""Analyse one 2023 match: every scored piece (what, where, when, who), both
charge stations at the end of auto and of the match, and a summary per team.

    result = analyse("2023cur_qm4", video, roster)

``official`` (The Blue Alliance's score breakdown) is only ever compared with
the result, never used to make it."""
from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from typing import Optional

import numpy as np

from web.chargedup import balance, calibrate, deduce, ledger, nodes, robots, scorebox, scorecheck, scoring
from web.chargedup import field as F
from web.chargedup.scorebox import match_seconds

AUTO_S, TELEOP_S = 15.0, 135.0
CUT_S = 2.5                            # the clock this far off its own count: video is missing there
MIN_COUNT = 6                          # readings (3 s) that must agree to be part of the count
SET_ASIDE = ("more likely a robot on the charge station than a piece: endgame, a floor spot the station hides "
             "from the corner camera, the colour of the alliance's bumpers, and no score box jump")
ROW_CODE = {name: code for code, name in F.ROW_NAMES.items()}
VERSION = 1


def _counts(rows: list) -> list:
    """[[(t, ends at)]]: runs of clock readings that count down together. ``rows``:
    [(video s, video s the reading says the match ends)]. Readings off the count are
    misreads, unless 3 in a row agree with each other: then the count jumped. A run
    that the count comes back from was misread too."""
    runs, odd = [], []
    for t, e in rows:
        if runs and abs(e - np.median([x for _t, x in runs[-1][-9:]])) <= CUT_S / 2:
            runs[-1].append((t, e))
            odd = []
            continue
        odd.append((t, e))
        if len(odd) >= 3 and np.ptp([x for _t, x in odd[-3:]]) <= CUT_S / 2:
            fresh, odd = odd[-3:], []
            back = next((k for k, r in enumerate(runs)
                         if abs(np.median([x for _t, x in fresh]) - np.median([x for _t, x in r])) <= CUT_S / 2), None)
            if back is None:
                runs.append(fresh)
            else:
                runs = runs[:back + 1]
                runs[-1] += fresh
    return runs


def match_clock(readings: list) -> Optional[dict]:
    """{"start", "auto_end", "teleop", "end"} in video seconds from the score
    box's clock, which counts 15..0, then 135..0. None when it was not read.

    Some official videos miss a stretch (the last 14 s of 2023gal quals 14 and 27):
    the count jumps there. ``end`` is when the clock itself gets to 0, and the missing
    stretches are listed in ``cuts``: [{"t": video s, "lost": match s not shown}]."""
    rows = [(r.t, r.clock) for r in readings if r.clock is not None]
    k = next((i for i, (_t, c) in enumerate(rows) if 16 <= c <= 135
              and sum(16 <= d <= 135 for _u, d in rows[i:i + 5]) >= 3), None)
    if k is None or sum(16 <= c <= 135 for _t, c in rows) < 10:
        return None
    runs = _chain([r for r in _counts([(t, t + c) for t, c in rows[k:] if 0 < c < TELEOP_S])   # it waits at 135
                   if len(r) >= MIN_COUNT])
    if not runs:
        return None
    teleop = _ends(runs[0], rows) - TELEOP_S
    cuts = [{"t": round((a[-1][0] + b[0][0]) / 2, 2), "lost": round(_ends(a) - _ends(b), 1)}
            for a, b in zip(runs, runs[1:])]

    end, t_last = _ends(runs[-1], rows), runs[-1][-1][0]
    for i, (t, c) in enumerate(rows):    # did it jump straight to 0, and stay there?
        soon = [d for u, d in rows[i:] if u <= t + 3.0]
        if t > t_last and c == 0 and len(soon) >= 3 and not any(soon):
            if t < end - CUT_S:
                cuts.append({"t": round((t_last + t) / 2, 2), "lost": round(end - t, 1)})
                end = t
            break

    autos = [(t - (AUTO_S - c), c) for t, c in rows[:k] if 1 <= c <= 15]
    near = [x for x, _c in autos if 10 <= teleop - x <= 25]      # the clock also waits at 15
    if near:
        start = float(np.median(near))
    else:
        start, count = teleop - AUTO_S - 3.0, [x for x, c in autos if c < 15][-9:]
        if len(count) >= 3 and np.ptp(count) <= CUT_S:           # part of auto is missing
            start = float(np.median(count))
            cuts.insert(0, {"t": round(rows[k][0], 2), "lost": round(start + AUTO_S + 3.0 - teleop, 1)})
    out = {"start": round(start, 2), "auto_end": round(start + AUTO_S, 2),
           "teleop": round(teleop, 2), "end": round(end, 2)}
    return {**out, "cuts": cuts} if cuts else out


def _chain(runs: list) -> list:
    """The runs of _counts() that fit one match: missing video only ever brings the end
    nearer, by CUT_S or more. The choice with the most readings."""
    best: list = []                      # per run: (readings, the chain up to it)
    for i, r in enumerate(runs):
        n, chain = max([b for j, b in enumerate(best) if _ends(r) <= _ends(runs[j]) - CUT_S],
                       key=lambda b: b[0], default=(0, []))
        best.append((n + len(r), chain + [r]))
    return max(best, key=lambda b: b[0])[1] if best else []


def _ends(run: list, rows: Optional[list] = None) -> float:
    """When a run of _counts() says the match ends. With ``rows``, from its readings of
    16 s and more when there are enough (the digits read best)."""
    left = dict(rows or ())
    big = [e for t, e in run if left.get(t, 0) >= 16]
    return float(np.median(big if len(big) >= 5 else [e for _t, e in run]))


def tracker_rows(meta: Optional[dict], fps: float) -> list:
    """[(video s, team, (x, y))] of the robots in a replay's meta.json. One without
    a name has the team "?red" or "?blue"."""
    out = []
    for f in (meta or {}).get("frames") or []:
        n = f.get("frame_num")
        for r in f.get("robots") or []:
            p = r.get("field_pos")
            al = r.get("alliance") or {"R": "red", "B": "blue"}.get(str(r.get("slot") or "")[:1])
            team = str(r["team_number"]) if r.get("team_number") else f"{scoring.UNNAMED}{al}" if al else None
            if n is not None and team and p and p[0] is not None:
                out.append((n / fps, team, (float(p[0]), float(p[1]))))
    return out


def observe(match_key: str, video, roster: dict, device: Optional[str] = None,
            corner_pass=None, log=print) -> dict:
    """Everything that is seen in the video itself: the clock, the pieces on the
    grids, the robots in the corner views and the charge stations.
    ``roster``: {"red": [teams], "blue": [teams]} (numbers as strings);
    ``corner_pass``: a robots.CornerPass to reuse."""
    from web.field import store
    from web.field.match_order import select_epoch
    event, t_begin = match_key.split("_")[0], time.time()
    ev = calibrate.load_event(event)
    crops = {n: tuple(c["crop"]) for n, c in ev["cameras"].items()}
    masks = {n: [tuple(m) for m in c["masks"]] for n, c in ev["cameras"].items()}

    stages, last = {}, [time.time()]

    def done(name):
        now = time.time()
        stages[name], last[0] = round(now - last[0], 1), now

    box = scorebox.read_match(video)
    done("score box")
    clock = match_clock(box["readings"])
    if clock is None:
        raise RuntimeError(f"{match_key}: the score box's clock was not found")
    t0, t1 = max(0.0, clock["start"] - 2), clock["end"] + 5
    log(f"[chargedup] {match_key}: match {clock['start']:.1f}-{clock['end']:.1f} s")

    segs, looks, tags, bases = {}, {}, {}, {}
    for cam in (*nodes.VIEW.values(), "main"):
        versions = [v for v in store.load_versions(event, cam)
                    if (v.get("source") or {}).get("method") == "chargedup"]
        base = select_epoch(versions, match_key) if versions else None
        if base is None:
            raise RuntimeError(f"no 2023 calibration for {event}/{cam}: run "
                               f"scripts/chargedup.py calibrate {event} <video>")
        bases[cam] = base["calibration"]
    bases["main"], main_moved = calibrate.main_aim(event, video, bases["main"], clock["start"] + 5, clock["end"] - 5)
    if main_moved is None or main_moved >= calibrate.REAIM_PX:
        log("[chargedup] the main camera was " + ("not compared with the event's calibration" if main_moved is None else
            f"re-aimed: the field moved {main_moved:.0f} px in its picture, calibration turned to match"))
    behind = {}
    for al, cam in nodes.VIEW.items():          # floor spots robots on the charge station hide
        try:
            behind[al] = nodes.behind_station(bases[cam], al, calibrate.camera_xyz(bases[cam]))
        except Exception as e:                   # no rule then: nothing is set aside
            log(f"[chargedup] {al}: spots behind the charge station not worked out ({e})")
            behind[al] = []

    def corner(cam):                     # each corner camera on its own core: the same work
        seg = calibrate.follow(video, crops[cam], bases[cam], t0, t1)
        return seg, [calibrate.empty_field(video, crops[cam], max(s.t0, clock["start"]), min(s.t1, clock["end"]))
                     for s in seg]

    with ThreadPoolExecutor(len(nodes.VIEW)) as ex:
        for cam, (seg, look) in zip(nodes.VIEW.values(), ex.map(corner, nodes.VIEW.values())):
            segs[cam], looks[cam], tags[cam] = seg, look, [s.tags for s in seg]
    segs["main"] = [calibrate.Segment(0.0, 1e9, bases["main"], 0)]   # no tag is big enough to decode there
    done("cameras")
    log(f"[chargedup] grid tags decoded: {tags}")
    blind = {cam for cam, v in tags.items() if not any(v)}       # turned away from its grid (2023gal qm34)
    for cam in sorted(blind):
        log(f"[chargedup] {cam} never saw a grid tag: its grid is watched in the main view")
    if any(len(v) > 1 for v in tags.values()):
        log("[chargedup] a corner camera was knocked during the match: calibrated before and after")

    side_s = {}

    def grids_and_stations():            # the processor's work, while the robot pass keeps the GPU busy
        a = time.time()
        side_s["traces"] = nodes.watch_segments(video, {c: s for c, s in segs.items() if c not in blind}, crops, t0,
                                                clock["end"] + 2)
        fl = nodes.fills(side_s["traces"], clock["start"])
        b = time.time()
        st = balance.watch_segments(video, segs, crops, masks, looks, t0, t1)
        side_s["grids"], side_s["charge stations"] = round(b - a, 1), round(time.time() - b, 1)
        return fl, st

    with ThreadPoolExecutor(1) as ex:
        side = ex.submit(grids_and_stations)
        log("[chargedup] watching the grids and charge stations; reading robots in the corner views")
        cp = corner_pass or robots.CornerPass(device)
        seen = cp.run(video, segs, crops, roster, t0, t1, masks=masks)
        seen = [s for s in seen if s.cam not in blind]           # where its robots are is not known
        done("robots")
        fills, stations = side.result()
    traces = side_s.pop("traces")
    stages.update({f"{k} (beside robots)": v for k, v in side_s.items()})
    done("waiting for grids")
    log(f"[chargedup] {len(fills)} pieces on the grids")
    close = []
    for k, p in (("auto_end", "auto"), ("end", "endgame")):
        now = {cam: calibrate.at(seg, clock[k]) for cam, seg in segs.items()}
        close += cp.close_ups(video, now, crops, roster, [clock[k] + d for d in balance.CLOSE_UP_S[p]])
    done("close-ups")
    return {"stages": stages, "match_key": match_key, "roster": roster, "clock": clock, "fills": fills, "close": close,
            "stations": stations, "tracks": scoring.link(seen), "grid_tags": tags,
            "corner_pictures": len(seen), "seconds": time.time() - t_begin, "behind_station": behind,
            "traces": traces, "segments": segs, "seen": seen,     # all of it, to try rules on without the video
            "main_moved_px": main_moved,
            "clock_rows": [(r.t, r.clock) for r in box["readings"] if r.clock is not None],
            "score_box": {al: scorebox.steps(box["readings"], al) for al in ("red", "blue")}}


def conclude(obs: dict, rows: Optional[list] = None, official: Optional[dict] = None) -> dict:
    """The match's result (JSON-ready). ``rows``: tracker_rows() of the main
    tracker, which also sees the robots the corner views miss."""
    clock, tracks, roster, rows = obs["clock"], obs["tracks"], obs["roster"], rows or []
    tracks = copy.deepcopy(tracks)           # obs stays as it was seen
    deduced = deduce.name_tracks(tracks, rows, roster)
    fills, spot = obs["fills"], lambda f: [f.alliance, F.ROW_NAMES[f.row], nodes.tba_column(f.alliance, f.col) + 1, f.piece]
    paid_floor: set = set()
    if obs.get("traces"):
        dark = ledger.dark(obs["traces"], clock)
        paid_floor = ledger.paid(fills, obs.get("score_box"), clock, dark)
        fills = ledger.settle(fills, obs.get("score_box"), clock, dark)
    paid = {"added": [spot(f) for f in fills if f not in obs["fills"]],
            "dropped": [spot(f) for f in obs["fills"] if f not in fills]}
    pieces = scoring.score_pieces(fills, tracks, clock["start"], clock["teleop"], rows, roster)
    for p in pieces:
        p.match_s = match_seconds(clock, p.fill.t)
    behind, set_aside = obs.get("behind_station") or {}, []
    if any(behind.values()):
        draft = {"pieces": [p.public() for p in pieces], "clock": clock, "score_box": obs["score_box"],
                 "behind_station": behind, "paid_floor": sorted(paid_floor)}
        drop = set(scorecheck.lookalikes(draft))
        set_aside = [dict(draft["pieces"][i], reason=SET_ASIDE) for i in sorted(drop)]
        pieces = [p for i, p in enumerate(pieces) if i not in drop]
    rows = [r for r in rows if not r[1].startswith(scoring.UNNAMED)]
    balances = [balance.assess(obs["stations"][al], period, clock[k], tracks, rows,
                               obs.get("close"), roster[al], (obs.get("score_box") or {}).get(al), obs.get("segments"),
                               scorebox.video_second(clock, balance.LAST_SEEN_S) if period == "endgame" else None)
                for al in ("red", "blue") for period, k in (("auto", "auto_end"), ("endgame", "end"))]
    out = {"version": VERSION, "match_key": obs["match_key"], "clock": clock, "roster": roster,
           "pieces": [p.public() for p in pieces], "balance": [b.public() for b in balances],
           "left_community": mobility(tracks, rows, roster, clock),
           "links": {al: links_of(pieces, al) for al in ("red", "blue")},
           "score_box": obs["score_box"], "grid_tags": obs["grid_tags"],
           "corner_pictures": obs["corner_pictures"], "tracker_used": bool(rows), "deduced_robots": deduced,
           "seconds": round(obs["seconds"], 1), "stages": obs.get("stages"),
           "behind_station": behind, "set_aside": set_aside, "by_score_box": paid}
    out["teams"] = per_team(out)
    if official:
        out["official"] = compare(out, official)
    return out


def revise(res: dict, official: Optional[dict] = None, behind: Optional[dict] = None) -> dict:
    """A saved result (a copy) with the rules that need no video applied again:
    pieces more likely a robot on the charge station are set aside
    (scorecheck.lookalikes), then links, teams and the comparison with
    ``official`` are worked out again. ``behind``: nodes.behind_station() per
    alliance, for a result made before it was kept. Applied once: a result that
    already has its set-aside pieces keeps them."""
    res = copy.deepcopy(res)
    if behind is not None and not res.get("behind_station"):
        res["behind_station"] = behind
    if "set_aside" not in res:
        drop = set(scorecheck.lookalikes(res))
        res["set_aside"] = [dict(res["pieces"][i], reason=SET_ASIDE) for i in sorted(drop)]
        if drop:
            res["pieces"] = [p for i, p in enumerate(res["pieces"]) if i not in drop]
            res["links"] = {al: scoring.links({(ROW_CODE[p["row"]], p["column"] - 1) for p in res["pieces"]
                                               if p["alliance"] == al}) for al in ("red", "blue")}
            res["teams"] = per_team(res)
    unsure = [i for i, b in enumerate(res["balance"]) if b["state"] == "unclear" and b["docked"]]
    for i in unsure:                      # balance.assess(): docked stations end level 85% of the time
        b = res["balance"][i]
        res["balance"][i] = balance.Balance(b["alliance"], b["period"], "level", b["sure"], dict(b["looks"]),
                                            list(b.get("hidden") or []), True).public()
    if unsure:
        res["teams"] = per_team(res)
    if official:
        res["official"] = compare(res, official)
    return res


def analyse(match_key: str, video, roster: dict, meta: Optional[dict] = None,
            official: Optional[dict] = None, fps: float = 30.0, **kw) -> dict:
    """observe() + conclude() in one go; ``meta``: the tracker's replay."""
    return conclude(observe(match_key, video, roster, **kw), tracker_rows(meta, fps), official)


def links_of(pieces: list, alliance: str) -> int:
    return scoring.links({(p.fill.row, nodes.tba_column(alliance, p.fill.col)) for p in pieces
                          if p.fill.alliance == alliance})


def mobility(tracks: list, rows: list, roster: dict, clock: dict) -> dict:
    """{team: True} for robots seen clear of their community during auto, None for
    the others: not seen leaving is no sign of staying. The corner views lose a
    robot once it is out in the field, and one seen in its community for 90% of
    auto had still left 43% of the time (2023cur); "left" was right 187 of 192."""
    al_of = {t: al for al, ts in roster.items() for t in ts}
    far = defaultdict(int)
    limit = F.COMMUNITY_X[1] + 0.6

    def look(t, team, xy):
        if clock["start"] < t <= clock["auto_end"] + 0.5 and team in al_of:
            if F.from_wall(al_of[team], xy[0]) > limit:
                far[team] += 1

    for tr in tracks:
        p = tr.probs
        if p and max(p.values()) > 0.9:
            team = max(p, key=p.get)
            for s in tr.rows:
                look(s.t, team, s.xy)
    for t, team, xy in rows:
        look(t, team, xy)
    return {t: True if far[t] >= 2 else None for t in al_of}


def per_team(res: dict) -> dict:
    """{team: what it scored and how it balanced}."""
    out = {}
    for al, teams in res["roster"].items():
        for t in teams:
            mine = sorted((p for p in res["pieces"] if p["team"] == t), key=lambda p: p["video_s"])
            tele = [p["match_s"] for p in mine if p["period"] == "teleop"]
            gaps = np.diff(tele) if len(tele) > 1 else []
            count = lambda **k: sum(all(p[a] == b for a, b in k.items()) for p in mine)
            bal = {b["period"]: ("engaged" if b["engaged"] else "docked") if t in b["docked"] else "no"
                   for b in res["balance"] if b["alliance"] == al}
            out[t] = {"alliance": al, "pieces": len(mine), "auto": count(period="auto"),
                      "teleop": count(period="teleop"), "cones": count(piece="cone"),
                      "cubes": count(piece="cube"), "high": count(row="high"), "mid": count(row="mid"),
                      "low": count(row="low"), "points": sum(p["points"] for p in mine),
                      "cycle_s": round(float(np.median(gaps)), 1) if len(gaps) else None,
                      "left_community": res["left_community"].get(t) or None,     # True or unknown
                      "auto_balance": bal.get("auto", "no"), "endgame_balance": bal.get("endgame", "no"),
                      "unsure": sum(p["sure"] < scoring.SURE_SHARE for p in mine)}
    return out


def compare(res: dict, official: dict) -> dict:
    """What The Blue Alliance recorded against what was seen. ``official``: a TBA
    match (its ``score_breakdown`` and ``alliances``)."""
    sb = official.get("score_breakdown") or {}
    out = {"node_right": 0, "node_total": 0, "node_wrong": [], "dock_right": 0, "dock_total": 0,
           "dock_wrong": [], "level_right": 0, "level_total": 0, "alliances": {}}
    code = {"low": "B", "mid": "M", "high": "T"}
    for al in ("red", "blue"):
        b = sb.get(al)
        if not b:
            continue
        for period, key in (("auto", "autoCommunity"), ("match", "teleopCommunity")):
            got = {(code[p["row"]], p["column"] - 1): p["piece"] for p in res["pieces"]
                   if p["alliance"] == al and (period == "match" or p["period"] == "auto")}
            if period == "match":
                for r in F.ROWS:
                    for c in range(F.COLUMNS):
                        want = {"Cone": "cone", "Cube": "cube"}.get(b[key][r][c])
                        out["node_total"] += 1
                        if got.get((r, c)) == want:
                            out["node_right"] += 1
                        else:
                            out["node_wrong"].append([al, F.ROW_NAMES[r], c + 1, want, got.get((r, c))])
            n = sum(v != "None" for r in F.ROWS for v in b[key][r])
            out["alliances"].setdefault(al, {})[f"{period}_pieces"] = [len(got), n]
        teams = [str(k)[3:] for k in official["alliances"][al]["team_keys"]]
        for period, key, bridge in (("auto", "autoChargeStationRobot", "autoBridgeState"),
                                    ("endgame", "endGameChargeStationRobot", "endGameBridgeState")):
            seen = next(x for x in res["balance"] if x["alliance"] == al and x["period"] == period)
            want = {t for i, t in enumerate(teams, 1) if b.get(f"{key}{i}") == "Docked"}
            for t in teams:
                ok = (t in seen["docked"]) == (t in want)
                out["dock_total"] += 1
                out["dock_right"] += ok
                if not ok:
                    out["dock_wrong"].append([al, period, t, "docked" if t in want else "not docked"])
            if want:
                out["level_total"] += 1
                out["level_right"] += (seen["state"] == "level") == (b.get(bridge) == "Level")
        out["alliances"][al]["links"] = [res["links"][al], len(b.get("links") or [])]
        mob = {t for i, t in enumerate(teams, 1) if b.get(f"mobilityRobot{i}") == "Yes"}
        said = [t for t in teams if res["left_community"].get(t)]       # seen leaving
        out["alliances"][al]["left_community_right"] = sum(t in mob for t in said)
        out["alliances"][al]["left_community_said"] = len(said)
    return out
