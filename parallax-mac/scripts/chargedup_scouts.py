#!/usr/bin/env python
"""Parallax's 2023 results against a team's hand scouting, robot by robot.

    .venv/bin/python scripts/chargedup_scouts.py 2023cur scouting.csv [--by-team]

The Blue Alliance records what each alliance scored, not which robot scored it. A
scouting sheet does: one row per robot per match, with its cubes and cones by row in
auto and teleop (BREAD's 2023 columns: "AUTO Cubes in HIGH" .. "TELE CONES IN LOW",
"Mobility", "Charge Station auto", "Charge station endgame"). Scouts make mistakes too,
so a robot is judged only where its alliance's scouts add up to what The Blue Alliance
recorded: in every row and piece type (--agree rows), or in number (--agree count, the
default: scouts often put a piece in the wrong row, rarely miss one).

Per robot, the smaller of the scouts' count and Parallax's is the pieces it got right.
Recall: those over every piece the scouts saw. Precision: over every piece Parallax gave
a robot. Recall alone rewards naming every piece: giving the pieces nobody was seen
scoring to a random robot of the alliance raises it as much as a good rule does, and
lowers precision. The mean miss per robot counts both ways. The sheet holds people's
names, so keep it out of the repository."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROWS = {"high": "high", "mid": "mid", "low": "low"}


def norm(h: str) -> str:
    return " ".join(h.lower().split())


def scouted(path: Path) -> dict:
    """{(match number, team): Counter((period, piece, row) -> n)} and extra fields."""
    out: dict = {}
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    head = [norm(h) for h in rows[0]]
    col = {h: i for i, h in enumerate(head)}
    for r in rows[1:]:
        get = lambda name: r[col[name]].strip() if name in col and col[name] < len(r) else ""
        try:
            m, team = int(float(get("match"))), str(int(float(get("team"))))
        except ValueError:
            continue
        if get("bad data").lower() in ("true", "yes", "1", "x"):
            continue
        c = Counter()
        for period, tag in (("auto", "auto"), ("teleop", "tele")):
            for piece in ("cube", "cone"):
                for row in ROWS:
                    name = f"{tag} {piece}s in {row}"
                    try:
                        c[period, piece, row] += int(float(get(name) or 0))
                    except ValueError:
                        pass
        out.setdefault((m, team), []).append({"pieces": c, "mobility": get("mobility"),
                                             "auto_cs": get("charge station auto"),
                                             "end_cs": get("charge station endgame")})
    return out


def ours(event: str) -> dict:
    """{(match number, team): Counter}, {match number: result}: the results the explorer
    shows (summary.results)."""
    sys.path.insert(0, str(REPO))
    from web.chargedup import summary              # a tracked match's result, with its tracker's robots, when there is one
    per, res = {}, {}
    for r in summary.results(event, REPO / "web" / "replays"):
        n = int(r["match_key"].split("_qm")[1])
        res[n] = r
        for al, teams in r["roster"].items():
            for t in teams:
                per[n, t] = Counter()
        for p in r["pieces"]:
            if p["team"]:
                per[n, p["team"]][p["period"], p["piece"], p["row"]] += 1
    return per, res


def official(event: str) -> dict:
    tba = REPO / "data" / "obs" / event / "tba.json"
    return {int(m["key"].split("_qm")[1]): m for m in json.loads(tba.read_text()) if m["comp_level"] == "qm"}


def alliance_counts(sb: dict) -> Counter:
    """Pieces The Blue Alliance recorded: (piece, row) -> n."""
    c = Counter()
    for code, row in (("T", "high"), ("M", "mid"), ("B", "low")):
        for v in sb["teleopCommunity"][code]:
            if v in ("Cone", "Cube"):
                c[v.lower(), row] += 1
    return c


def compare(event: str, sheet: Path, agree: str = "count") -> tuple:
    """(totals, per team) of Parallax against the scouting sheet: see the module's doc."""
    sc, (per, res), off = scouted(sheet), ours(event), official(event)
    t = Counter()
    team_t: dict = defaultdict(Counter)
    for n, r in sorted(res.items()):
        m = off.get(n)
        if not m:
            continue
        for al, teams in r["roster"].items():
            got = {tm: sc.get((n, tm)) for tm in teams}
            t["robot_matches"] += len(teams)
            if any(v is None or len(v) != 1 for v in got.values()):
                t["missing_or_double"] += len(teams)
                continue
            total = Counter()
            for tm in teams:
                for (period, piece, row), k in got[tm][0]["pieces"].items():
                    total[piece, row] += k
            want = alliance_counts(m["score_breakdown"][al])
            if (total != want) if agree == "rows" else (sum(total.values()) != sum(want.values())):
                t["scouts_disagree_with_tba"] += len(teams)
                continue
            t["robot_matches_checked"] += len(teams)
            ours_al = sum(sum(per.get((n, tm), Counter()).values()) for tm in teams)
            alliance_pieces = sum(want.values())
            unnamed = sum(1 for p in r["pieces"] if p["alliance"] == al and not p["team"])
            t["alliance_pieces"] += alliance_pieces
            t["ours_named"] += ours_al
            t["ours_unnamed"] += unnamed
            for tm in teams:
                s, o = got[tm][0]["pieces"], per.get((n, tm), Counter())
                right = sum(min(k, o[key]) for key, k in s.items())
                loose = min(sum(s.values()), sum(o.values()))           # count right, any row or type
                t["scouted"] += sum(s.values())
                t["right"] += right
                t["right_count"] += loose
                t["exact_robot"] += sum(s.values()) == sum(o.values())
                t["abs_err"] += abs(sum(s.values()) - sum(o.values()))
                team_t[tm]["scouted"] += sum(s.values())
                team_t[tm]["right"] += right
                team_t[tm]["matches"] += 1
                team_t[tm]["abs_err"] += abs(sum(s.values()) - sum(o.values()))
    return t, team_t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--by-team", action="store_true")
    ap.add_argument("--agree", choices=("count", "rows"), default="count")
    a = ap.parse_args(argv)
    t, team_t = compare(a.event, a.csv, a.agree)
    n = t["robot_matches_checked"]
    print(f"robot-matches: {t['robot_matches']} with results; {n} checked "
          f"({t['scouts_disagree_with_tba']} left out: the scouts' alliance total differs from The Blue Alliance; "
          f"{t['missing_or_double']} not scouted once)")
    if not n:
        return
    print(f"pieces scored by these alliances: {t['alliance_pieces']}; Parallax named a robot for {t['ours_named']} "
          f"and left {t['ours_unnamed']} unnamed")
    named = t["ours_named"]
    print(f"recall, pieces credited to the right robot:      {t['right_count']}/{t['scouted']} = {t['right_count'] / t['scouted']:.1%}")
    print(f"precision, pieces it credited that were right:   {t['right_count']}/{named} = {t['right_count'] / max(1, named):.1%}")
    print(f"recall with the right type, row and period too:  {t['right']}/{t['scouted']} = {t['right'] / t['scouted']:.1%}")
    print(f"mean miss {t['abs_err'] / n:.2f} pieces a robot-match; robots with exactly the scouts' count: "
          f"{t['exact_robot']}/{n} = {t['exact_robot'] / n:.1%}")
    if a.by_team:
        for tm, v in sorted(team_t.items(), key=lambda kv: kv[1]["right"] / max(1, kv[1]["scouted"])):
            if v["scouted"]:
                print(f"  {tm:>5}: {v['right']}/{v['scouted']} right in {v['matches']} matches, mean miss {v['abs_err'] / v['matches']:.2f}")


if __name__ == "__main__":
    main()
