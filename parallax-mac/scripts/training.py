#!/usr/bin/env python
"""Cut short flipbooks of the 2023 moments Parallax is unsure about, for a person
to answer on web/static/training/index.html.

    .venv/bin/python scripts/training.py 2023cur            # every scored match not cut yet

Three kinds of question: who scored a piece, what is on a spot, and which floor
spot got a piece when the score rose by 2 and nothing was seen."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
OUT = REPO / "web" / "static" / "training"
W, H, FRAMES = 480, 300, 8
PER_MATCH = {"who": 4, "spot": 4, "floor": 2}


def questions(res: dict) -> list:
    from web.chargedup import scorecheck
    chk, P, q = scorecheck.match_check(res), res["pieces"], []
    key = res["match_key"]
    sid = lambda p: f"{p['alliance']}-{p['row']}-{p['column']}"
    who = sorted((p for p in P if (p["team"] is None or p["sure"] < 0.8) and p["match_s"] >= 0), key=lambda p: p["sure"])
    for p in who[:PER_MATCH["who"]]:
        q.append({"id": f"{key}-who-{sid(p)}", "kind": "who", "al": p["alliance"], "row": p["row"], "col": p["column"],
                  "piece": p["piece"], "v": p["video_s"], "said": p["team"], "opts": res["roster"][p["alliance"]]})
    spots = []
    for al, row, col, want, got in (res.get("official") or {}).get("node_wrong", []):
        at = next((p["video_s"] for p in P if (p["alliance"], p["row"], p["column"]) == (al, row, col)), None)
        spots.append((al, row, col, got, at))
    for al in chk:
        spots += [(al, P[i]["row"], P[i]["column"], P[i]["piece"], P[i]["video_s"])
                  for i in chk[al]["unconfirmed"] if P[i]["row"] == "low"]
    used = set()
    for al, row, col, got, at in spots:
        if (al, row, col) in used or len(used) >= PER_MATCH["spot"]:
            continue
        used.add((al, row, col))
        q.append({"id": f"{key}-spot-{al}-{row}-{col}", "kind": "spot", "al": al, "row": row, "col": col,
                  "v": at + 1.5 if at else res["clock"]["end"] - 2.0, "said": got})
    n = 0
    for al in chk:
        for t, d in chk[al]["unexplained"]:
            if d == 2 and n < PER_MATCH["floor"]:
                n += 1
                q.append({"id": f"{key}-floor-{al}-{int(t)}", "kind": "floor", "al": al, "v": t - 1.8, "said": None})
    for x in q:
        x.update(match=int(key.split("qm")[1]), t=max(0, round(x["v"] - res["clock"]["start"])))
    return q


def cut(res: dict, qs: list, video: Path) -> None:
    import cv2
    import numpy as np
    from web.chargedup import calibrate as C, field as F, nodes as N
    from web.field import store
    event = res["match_key"].split("_")[0]
    cv2.setNumThreads(2)
    ev, segs, code = C.load_event(event), {}, {"low": "B", "mid": "M", "high": "T"}
    for cam in N.VIEW.values():
        vs = [v for v in store.load_versions(event, cam) if (v.get("source") or {}).get("method") == "chargedup"]
        segs[cam] = C.follow(video, ev["cameras"][cam]["crop"], vs[-1]["calibration"],
                             res["clock"]["start"] - 2, res["clock"]["end"] + 2)
    cap = cv2.VideoCapture(str(video))
    sheets = []
    for i, q in enumerate(qs):
        q["at"] = [i, len(qs)]                  # its column on the match's sheet
        cam = N.VIEW[q["al"]]
        x, y, w, h = ev["cameras"][cam]["crop"]
        cal = C.at(segs[cam], q["v"])
        left, right = (0, 772) if cam == "corner_left" else (145, w)     # the score box covers the rest
        spot = lambda row, col, piece: cal.field_to_image(F.node_xyz(q["al"], code[row], N.tba_column(q["al"], col - 1), piece))
        if q["kind"] == "floor":
            marks = [(c, spot("low", c, "cube")) for c in range(1, 10)]
            cw = right - left
        else:
            marks = [(None, spot(q["row"], q["col"], q.get("piece") or "cube"))]
            cw = 520 if q["kind"] == "who" else 300
        ch = min(h, int(cw * H / W))
        cw = int(ch * W / H)
        u, v = np.mean([m[1] for m in marks], axis=0)
        x0 = int(np.clip(u - cw / 2, left, max(left, right - cw)))
        y0 = int(np.clip(v - ch * 0.5, 0, h - ch))
        sheet = []
        a, b = {"who": (-3.0, 1.5), "spot": (-3.0, 3.0), "floor": (-4.0, 2.0)}[q["kind"]]
        a = max(a, res["clock"]["start"] + 0.2 - q["v"])          # not the video's intro
        for off in np.linspace(a, max(b, a + 3.0), FRAMES):
            cap.set(cv2.CAP_PROP_POS_MSEC, (q["v"] + off) * 1000)
            ok, f = cap.read()
            view = f[y + y0:y + y0 + ch, x + x0:x + x0 + cw] if ok else np.zeros((ch, cw, 3), np.uint8)
            pic = cv2.resize(view, (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_CUBIC)
            for name, (a, b) in marks:
                p = (int((a - x0) * W / cw), int((b - y0) * H / ch))
                if name is None:
                    cv2.circle(pic, p, 26 if q["kind"] == "who" else 46, (40, 220, 60), 2, cv2.LINE_AA)
                else:
                    for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                        cv2.putText(pic, str(name), (p[0] - 7, p[1] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, th, cv2.LINE_AA)
            sheet.append(pic)
        sheets.append(np.vstack(sheet))
    if sheets:
        cv2.imwrite(str(OUT / f"m{qs[0]['match']}.webp"), np.hstack(sheets), [cv2.IMWRITE_WEBP_QUALITY, 62])
    cap.release()


def main() -> None:
    event, limit = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 999
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "questions.json"
    data = json.loads(f.read_text()) if f.is_file() else {"size": [W, H, FRAMES], "questions": []}
    have = {q["match"] for q in data["questions"]}
    from web.chargedup import summary
    for res in summary.results(event, REPO / "web" / "replays"):
        n = int(res["match_key"].split("qm")[1])
        video = REPO / "data" / "videos" / f"{res['match_key']}.mp4"
        if n in have or limit <= 0 or not video.is_file():
            continue
        qs = questions(res)
        cut(res, qs, video)
        data["questions"] += qs
        f.write_text(json.dumps(data, separators=(",", ":")))
        limit -= 1
        print(res["match_key"], len(qs), flush=True)


if __name__ == "__main__":
    main()
