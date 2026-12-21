#!/usr/bin/env python
"""Give the tracker each scored 2023 match's own camera calibrations.

    .venv/bin/python scripts/chargedup_epochs.py 2023gal [--dry-run]

The tracker takes, for each camera, the stored calibration version that covers a match
(the latest one starting at or before it). Cameras change during an event: the main
camera gets re-aimed (calibrate.main_aim) and corner cameras get moved or turned. For
every match `scripts/chargedup.py score` has seen, this saves a version starting at that
match for the main camera (turned to it) and for each corner camera (as the scorer solved
it from that match's grid tags), so tracking a match uses what fits it. Source method
"chargedup_match"; a match that has its versions already is left alone."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from web.chargedup import calibrate as C  # noqa: E402
from web.field import store  # noqa: E402

METHOD = "chargedup_match"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("event")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    cams = list(C.load_event(a.event)["cameras"])
    have = {(cam, v["start_match"]) for cam in cams for v in store.load_versions(a.event, cam)
            if (v.get("source") or {}).get("method") == METHOD}
    base = {cam: [v for v in store.load_versions(a.event, cam)
                  if (v.get("source") or {}).get("method") == "chargedup" and v["start_match"] is None][-1]["calibration"]
            for cam in cams}
    for p in sorted((REPO / "data" / "obs" / a.event).glob(f"{a.event}_qm*.pkl"), key=lambda p: int(p.stem.split("qm")[1])):
        key = p.stem
        if all((cam, key) in have for cam in cams):
            continue
        with open(p, "rb") as fh:
            obs = pickle.load(fh)
        clock, segs = obs["clock"], obs["segments"]
        video = REPO / "data" / "videos" / f"{key}.mp4"
        out = {}
        if video.exists():
            out["main"], moved = C.main_aim(a.event, video, base["main"], clock["start"] + 5, clock["end"] - 5)
        else:
            moved = None
        for cam in cams:
            if cam != "main" and segs.get(cam):
                first = segs[cam][0]
                out[cam] = first.cal if first.tags >= C.MIN_TAGS else base[cam]
        note = []
        for cam, cal in out.items():
            if (cam, key) in have:
                continue
            note.append(f"{cam} at {C.camera_xyz(cal).round(2).tolist()}")
            if not a.dry_run:
                store.save_version(a.event, cam, cal, start_match=key,
                                   label=f"{key}'s own" + (f" (main re-aimed {moved} px)" if cam == "main" and moved else ""),
                                   source={"method": METHOD})
        print(f"{key}: " + "; ".join(note), flush=True)


if __name__ == "__main__":
    main()
