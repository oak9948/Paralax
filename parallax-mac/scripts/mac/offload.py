#!/usr/bin/env python
"""Make room on a small Mac disk without deleting anything.

    .venv/bin/python scripts/mac/offload.py /Volumes/Drive/parallax [--loop]

1. A finished replay's hud.mp4 (~80 MB) moves to <dest>/replays/<id>/hud.mp4.
2. web/uploads/<video>.mp4, the app's copy of a match video, becomes a link to
   data/videos/<match>.mp4 when the two are byte for byte the same.
Each file is copied, compared byte for byte, and only then replaced by a link, in
one step, so its name always opens the video. --loop: again every 10 minutes."""
from __future__ import annotations

import argparse
import filecmp
import os
import shutil
import sqlite3
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def swap_for_link(path: Path, target: Path) -> None:
    tmp = path.with_suffix(".link")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp)
    os.replace(tmp, path)


def once(dest: Path) -> int:
    if not dest.parent.is_dir():
        print("drive missing: nothing moved", flush=True)
        return 0
    db = sqlite3.connect(f"file:{REPO / 'frc_scorer.db'}?mode=ro", uri=True)
    rows = db.execute("select id, match_key, source_video_path from replays where status='complete'").fetchall()
    db.close()
    freed = 0
    for rid, key, src in rows:
        if src and key:
            up, orig = Path(src), REPO / "data" / "videos" / f"{key}.mp4"
            if up.is_file() and not up.is_symlink() and orig.exists() and up.parent == REPO / "web" / "uploads":
                real = orig.resolve()
                if real != up.resolve() and up.stat().st_size == real.stat().st_size and filecmp.cmp(up, real, shallow=False):
                    size = up.stat().st_size
                    swap_for_link(up, real)
                    freed += size
                    print(f"{key}: upload copy -> link to {real}", flush=True)
        hud = REPO / "web" / "replays" / rid / "hud.mp4"
        if hud.is_file() and not hud.is_symlink() and time.time() - hud.stat().st_mtime > 600:
            out = dest / "replays" / rid / "hud.mp4"
            out.parent.mkdir(parents=True, exist_ok=True)
            size = hud.stat().st_size
            shutil.copy2(hud, out)
            if filecmp.cmp(hud, out, shallow=False):
                swap_for_link(hud, out)
                freed += size
                print(f"{key}: hud.mp4 -> {out}", flush=True)
            else:
                out.unlink(missing_ok=True)
    print(f"{time.strftime('%T')} freed {freed / 1e9:.2f} GB", flush=True)
    return freed


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--loop", action="store_true")
    a = ap.parse_args(argv)
    once(a.dest)
    while a.loop:
        time.sleep(600)
        once(a.dest)


if __name__ == "__main__":
    main()
