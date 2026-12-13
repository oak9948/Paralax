# Running Parallax on an Apple Silicon Mac (Mac mini M4)

Team 2102 built this for Linux with an NVIDIA card. This version also runs on
an Apple Silicon Mac (tested target: Mac mini M4). The models run on the Mac's
GPU through PyTorch's MPS (Metal) backend. On an NVIDIA machine nothing
changes: CUDA is still picked first.

## What's different on a Mac

| | NVIDIA (upstream) | Mac |
|---|---|---|
| Tracker | SAM 3 | **SAM 2.1** (`small` by default). SAM 3's code hard-codes CUDA in about 60 places, so it can't run on a Mac. When SAM 3 is selected without CUDA, the app now switches to SAM 2 by itself instead of dropping to the basic Kalman tracker. |
| Detectors (YOLO / RT-DETR) | CUDA | MPS (ultralytics never picks MPS by itself; `web/devices.py` makes it the default) |
| Digit reader, robot embedder, keypoints, fuel-launch net | CUDA, fp16 | MPS, fp32 |
| Bumper reader | Local Gemma 4 FRC Judge, 4-bit or bf16 | Local FRC Judge in bf16 on MPS (about 15 GB, so 24 GB+ Macs), **or** hosted TypeSafe Jev |
| Tracking frame rate | 10 fps | 5 fps (`MAC_TRACK_FPS` to change) |

Measured on a 16 GB M4: about 22 minutes a match. See the table at the bottom and [`ARC-RESULTS.md`](ARC-RESULTS.md).

## Memory: which Mac mini M4 you have matters

The GPU and CPU share the same memory.

- **16 GB:** works. Without any token, 2102's local digit reader still names most robots (about 80% of tracked time).
  For best results add the **hosted Jev reader** (needs a `JEV_TYPESAFE_API_TOKEN`; about $8 per whole
  event in 2102's numbers). The local reader (about 15 GB) won't fit next to the app.
- **24 GB:** the local reader fits if nothing else big is open. The app pauses it while tracking (`JUDGE_PHASE_EXCLUSIVE=1`).
- **32 GB:** local reader, no API costs for bumper reads.

The installer picks automatically: local reader at 32 GB and up. Use `--judge` / `--no-judge` to choose yourself.

## Install (about 20-40 min, mostly downloads)

You need [Homebrew](https://brew.sh) and macOS 14 or newer.

```bash
git clone https://github.com/oak9948/claude-do-whatever-you-want.git
cd claude-do-whatever-you-want/parallax-mac
scripts/mac/install.sh            # or --judge / --no-judge
```

The model weights in this repo are Git LFS pointers that download from 2102's repo
(see `.lfsconfig` at the repo root). If the clone left them as tiny pointer files, the installer runs
`git lfs pull` for you.

The installer:
1. `brew install`s git-lfs, ffmpeg, tesseract, uv and deno (deno lets yt-dlp get 720p/1080p from YouTube).
2. Builds `.venv` with the same pinned packages as 2102's cloud servers, using the macOS torch wheels instead of
   the CUDA ones. Every pin was checked to resolve for macOS arm64.
3. Downloads SAM 2.1 `small` and `tiny` from Meta, plus DINOv3, EasyOCR and the YOLO person model.
4. Optionally builds `.venv-gemma4` for the local reader and downloads Gemma 4 E4B (about 16 GB).
5. Creates `.env` from `.env.example`.

Then put your keys in `.env`:

| Key | Needed? |
|---|---|
| `TBA_API_KEY` | Yes: schedules, rosters and match video links. https://www.thebluealliance.com/account |
| `JEV_TYPESAFE_API_TOKEN` | Only without the local reader |
| `HF_TOKEN` | Not on a Mac (only SAM 3 needs it) |

## Check, then run

```bash
.venv/bin/python scripts/mac/doctor.py     # every piece on the GPU, with timings
scripts/mac/start.sh                       # http://localhost:8004 (log: /tmp/frc-vision-dev.log)
scripts/mac/stop.sh
```

`doctor.py` checks the tools, weights, keys and device, then times the main detector, the digit reader,
the embedder and the SAM 2 image encoder on the GPU. Fix anything it marks FAIL before running a match.

Then follow "Scouting an event" in the README: load `2026cur`, confirm the calibration at
`/calibrate`, run `qm8` (2102's benchmark match), and time it.

## Settings for the Mac

Export any of these before `scripts/mac/start.sh`:

| Variable | Default | What it does |
|---|---|---|
| `SAM2_MODEL_SIZE` | `small` | `tiny` is faster; `small` tracks better |
| `MAC_TRACK_FPS` | `5` | Tracking frame rate: the main speed vs quality setting |
| `FRC_DEVICE` | auto | `cpu` forces the CPU (to compare); `mps` forces the GPU |
| `FRC_YOLO_DEVICE` | auto | `cpu` if a detector misbehaves on MPS |
| `PYTORCH_ENABLE_MPS_FALLBACK` | `1` | Ops MPS lacks run on the CPU instead of erroring |
| `SAM2_MEMORY_FRAMES` | `7` | Past frames SAM 2 looks back at. `4` is about 25% faster with nearly the same boxes |
| `SELECTIVE_CORNER_BUDGET_FRAC` | `0` (off) | Share of the corner cameras' frames that get SAM 2. `0.35` cut a match from 38 to 22 min |
| `TRACKING_BACKEND` | `sam2` | Leave it: `sam3` needs CUDA |

## If something goes wrong

- **A model errors on MPS:** rerun with `FRC_DEVICE=cpu` to confirm it's an MPS problem, then try
  `FRC_YOLO_DEVICE=cpu` (detectors only on the CPU) before falling back entirely.
- **Memory or swap keeps growing:** restart the app between matches, and keep 10 GB+ of disk free for swap.
- **Few robots get team numbers:** only the local digit reader is running. Set `JEV_TYPESAFE_API_TOKEN`, or install the local
  reader with `scripts/mac/install.sh --judge`.
- **Tracking says "falling back to Kalman":** the SAM 2.1 checkpoint is missing (`checkpoints/`); rerun the installer.
- **YouTube downloads fail:** set `YTDLP_COOKIES_FILE` in `.env` (see `.env.example`). Downloads at only 360p
  mean deno is missing: `brew install deno`.
- **The Mac runs out of memory:** stop the local reader (`web/stop_judge.sh`) and use hosted Jev, or use
  `SAM2_MODEL_SIZE=tiny`.

## What was changed for the Mac

See [`MAC-CHANGES.md`](../MAC-CHANGES.md).

## Timings

| Mac | Memory | Reader | SAM 2 size | fps | Wall time per match |
|---|---|---|---|---|---|
| Mac mini M4 | 16 GB | local digits | small | 3 | 52 min (2026arc qm1) |
| Mac mini M4, `SAM2_MEMORY_FRAMES=4` | 16 GB | local digits | small | 3 | 19-38 min (qm2, qm3) |
| Mac mini M4, also `SELECTIVE_CORNER_BUDGET_FRAC=0.35` | 16 GB | local digits | small | 3 | 16-24 min, average 20 (qm4-qm12) |
| 2102: RTX 3090 (SAM 3) | | | | 10 | 7-9 min |
| 2102: RTX 5090 (SAM 3) | | | | 10 | ~5 min |
