# Changes for Apple Silicon Macs

This is a modified version of [Paradox2102/frc-vision-scorer](https://github.com/Paradox2102/frc-vision-scorer)
("Parallax", Copyright (C) 2026 Nick Foote, FRC Team 2102 "Team Paradox"), at upstream commit
`48bc9ca204dddcdb2517d7eb4833eefce9d04d26`. It's still under the AGPL-3.0 (see `LICENSE`).

Modified 2026-12-12 so the app runs on Apple Silicon (MPS). CUDA machines behave as before.

## New files

- `web/devices.py`: one place that picks the torch device (CUDA, then MPS, then CPU; `FRC_DEVICE` overrides it),
  plus a patch that makes the ultralytics detectors default to MPS.
- `scripts/mac/install.sh`, `start.sh`, `stop.sh`: Mac setup and launch.
- `scripts/mac/doctor.py`: checks the machine and times each model on its device.
- `tests/test_devices.py`: tests for `web/devices.py`.
- `docs/MAC.md`: the Mac guide.

## Changed files

- `web/app.py`: sets `PYTORCH_ENABLE_MPS_FALLBACK`; installs the ultralytics MPS default; the tracking device comes
  from `web/devices.py`; SAM 3 selected without CUDA switches to SAM 2 when its checkpoint is present
  (`SAM3_NO_SAM2_FALLBACK=1` turns that off); the local reader also pauses during tracking on MPS.
- `web/students/digit_reader.py`, `web/students/s4_embedder.py`, `web/students/field_keypoints.py`,
  `web/field/fuel_launch.py`, `web/embedder.py`, `web/field/window_student.py`: device from `web/devices.py`
  (MPS counts as a GPU).
- `web/field/sam3_tracker.py`: the "needs CUDA" error says to use SAM 2 on a Mac.
- `web/frc_judge/server.py`: `--device` defaults to the best device (was `cuda`); `--4bit` without CUDA is refused
  with a clear message.
- `web/start_judge.sh`: works without `setsid` and GNU `date` (macOS has neither).
- `README.md`: a pointer to `docs/MAC.md`.
- `.lfsconfig`: moved to the root of this repo, pointed at 2102's Git LFS storage, so the weight pointers here
  download 2102's files.

- `web/field/window_looks.py` (new), called from `web/field/window_labels.py`: names robots whose number could not be
  read in full, from what the robot looks like plus the part of its number the reader can see. Local, no token. On
  by default; `WINDOW_LABELS_LOOKS=0` turns it off. Tests: `tests/field/test_window_looks.py`.

## 2023 CHARGED UP

New, used for events whose key starts with `2023` ([guide](docs/CHARGED-UP-2023.md)); 2026 events are unaffected:

- `web/chargedup/`: field geometry, camera calibration, score box reader, scoring spots, corner-view robots, who scored,
  balancing, team names, event table.
- `scripts/chargedup.py`: the same from the command line. `web/static/chargedup.html`: results page at `/chargedup`.
- `data/field/chargedup/`: Curie's camera landmarks and the score box digits. `data/field/wireframes/2023-chargedup.json`:
  the field drawing.
- `web/app.py`: reads the 2023 clock, runs the analysis after tracking, serves the page. `web/field/season.py`,
  `web/hud_draw.py`: the 2023 drawing and its colors.
- `web/static/explorer/` and `scripts/explorer.py`: a site for browsing accuracy and data by match and robot, for 2023 and
  2026 events, at `/explorer`. Build its data and pictures with
  `.venv/bin/python scripts/explorer.py 2023cur 2026arc` (the data is committed, the pictures are not: they are
  broadcast stills).
- `tests/test_chargedup.py`, `tests/test_explorer.py`.

## Testing

On Linux (CPU only, no GPU): the whole test suite was run before and after. Results were identical apart from the new tests
(4908 passed; the same 25 failures as unmodified upstream in that environment, all from LFS weight files that
weren't downloaded there). The app was started and served its UI. Every pinned package was resolved for macOS arm64.

On a Mac mini M4 (16 GB, macOS 27.2.1), 2026-12-13: installed, calibrated and run on 2026arc. What broke, the fixes and the
results are in [`docs/ARC-RESULTS.md`](docs/ARC-RESULTS.md).
