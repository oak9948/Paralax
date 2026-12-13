# Archimedes 2026 on a Mac mini M4: results

Run overnight on 2026-12-13: **11 of 125 quals** (qm1 to qm12 without qm7, whose video YouTube refused three times). 66 teams appear, once each, so treat the rankings as a working demo, not a pick list.

## In short

- Parallax works on a 16 GB M4 with SAM 2.1 on the GPU, after the fixes below.
- A match takes about **20 minutes** with the final settings (16 to 24 over the 8 matches from qm4 on; settings were still
  changing during qm1 to qm3).
- It tracked 94% of all robot time and put a team number on 83% of that, with no Jev token.
- In a blind check of 164 random moments from qm1, qm2 and qm4, a judge (Claude, reading bumpers without seeing
  Parallax's label) could read 96 of the named ones. Parallax had **94 of 96 right (98%)**.

## Machine

Mac mini, Apple M4 (10 cores), 16 GB memory, macOS 27.2.1, 15 GB of disk free at the start (40 GB+ is the guideline).

## Keys

| Key | Status |
|---|---|
| `TBA_API_KEY` | Created as "parallax-mac", in `.env` |
| `JEV_TYPESAFE_API_TOKEN` | Missing: no TypeSafe account was signed in. https://console.typesafe.ai |
| `HF_TOKEN` | Not needed on a Mac |

## Matches

| Match | Total min | Tracking min | Analysis min | Robot time tracked | Tracked time named |
|---|---|---|---|---|---|
| qm1 | 51.8 | 43.5 | 6.9 | 92% | 83% |
| qm2 | 19.1 | 13.2 | 4.7 | 92% | 79% |
| qm3 | 38.3 | 31.5 | 5.6 | 93% | 83% |
| qm4 | 21.9 | 15.0 | 5.8 | 95% | 82% |
| qm5 | 18.8 | 11.8 | 5.7 | 94% | 83% |
| qm6 | 23.8 | 16.6 | 5.7 | 96% | 87% |
| qm8 | 24.1 | 17.1 | 5.6 | 97% | 87% |
| qm9 | 20.3 | 13.3 | 5.8 | 98% | 77% |
| qm10 | 19.1 | 11.9 | 5.7 | 94% | 86% |
| qm11 | 15.6 | 8.3 | 5.7 | 90% | 88% |
| qm12 | 20.1 | 12.8 | 5.9 | 97% | 80% |

"Tracked" is robot positions per frame out of 6. qm1 was relabelled afterwards, because a Mac bug had stopped its naming step.

## Settings used

`SAM2_MODEL_SIZE=small`, `MAC_TRACK_FPS=3`, `SAM2_MEMORY_FRAMES=4` (from qm2),
`SELECTIVE_CORNER_BUDGET_FRAC=0.35` (from qm4), and the app restarted before every match (from qm3).

- `tiny` was no faster than `small` (1.47 vs 1.50 s per frame on a 40-frame clip): most of the time goes to memory
  attention, which is the same size in both.
- `SELECTIVE_LAZY_SEED` doesn't work with SAM 2: it fails, falls back to a much heavier path and fills memory. Leave it off.

## Accuracy

| Match | Moments sampled | Bumper readable and named | Parallax right |
|---|---|---|---|
| qm1 | 59 | 35 | 33 |
| qm2 | 60 | 38 | 38 |
| qm4 | 45 | 23 | 23 |

Both errors were 9427 labelled 2137 while the two overlapped. Limits: only moments with readable digits can be judged, and in
10 moments the judge saw no robot at the marked spot (hidden behind the hub or a person, or a stale track). Nobody has
hand-annotated these matches, so position error over a whole match is unmeasured; the main camera's calibration fits the
field's AprilTags to about 1 cm.

Points per robot are **not usable**: without Jev, robots have no names while shots are being counted, so an alliance's points
can be split evenly between its three teams.

## Compared with BREAD's scouting

BreadComp has no match timers (scoring, defense seconds) for 2026arc, only ratings, fouls and breaks. So these are
stand-ins, with about one vision match per team against a season or a full event (Spearman correlation, 1 = same order):

| Parallax | Compared with | Teams | Correlation |
|---|---|---|---|
| Average speed | BREAD driving rating | 66 | +0.19 |
| Share of time moving | BREAD driving rating | 66 | +0.08 |
| Defense time | BREAD defense rating | 43 | -0.25 |
| Time on the opponent side | BREAD defense rating | 43 | -0.19 |
| Auto cycles | Statbotics auto EPA | 65 | +0.31 |
| Teleop cycles per minute | Statbotics auto EPA (weak proxy) | 65 | +0.24 |

With this little data, anything between about -0.3 and +0.3 can't be told apart from no relationship.

## Problems found and fixed

| Problem | Fix |
|---|---|
| The app crashed in Metal when tracking started | SAM 2 ran under CPU autocast on the GPU; it now uses MPS autocast |
| SAM 2 loaded a whole view into memory (about 10 GB) | Frames are read as needed (`web/field/sam2_frames.py`) |
| Memory attention was slow and reserved 18-20 GB | Same maths in a smaller form (`web/field/sam2_mps.py`) and an earlier cache trim: 3.0 to 1.5 s per frame, 7 GB |
| Weights not found when the project is a subfolder of the repo | `web/students/paths.py`, `deploy/runpod/runpod_cli.py` |
| The digit reader failed on every match | It used 64-bit floats, which Apple GPUs lack; `doctor.py` now reads a crop, so it catches this |
| No robot names without a Jev token | The local digit reader now runs without one (only the Jev lineup pass is skipped) |
| qm1 used a team's driver-station video | TBA lists several videos for 10 quals; the loader now picks the broadcast channel |
| Robot speeds were empty at 3 fps | Speed window limit in `web/scouting/motion.py` |
| The corner cameras took more tracking time than the main one | New `SELECTIVE_CORNER_BUDGET_FRAC` |

YouTube sometimes answers "confirm you're not a bot". A plain retry worked for qm12 but not for qm7, which was skipped. No cookies were used.

## Checks

Run again on the final code:

- `doctor.py`: 7 pass, 2 warnings (16 GB memory, no reader token), 0 fail. Detector 127 ms/frame, SAM 2 image encoder
  329 ms/frame on an idle machine.
- `pytest`: 27 failed, 4899 passed, 44 skipped (first run: 28 failed, 4893 passed, 45 skipped). Two of the first 28 came from
  this port and are fixed. The other 26 still fail: one known upstream (`test_sam2_precomputation_and_lookup`), 8 need
  CUDA-only `triton`, and the rest need Linux (`/proc`), fonts or exact pixels, a faster CPU, or don't match the current
  code. The new one, `test_promoted_v2_and_backup_v1_checkpoints_load_on_cpu`, was skipped before the weights path was fixed;
  it needs the backup model `s4_embedder_v1.pt`, which the installer doesn't download.

## Files

`docs/arc-results/rankings.json`: auto cycles, teleop cycles, defense time and movement for each team.
