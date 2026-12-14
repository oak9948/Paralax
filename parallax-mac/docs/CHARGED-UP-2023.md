# Parallax for 2023 CHARGED UP

Load a 2023 event (its key starts with `2023`) and the app uses the 2023 field, clock and
rules by itself. On top of tracking the six robots it measures, for every match:

- **every scored piece:** cone or cube, which of the 27 spots, when, auto or teleop, points, and which robot put it there
- **both charge stations** at the end of auto and of the match: level or not, and which robots are on them
- per robot: pieces, points, seconds per cycle, high / mid / low, balances, and whether it left the community in auto

See it at `http://localhost:8004/chargedup`. 2026 events work exactly as before.

## Accuracy

Measured on 18 quals of the 2023 Curie Division (all ten of 5940's, and eight picked at random) without the full-field
tracker, by comparing with The Blue Alliance's official record. The record is never used to make the result.

| | 4 matches scored after the rules were final | All 18 |
|---|---|---|
| High and mid spots: right piece, or right that it is empty | 141 / 144 (98%) | 643 / 648 (99%) |
| Floor spots | 60 / 72 (83%) | 282 / 324 (87%) |
| Charge station level or not | 14 / 14 | 67 / 68 |
| Each robot docked or not | 43 / 48 (90%) | 201 / 216 (93%) |
| Scored pieces that got a team | 138 / 154 (90%) | 645 / 699 (92%) |

The first column (qm20, qm45, qm86, qm110) is the fair one: the other matches were used to find and fix mistakes.

Who scored a piece is in no official record. Checked by eye, without seeing the answer, on 24 random pieces from two
matches (qm33, qm42): 21 of the 22 that could be judged were right. The miss was a robot reaching diagonally past a
partner parked in front of the spot.

Full-field tracking was run on three of them:

| | Robot time followed | Of that, with a team | Where the main and corner cameras both named a robot, they agreed |
|---|---|---|---|
| qm4 (first try, before corner names) | 82% | 73% | 612 / 636 |
| qm20 | 84% | 72% | 272 / 306 |
| qm123 (corner cameras re-posed for the match) | 89% | 87% | 623 / 646 |

## How it works

| What | How | Code (`web/chargedup/`) |
|---|---|---|
| Cameras | The grids' AprilTags decode in the corner views, so those re-solve for every match. The main view is solved once per event from clicked landmarks. | `calibrate.py` |
| Clock and scores | Read from the score box; digits are matched with the box's own font. | `scorebox.py` |
| Pieces | Each spot is watched for cone yellow or cube purple. A spot that is hidden stays undecided, so a fill is dated between the last look at it empty and the first look at it filled. A spot outside its corner view (a bumped camera) is watched in the main view, which finds about 6 in 10. | `nodes.py` |
| Who scored | Robots are found and their numbers read in the corner views; the one in front of the spot at that moment scored. The main tracker fills in when the corner view saw nobody. | `robots.py`, `scoring.py` |
| Level or not | Small patches along the platform's edges are compared with the empty, level platform. They only line up when it is level. | `balance.py` |
| On the platform | While the robots stand still (after auto, after the buzzer) both views are enlarged. The corner view reads numbers, the main view tells "on" from "beside". A robot that shows up nowhere on the field while partners are up there is listed as `hidden` on the platform. | `robots.py`, `balance.py` |
| Names | The main view is too far away for most 2023 bumper numbers, so robots take the number a corner view reads at the same spot. | `names.py` |

## Use it

The app does all of it when it tracks a 2023 match. From the command line:

```bash
.venv/bin/python scripts/chargedup.py calibrate 2023cur data/videos/2023cur_qm4.mp4
```

```bash
.venv/bin/python scripts/chargedup.py score 2023cur_qm4 data/videos/2023cur_qm4.mp4
```

```bash
.venv/bin/python scripts/chargedup.py teams 2023cur
```

On a Mac mini M4, `score` (no full-field tracker) takes about 3 minutes a match and the app 23 to 28. Close other apps,
and run one match at a time: two jobs at once run a 16 GB Mac out of memory and fill its disk with swap.

The app switches off its own per-match camera checks for 2023 events (they look for 2026 tags) and re-poses the corner
cameras on the grid tags instead.

## Another 2023 event

It needs a file `data/field/chargedup/<event>.json`. Copy `2023cur.json` and change, in pixels of the full frame:

1. `crop` and `masks`: where each camera is on the screen, and what covers it (score box, logos).
2. `landmarks`: at least six for the main view. Names: `tag:<id>`, `pole:<red|blue>:<M|T>:<column>` (top of the white
   band), `cs:<red|blue>:<field|grid>:<near|far>` (charge station corner on the carpet), `mid:far` (far end of the
   center line), `loading:<red|blue>` (loading zone line at the near guardrail). Columns here count from the far side, 0 to 8.
3. `seed`: roughly where the camera is and looks.

Then run `calibrate` and check the pictures it writes to `web/uploads/`. The 2023 Championship divisions share Curie's
broadcast layout, so their files should need small changes only. An event needs both corner cameras; with one
full-field camera only the robots are tracked.

## Limits

- Only Curie has been set up and tested.
- Floor pieces next to a spot, or tipped cones the referees did or did not count, cause most of the differences.
- Floor spots are the weakest: cones tip over, and the barrier and docked robots hide them.
- A robot hidden behind its partners on a charge station is worked out, not seen: it is counted when every other robot
  of the alliance is accounted for.
- A piece that is knocked off a spot and not replaced is not counted.
- Robots parked in the community, links completed and fouls are not scored per robot.
