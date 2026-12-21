# Parallax for 2023 CHARGED UP

Load a 2023 event (its key starts with `2023`) and the app uses the 2023 field, clock and
rules by itself. On top of tracking the six robots it measures, for every match:

- **every scored piece:** cone or cube, which of the 27 spots, when, auto or teleop, points, and which robot put it there
- **both charge stations** at the end of auto and of the match: level or not, and which robots are on them
- per robot: pieces, points, seconds per cycle, high / mid / low, balances, and whether it was seen leaving the community
  in auto (unknown when it was not: see Accuracy)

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

**The whole event** (all 130 quals): grid spots 6,823 / 7,020 (97.2%; floor spots alone 2,173 / 2,340, 92.9%), each
robot docked or not 1,474 / 1,560 (94.5%), charge station level or not 456 / 469 (97.2%), links 214 / 260 (82.3%).

These rules came from looking at where it went wrong:

- **Robots on the charge station.** Blue floor spots 1-3 used to get a cube that was not there 81 times, 63 of them in
  the last 30 seconds. The corner cameras stand near the center line, so the robots on a charge station are right in
  front of four floor spots (blue 1-4, red 6-9: `nodes.behind_station()` works them out from the camera), and blue
  bumpers fall inside cube purple (hue 114-140; a narrower purple loses real cubes). A cube that turns up on such a spot
  in the endgame, from the alliance whose bumpers look like it (blue: cube; red: neither), with no score box jump for
  it, is now set aside (`scorecheck.lookalikes()`; kept in the result's `set_aside`): 50 of the 63 set aside were not
  there. Grid spots 95.1% -> 95.7%.
- **A robot worked out to be hidden** on the charge station is no longer counted when the station is tilted: there that
  guess was wrong 15 times and right 8. Docking 89.9% -> 90.4%.
- **Robots beside the charge station are not docked.** The close-ups let a robot's centre be 0.6 m past the
  platform's open long edge and still count it on; robots parked just beside the station counted as docked. Now 0.2 m
  (`ON_EDGE_M`). And **one robot docks in auto**: the points count one robot an alliance and the record never names two,
  yet two were said 13 times; the one the corner camera saw on the platform most is kept (`balance.one_in_auto()`).
  Chosen on the odd quals (+10), checked on the even ones (+3): docking 1,419 -> 1,432 of 1,560.
- The main camera is re-aimed now and then during an event (Curie: qual 24 and from 32 on; Galileo: between 27 and 53).
  Its calibration is now turned and zoomed to each match: docking 1,432 -> 1,441 on Curie, 42 -> 46 of 48 on Galileo.
- A mid or high cone also counts with a quarter of its spot in yellow when it stays 10 s: 6 more right, none wrong.
- Floor spots: a quarter of the spot in yellow is enough for a cone (it lies down or is half hidden), the spot is empty
  only when neither piece shows, and a piece that is gone in the last clear looks does not count: +13 on the odd quals,
  where it was chosen, +6 on the even ones; links 175 -> 181.
- The score on screen decides doubtful floor pieces (`ledger.py`): one the score never paid for is dropped, and points
  nothing explains add one on a spot that stopped looking empty. +22 on the odd quals, where it was chosen, +18 on the
  even ones; links 181 -> 208. People enter that score by hand, so these spots are not from the pictures alone; each
  result lists them under `by_score_box`.
- Docking in auto follows the score box (one jump of 8 or 12 points, or nobody docked): +9 odd, +3 even. After the
  buzzer, a robot that lands on the platform at platform height is on it, and weakly read tracks are ignored: +11 odd,
  +7 even. Docking 1,441 -> 1,471. Endgame points are never shown on the score box.
- After the buzzer, a robot nobody sees that the corner camera last saw (in the match's last 15 s) more than half a
  robot outside its community is not hidden on the station: +2 odd, +1 even, 0 on Galileo. Its other half, "last seen on
  the platform, so hidden there", gained 4 and 4 on Curie but lost 2 of 2 on Galileo, so it is left out.
- A cube on a floor spot the station hides that the score clearly paid for (`ledger.paid`) is no bumper, even when no
  score jump follows it at once (a cube put down while hidden): floor +3 odd, +4 even, +1 on Galileo; no new number.
- Who scored: against BREAD's own scouting of Curie, 94.1% of pieces are credited to the right robot (recall) and
  94.7% of the pieces it credits are right (precision); 87.0% recall before, with the corner cameras' evidence alone. Three
  rules after it: a wider look when nobody stood at the node, one piece at a time per robot, and a piece nobody was seen
  scoring to the robot that could have been there. How it was measured: [BREAD-AI-SCOUT.md](BREAD-AI-SCOUT.md).
- **A station that cannot be read but has robots docked counts as level** (`level_assumed` in the result): chosen on 10
  matches; over all 130, charge station level or not 449 -> 456 of 469 (odd quals +3, even quals +4).
- **A standing floor piece must rest on the spot:** on it or up to 10 cm toward the alliance wall, at most 7 cm sideways
  (it was 10 cm either way and 14 cm sideways; a tipped cone still counts up to 10 cm either way). What turned up further
  out was mostly a tipped cone or a loose piece in front of the grid. Chosen on the odd quals; with all 130 re-scored,
  floor spots wrong 273 -> 262 (odd quals -1, even quals -10).
- **A floor piece needs 2 seconds in view, not 7.** Most floor pieces missed had been seen, but only briefly: they
  were put there late and robots soon hid them. The longer wait was meant for robots, shadows and loose pieces passing
  by, and the check that later looks agree (80%) already keeps those out. Chosen on the odd quals (+18), checked on the
  even ones (+9): floor spots wrong 262 -> 235 (missed 154 -> 109, not there 72 -> 88), links 166 -> 173 of 260.

**Leaving the community in auto** is reported only when a robot is seen out in the field during auto (`left_community`
true; otherwise null, unknown). It was said of 192 robots and right for 187. Full tracking finds 113 of the 140 robots
that left in its matches; the corner cameras alone find 74 of 484, as they only see the grids' end of the field. Being
seen at home is no sign a robot stayed: one seen in its community for 90% of auto had still left 43% of the time
(probably over the charge station and back). Those robots used to be reported as not leaving, which was wrong 437 times.

The most frequent mistakes now: blue floor spots 1 and 3 (28 and 22 times), red floor spots 8 and 9 (19 each, behind
the red charge station). Of the 235 floor spots wrong, 109 are pieces missed, 88 pieces that were not there and 38 the
wrong piece; high and mid spots are wrong 34 times in all.

**Trying a rule takes seconds.** `scripts/chargedup.py score` keeps what it saw in `data/obs/<event>/`, and
`scripts/chargedup_lab.py` concludes every saved match again with the rules as they are now and compares it with The
Blue Alliance (all 130 Curie quals in 7 s; it reproduces the scored results exactly). Matches are split once: a rule is
chosen on one part and kept only if it also helps on the other. Once a rule is kept, `scripts/chargedup.py reconclude
<event>` writes every saved match's result again with it (12 s for Curie, tracked replays included), so nothing has to
be re-scored from the video.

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

On a Mac mini M4, `score` (no full-field tracker) takes about 2 minutes a match (qm126: 143 s before December 14,
113 s after, with the same result: the score box's text is read 8 crops at a time, the two corner cameras are followed
side by side, and the grids and charge stations are watched while the robot pass runs).

The app (full-field tracking, for the driving maps) took 16 to 37 minutes a match, most of it SAM 2 following robots
in the main view. For 2023 events it now lets SAM 2 work on at most 10% of the frames in each view
(`web/chargedup/job.py`, `SAM_BUDGET`; a job that sets `selective_sam_budget_frac` keeps its own) and the
detector-based tracks fill in. Checked against full runs:

| | Seconds | Robot time with a team | Shared looks within 1 m | Scoring and balancing vs TBA |
|---|---|---|---|---|
| qm1, full / 10% | 2006 / 327 | 78% / 77% | 93% | the same (grid 53/54, docked 11/12) |
| qm2, full / 10% | 748 / 376 | 40% / 40% | 95% | the same (grid 54/54, docked 10/12) |

Close other apps, and run one match at a time: two jobs at once run a 16 GB Mac out of memory and fill its disk with
swap.

The app switches off its own per-match camera checks for 2023 events (they look for 2026 tags) and re-poses the corner
cameras on the grid tags instead.

## Live streams: match starts and clips

```bash
.venv/bin/python scripts/chargedup.py live 2023cur https://www.twitch.tv/firstinspires_curie --score --notify
```

The source can be a YouTube or Twitch page (read through yt-dlp, no sign-in), an `.m3u8`, `rtmp://` or `srt://`
address, or a recording (`--realtime` plays a file at its own speed, as if it were live). It:

1. copies the stream, without re-encoding, into 4-second pieces (`data/live/<event>/buffer`, the last 10 minutes kept);
2. reads the score box's clock twice a second. A clock counting down from 15 is a **match start**: it is announced
   (log, `events.jsonl`, and a macOS notification with `--notify`) about 1.5 seconds after the clock starts, plus the
   stream's own delay. The start counts as a match once teleop's clock follows; the last 15 seconds of a match also
   count 15 to 0, and those are dropped;
3. names the match from the strip above the scores ("Qualification 88 of 130" becomes `2023cur_qm88`; playoffs
   `sf<n>m1`, finals `f1m<n>`);
4. 15 seconds after the final buzzer, joins the pieces from 10 seconds before the start into
   `data/live/<event>/clips/<match key>.mp4` (+ a `.json` with where the match is in the clip). `--score` then scores
   each clip as it comes; at about 2 minutes a match the Mac keeps up with an event.

`status.json` holds the state (the match running now, clips made, clips scored). Nothing here runs a model, so
watching costs a little of the processor (about 12 times faster than real time on a recording).

Checked on three Curie quals joined into one stream: all three starts, ends and names found, starts within half a
second of what the scorer reads from each clip, and on the same stream served live over HLS at its own speed.
`data/live/` is not in git: broadcast pictures show people.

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

- Curie is tested on all 130 quals; Galileo (`2023gal`) on 19 so far, spread over the
  event: grid 1000/1026 (97.5%), docked 213/228 (93.4%), level 63/68. Its cameras, not the rules, needed work: a corner
  camera that stood 0.7 m off from qual 73 was first refused, and in qual 34 one looked away from its grid (that grid is
  now watched in the main view).
- Some official videos skip the last seconds of a match. The end is then where the clock reaches 0; what happened in
  the missing part is only seen by what is left afterwards.
- Floor pieces next to a spot, or tipped cones the referees did or did not count, cause most of the differences.
- Floor spots are the weakest: cones tip over, and the barrier and docked robots hide them. Blue bumpers in front of
  a floor spot can pass for a cube; in the endgame such a cube needs the score box to agree (see Accuracy).
- Live: a broadcast without the score box, or with a different overlay, gives no starts. YouTube sometimes asks the
  Mac to sign in "to confirm you're not a bot"; Parallax does not, so such a stream or video cannot be read until it
  stops asking.
- A robot hidden behind its partners on a charge station is worked out, not seen: it is counted when every other robot
  of the alliance is accounted for.
- A piece that is knocked off a spot and not replaced is not counted.
- Robots parked in the community, links completed and fouls are not scored per robot.
