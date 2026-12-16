# Curie 2023

Updated 4:45 PM, Dec 15 (the Mac's time), about every 5 minutes.

## Scoring: 130 of 130 matches (finished)

| | |
|---|---|
| Grid spots right | 97.1% |
| Docking right | 94.3% |
| Level right | 97.2% |
| Pieces with a robot | 91.9% of 4,669 |

## Driving maps (full-field tracking): 90 of 130

`██████████████░░░░░░` **69%**

**Running.** Faster setting since 8:45 PM: about 8 min a match (was 16 to 37).

| | |
|---|---|
| Estimated finish | about 10:02 PM, Dec 15 |
| Free space | Mac 10 GB, external drive 7 GB |
| Last download retry | 21:29:47 qm99 downloaded (round 2) |

## Accuracy work

Each change is tried on 10 development matches from the saved observations (about a second a try), then kept only if it also helps on the other matches.

| Change | Development | Other matches | |
|---|---|---|---|
| Endgame cubes that are robots on the charge station set aside | | | kept: grid 95.1% -> 95.7% |
| Hidden robot not counted on a tilted station | | | kept: docking 89.9% -> 90.4% |
| Unclear station with robots docked counts as level | level 31 -> 33 of 36 | 96 -> 97 of 98 | kept: all 130: level 449 -> 456 of 469 (odd +3, even +4) |
| Corner robot pass at 512 px | | 10 matches: same or better | kept: 115 -> 98 s a match |
| Mobility from the score box's auto points | 47 -> 52 of 60 | 123 -> 117 of 156 | rejected |
| Floor piece type: first seen wins | +3 spots | -2 spots | rejected |
| Floor thresholds (27 settings) | at most +3 of 540 | | rejected: noise |
| Main camera as a second view of hidden floor spots | | 22 right, 99 wrong | rejected |
| One robot detector instead of two | | 10 matches: 18 fewer pieces named | rejected: 5% less "who scored" |
| Narrower cone yellow (hue from 15, 18, 21) | 492 -> 491, 487, 462 | 6177 -> 6172, 6085, 5754 | rejected: real cones are lost |
| Floor thresholds on all 130 (75 settings; tuned on odd quals, checked on even) | best +2 | -1 | rejected: today's are the best |
| Floor: count standing pieces only where they can rest on the spot (not out toward the field, at most 7 cm sideways) | odd quals +9 | even quals +16 | kept: all 130 re-scored with it: +11 spots (floor spots wrong 273 -> 262). The lab said +25: it left out the charge station rule, which had already fixed some of the same spots. The lab now runs every rule. |
| Floor: a piece needs 2 s in view, not 7 (most misses were pieces put down late, then hidden by robots) | odd quals +18 | even quals +9 | kept: floor spots wrong 262 -> 235, links 166 -> 173 of 260 |
| Mobility: say 'left' only when seen leaving; otherwise unknown (a robot seen at home for 90% of auto had still left 43% of the time) | | | kept: 'left' right 187 of 192; 'did not leave' had been wrong 437 of 588 |
| Docking: a robot's centre at most 0.2 m past the station's edge (was 0.6), and one robot docked in auto (the record never names two) | odd quals +10 | even quals +3 | kept: docking 91.0% -> 91.8% |
| Docking: corner camera can veto a close-up that says 'on' | | endgame missed 57 -> 62 | rejected: robots hide each other from the corner camera |
| Docking: count a robot 'elsewhere' (so a hidden one is on the station) only when clearly away from it | 0 to -2 | 0 to +1 | rejected: no effect |

**Now, all 130 quals:** grid spots 96.2%, floor spots 90.0%, each robot docked or not 91.8%, charge station level or not 97.2%, links 66.5%. Every match's observations are saved: the whole event is re-checked in 7 seconds, and `reconclude` rewrites every result (tracked replays too) in 12 seconds, no video needed.

### Latest tracked

| Match | Finished | Minutes |
|---|---|---|
| Qual 48 | 8:08 AM | 8.2 |
| Qual 47 | 8:00 AM | 7.5 |
| Qual 46 | 7:52 AM | 8.0 |
| Qual 45 | 7:43 AM | 7.4 |
| Qual 44 | 7:36 AM | 8.0 |
| Qual 43 | 7:28 AM | 8.3 |
| Qual 42 | 7:19 AM | 7.8 |
| Qual 41 | 7:11 AM | 8.1 |
| Qual 40 | 7:03 AM | 7.5 |
| Qual 39 | 6:55 AM | 8.3 |
| Qual 38 | 6:46 AM | 7.7 |
| Qual 37 | 6:38 AM | 7.2 |
