# BREAD's AI scout (Akash's tracker) and Parallax

Akash Rangaswamy described his tracker in #competition on 17-19 December 2026
(https://frc5940.slack.com/archives/C9N5S4DUP/p1797540327442709). Its code was not linked there and is not in any
repository this computer can reach, so nothing of it is in Parallax yet. This page records what it does, what Parallax
does about the same things, and what would bring the two together.

## What his tracker does (as described in the thread)

- Tracks all 6 robots for the whole match from video and draws their paths; estimates a robot's position while it is hidden.
- Names robots from their bumper numbers, now also using the broadcast's side cameras.
- Built on a tracker Vasista Vovveti made; Akash reworked timing, camera calibration, naming, retrained the robot detector
  and added the side cameras. Meant to work for new games without game-specific training.
- Pieces (2026 REBUILT fuel): about 1% off counting every piece of an alliance, about 10% off on which robot scored it,
  from one camera. A piece goes to the robot nearest to it. Cow Palace Q20: 100% of the pieces The Blue Alliance recorded,
  97% given to robots. Piece detection was being started for REEFSCAPE and CHARGED UP.
- About 20 minutes a match on a GTX 1080 Ti; close to real time on an RTX 4080, with matches clipped from the stream.
- Plans: the broadcast plus two 4K tripod cameras in the stands (99.7% against 97%), footage carried on USB drives;
  an auto collision checker in BreadComp from robot sizes measured in the video.
- Maxwell Li found it weaker on low-quality livestream video and plans pull requests for cloud GPUs.
- Team plan: run it beside normal data scouting at the first two events of the season, then decide.

## The same things in Parallax

| | Akash's tracker (as described) | Parallax here |
|---|---|---|
| Robots | 6 robots, whole match, paths, position estimated while hidden | 6 robots, whole match, paths; hidden robots carried through occlusions |
| Names | bumper numbers, plus the broadcast's side cameras | bumper numbers; for 2023 read in the two corner cameras, plus process of elimination |
| Pieces, alliance-wide | about 1% off (2026 fuel) | 2023 grid spots right: 97.1% on Curie (130 quals), 97.3% on Galileo (17 quals) |
| Pieces, per robot | about 10% off; nearest robot; Q20: 97% | 2023 Curie against BREAD's own scouting: recall 94.1%, precision 94.7% (see below) |
| Games | 2026 REBUILT; REEFSCAPE and CHARGED UP pieces started | 2026 REBUILT (2102's), 2023 CHARGED UP (this copy); 2102 added REEFSCAPE coral since |
| Speed | ~20 min a match on a 1080 Ti, near real time on a 4080 | 2023 scoring ~100 s a match on a Mac mini M4; full tracking ~8 min a match |
| Cameras | broadcast; two 4K tripod cameras planned | broadcast only; works out cameras that were re-aimed, moved or turned away, and videos that skip |

## Per robot, against BREAD's scouts

The Blue Alliance records which pieces an alliance scored, not which robot scored them. BREAD's scouts did, at the 2023
Houston Championship (sheet "ARCHIVE 2023 Champs- Scouting Spreadsheet - Match Play", tab DATA, in the team drive).
`scripts/chargedup_scouts.py` compares Parallax with such a sheet robot by robot. Scouts make mistakes too, so it only
judges alliances whose scouts add up to what The Blue Alliance recorded (81 alliances, 243 robot-matches, 1,411 pieces;
the sheet itself stays off GitHub: it has scouts' names).

Per robot, the smaller of the scouts' count and Parallax's is what it got right. **Recall** is that over every piece
the scouts saw; **precision**, over every piece Parallax gave a robot. Recall alone flatters naming every piece: giving
the pieces nobody was seen scoring to a random robot of the alliance raises it as much as a good rule does. Precision
and the mean miss per robot-match (both ways) show the difference.

As the explorer shows it (with the main tracker's robots in the 89 matches it has tracked): **recall 94.1%, precision
94.7%**, mean miss 0.65 pieces a robot-match; 88.9% also with the right type, row and period. Every piece goes to a
robot.

Three rules decide it after the corner cameras' evidence, each chosen on the odd quals and checked on the even ones
(corner cameras alone below):

1. Akash's rule, a piece goes to the robot that was there: when nobody stood at the node while the piece appeared,
   look wider (6 s before to 2 s after, 0.6 m to the side, 3.5 m out).
2. One piece at a time: a 2023 robot holds one game piece, so two pieces credited to one robot less than 4 s apart are
   one too many; the one with less evidence goes to a teammate (the one with evidence there, else the one that could
   have been at the node).
3. A piece nobody was seen scoring goes to the teammate that could most easily have been at the node, driving 3 m/s
   between where it was seen; a robot not seen at all then (most often the one whose number nobody could read) first.

| | recall (odd / even) | precision (odd / even) | miss a robot-match (odd / even) |
|---|---|---|---|
| before | 88.3% / 85.5% | 96.0% / 94.0% | 0.92 / 1.12 |
| rule 1 | 90.1% / 89.4% | 94.5% / 92.1% | 0.90 / 1.03 |
| rules 1-3 | 93.1% / 94.1% | 94.3% / 93.8% | 0.74 / 0.68 |
| control: rule 1, 2 and those pieces to a random robot | ~92.7% / ~93.6% | ~94.0% / ~93.4% | ~0.80 / ~0.74 |

Recall alone flatters naming every piece: giving the unnamed pieces to a random robot raises it about as much as rule 1
does. Precision and the miss (both ways) tell them apart: rules 1-3 beat the random control on all three, on both halves.
Rule 2 is the clearest gain (alone: precision 95.4% / 95.3%, miss 0.81 / 0.68). Found by an agent working against the
scouts with a random control; values around the chosen ones gain alike (one piece: 3-6 s; speed: 1.5-6 m/s).

## Low-quality video

Maxwell found Akash's tracker weaker on low-quality livestreams. The same test on Parallax: three Curie quals made worse
the way a weak stream is (scaled down, compressed hard, scaled back to 1080p so the cameras' calibration still fits),
then scored as usual.

| | 1080p as uploaded | 720p at 1.5 Mbit/s | 480p at 0.7 Mbit/s |
|---|---|---|---|
| grid spots right | 155/162 | 144/162 | 150/162 |
| docking calls right | 35/36 | 35/36 | 30/36 |
| level | 11/11 | 11/11 | 11/11 |

Weaker indeed, but unevenly: compression washes the purple out of floor cubes (qual 45 at 720p lost five), and at 480p
bumper numbers are harder to read, which costs docking calls. The grid tags still decode (two of three at 480p), so the
cameras stay calibrated. Three matches only: a direction, not a measurement.

## What would bring his code in

- The code: it is in no repository this computer's GitHub account can see (BREAD5940's public repos, Akash's and
  Vasista's public accounts were searched). A repository invite or a copy would do; also the retrained detector's
  weights and the side-camera calibration.
- The same matches run through both: his results for Cow Palace Q11 and Q20 (paths, pieces, who scored), and Parallax
  run on those videos, to compare robot by robot. His per-robot "10%" and Parallax's 94.1% / 94.7% are on different games and
  different checks.
- For the tripod cameras: Parallax would need a way to calibrate a camera in the stands from the field and to line its
  video up with the broadcast (the score box clock on one, a light or sound on both). None of that exists yet.
- For the collision checker: robot sizes. Two ways were tried on Curie's corner cameras and neither is good enough.
  The widths of a robot's bumper boxes over a match: a box often holds only one face of the bumper. The boxes of a
  robot squared up to the grid while it scores, whose heading is then known: the cameras see the grid from 26 to 52
  degrees only, too narrow to tell length from width, though their sum is right (BREAD's 2023 robot: 1.72 m against
  1.73 m from its code). As one square-equivalent size, BREAD's robot comes out at 0.84 m (0.85 x 0.88 m with
  bumpers), but some others at 0.44-0.53 m, which no 2023 robot is. Pit scouting's measurements would be the safer
  source of sizes; Parallax has the auto paths a collision check needs.
