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
| Pieces, per robot | about 10% off; nearest robot; Q20: 97% | 2023 Curie against BREAD's own scouting: recall 91.3%, precision 93.5% (see below) |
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

As the explorer shows it (with the main tracker's robots in the 89 matches it has tracked): **recall 91.3%, precision
93.5%**, mean miss 0.88 pieces a robot-match; 85.5% also with the right type, row and period. 25 of 1,411 pieces went
to no robot.

The change follows Akash's rule: a piece goes to the robot that was there. When nobody stood at the node while the piece
appeared, Parallax now looks wider (6 s before to 2 s after, 0.6 m to the side, 3.5 m out) instead of leaving it
unnamed. Corner cameras alone, chosen on the odd quals, checked on the even ones:

| | recall (odd / even) | precision (odd / even) | miss a robot-match (odd / even) |
|---|---|---|---|
| before | 88.3% / 85.5% | 96.0% / 94.0% | 0.92 / 1.12 |
| the wider look | 90.1% / 89.4% | 94.5% / 92.1% | 0.90 / 1.03 |
| control: those pieces to a random robot | ~91.5% / ~89.9% | ~92.7% / ~89.6% | ~0.94 / ~1.16 |

A real but small gain: 2 to 4 more pieces in 100 credited right for 1.5 to 2 points of precision, and a smaller miss,
where a random guess has the same recall but less precision and a larger miss. What is left is spread over many teams, a
little worse in auto (84%) than in teleop (88%).

## What would bring his code in

- The code: it is in no repository this computer's GitHub account can see (BREAD5940's public repos, Akash's and
  Vasista's public accounts were searched). A repository invite or a copy would do; also the retrained detector's
  weights and the side-camera calibration.
- The same matches run through both: his results for Cow Palace Q11 and Q20 (paths, pieces, who scored), and Parallax
  run on those videos, to compare robot by robot. His per-robot "10%" and Parallax's 91.3% / 93.5% are on different games and
  different checks.
- For the tripod cameras: Parallax would need a way to calibrate a camera in the stands from the field and to line its
  video up with the broadcast (the score box clock on one, a light or sound on both). None of that exists yet.
- For the collision checker: robot sizes. Measured from the corner cameras, the narrowest and widest bumper outlines
  did not match BREAD's own 2023 robot (0.85 x 0.88 m with bumpers, from its code): a box often holds one face of the
  bumper. Sizes need a better measure, and more robots of known size to check it on, before an auto collision check
  can be trusted.
