"""2023 CHARGED UP (web/chargedup): geometry, pieces, who scored, balancing. No
video and no models: synthetic traces and rows, and the stored 2023cur data."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from web.chargedup import balance as B
from web.chargedup import calibrate as C
from web.chargedup import field as F
from web.chargedup import job, ledger, match, names, nodes, robots, scorebox, scorecheck, scoring, summary
from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from web.field.season import load_wireframe, season_for_event


def camera(at, look, f=1100.0, size=(918, 446)):
    r, t = C._look_at(at, look)
    return CameraCalibration(K=np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]]),
                             D=np.zeros(5), rvec=r.reshape(3, 1), tvec=t.reshape(3, 1), image_size=size,
                             field_season=C.LAYOUT, mode="pinhole")


RIGHT = camera([8.1, 8.25, 0.73], [0.8, 2.5, 0.6])


# ------------------------------------------------------------------ field
def test_the_grid_tags_sit_behind_the_cube_columns():
    tags = FieldModel.load(C.LAYOUT).tags
    for al, ids in (("blue", (8, 7, 6)), ("red", (1, 2, 3))):
        for i, col in zip(ids, F.CUBE_COLUMNS):
            assert tags[i]["t"][1] == pytest.approx(F.node_y(col), abs=0.01)
            assert F.from_wall(al, tags[i]["t"][0]) == pytest.approx(1.028, abs=0.01)


def test_nodes_take_the_right_pieces():
    assert F.allowed("T", 0) == ("cone",) and F.allowed("M", 4) == ("cube",)
    assert F.allowed("B", 4) == ("cone", "cube")
    assert F.node_xyz("red", "T", 0, "cone")[0] == pytest.approx(F.LENGTH - F.node_xyz("blue", "T", 0, "cone")[0])


def test_tba_counts_columns_from_the_left_looking_at_the_grid():
    assert nodes.tba_column("blue", 0) == 0 and nodes.tba_column("red", 0) == 8
    assert all(nodes.tba_column("red", nodes.tba_column("red", c)) == c for c in range(9))


def test_2023_has_a_wireframe_and_is_recognised():
    assert season_for_event("2023cur").wireframe == "2023-chargedup"
    assert set(load_wireframe("2023-chargedup")) == set(F.wireframe())
    assert job.is_2023("2023cur") and not job.is_2023("2026arc") and not job.is_2023(None)


# ------------------------------------------------------------- calibration
def test_solve_recovers_a_camera_from_tags_and_landmarks():
    tags = {i: RIGHT.project_checked(F.tag_corners(i, C._tags()[i]["t"]), margin_px=None)[0] for i in (6, 7, 8)}
    pts = C.tag_points(tags)
    pts += [(RIGHT.field_to_image(C.landmark_xyz(n)), C.landmark_xyz(n), 1.0)
            for n in ("pole:blue:T:8", "pole:blue:M:6", "cs:blue:field:near")]
    start = C._look_at([8.4, 8.0, 0.9], [0.8, 2.4, 0.5])
    got = C.solve(pts, dict(f=1050, cx=459, cy=223, k1=0, k2=0), start, (918, 446))
    assert np.linalg.norm(C.camera_xyz(got) - C.camera_xyz(RIGHT)) < 0.05


def test_the_stored_event_names_only_known_landmarks():
    ev = C.load_event("2023cur")
    assert set(ev["cameras"]) == {"main", "corner_left", "corner_right"}
    for cam in ev["cameras"].values():
        for name, *_uv in cam["landmarks"]:
            assert C.landmark_xyz(name).shape == (3,)
    with pytest.raises(FileNotFoundError):
        C.load_event("2023none")


def test_a_knocked_camera_splits_the_match():
    at = lambda dx: {1: np.array([[0, 0], [9, 0], [9, 9], [0, 9.0]]) + [100 + dx, 50],
                     2: np.array([[0, 0], [9, 0], [9, 9], [0, 9.0]]) + [300 + dx, 60]}
    still = [at(0), at(.8), {}, at(-.5), at(0)]
    assert C.split_moves(range(5), still) == [(0, 4)]
    assert C.split_moves(range(5), [at(0), at(0), at(12), at(0), at(0)]) == [(0, 4)]     # one bad sample
    assert C.split_moves(range(10), [at(0)] * 4 + [at(25)] * 6) == [(0, 3), (4, 9)]


# --------------------------------------------------------------- score box
def test_the_font_reads_its_own_digits():
    t = cv2.imread(str(scorebox.DIGITS_PNG), 0)
    crop = np.full((90, 130, 3), (160, 70, 10), np.uint8)              # a blue panel
    for k, d in enumerate("147"):
        g = cv2.resize(t[:, 24 * int(d):24 * (int(d) + 1)], (27, 36)) > 127
        crop[27:63, 12 + 30 * k:39 + 30 * k][g] = 255
    assert scorebox.read_score(crop) == 147
    assert scorebox.read_score(np.full((90, 130, 3), (160, 70, 10), np.uint8)) is None


def test_the_match_clock_comes_from_both_countdowns():
    R = scorebox.Reading
    rows = [R(t=6.5 + k, clock=15 - k) for k in range(1, 15)] + [R(t=24.5 + k, clock=135 - k) for k in range(130)]
    assert match.match_clock(rows) == {"start": 6.5, "auto_end": 21.5, "teleop": 24.5, "end": 159.5}
    assert match.match_clock(rows[:5]) is None


def _countdown(*shown, t0=24.5, step=0.5):
    """Score box readings every ``step`` s of a teleop clock that shows ``shown``
    stretches [(from, to)] of the count, one after the other."""
    out, t = [SimpleNamespace(t=t0 - 3 + k * step, clock=135) for k in range(int(3 / step))], t0   # waiting
    for a, b in shown:
        left = float(a)
        while left > b:
            out.append(SimpleNamespace(t=round(t, 2), clock=int(np.ceil(left))))
            t, left = t + step, left - step
    return out + [SimpleNamespace(t=round(t + k * step, 2), clock=0) for k in range(20)]


def test_a_video_that_misses_the_end_of_the_match_ends_when_the_clock_gets_to_0():
    auto = [SimpleNamespace(t=6.5 + k, clock=15 - k) for k in range(1, 15)]
    whole = match.match_clock(auto + _countdown((135, 0)))
    assert "cuts" not in whole and abs(whole["end"] - 159.5) <= 0.75
    cut = match.match_clock(auto + _countdown((135, 14)))          # 2023gal qm27: 14, then 0
    assert cut["start"] == whole["start"] and cut["teleop"] == whole["teleop"]
    assert cut["end"] == 24.5 + 121.0 and len(cut["cuts"]) == 1
    assert abs(cut["cuts"][0]["lost"] - 14.0) <= 1.0
    assert abs(match.match_seconds(cut, cut["end"]) - (whole["end"] - whole["start"])) <= 1.0
    assert scorebox.video_second(whole, 30.0) == whole["end"] - 30.0
    assert abs(scorebox.video_second(cut, 30.0) - (whole["end"] - 30.0)) <= 1.0     # 30 s left is still shown
    assert scorebox.video_second(cut, 5.0) == cut["cuts"][0]["t"]                   # 5 s left is not


def test_a_jump_in_the_middle_of_teleop_is_missing_video_but_a_misread_is_not():
    rows = _countdown((135, 80), (60, 0))
    got = match.match_clock(rows)
    assert abs(got["end"] - (24.5 + 115.0)) <= 1.0 and abs(got["cuts"][0]["lost"] - 20.0) <= 1.0
    rows = _countdown((135, 0))
    for r in rows:                       # "118" .. "110" read as "18" .. "10"
        if 110 <= r.clock <= 118:
            r.clock -= 100
    got = match.match_clock(rows)
    assert "cuts" not in got and abs(got["end"] - 159.5) <= 0.75


def test_a_robot_is_never_inside_the_grid():
    edge = F.GRID_DEPTH + F.ROBOT_HALF_M
    assert F.drivable(1.3, 2.0) == (pytest.approx(edge), 2.0)
    assert F.drivable(F.LENGTH - 1.3, 2.0) == (pytest.approx(F.LENGTH - edge), 2.0)
    assert F.drivable(0.3, 2.5) is None and F.drivable(8.0, -2.0) is None
    assert F.drivable(5.0, 4.0) == (5.0, 4.0)
    assert F.drivable(1.0, 7.0) == (1.0, 7.0)                 # beside the grid is open floor


# ------------------------------------------------------------------ pieces
def trace(state, piece="cone", hz=5):
    """``state``: one character per second: . empty, # hidden, X filled, x partly
    the piece's colour."""
    s = np.repeat(list(state), hz)
    return nodes.Trace("blue", "T", 0, piece, np.arange(len(s)) / hz, np.select([s == "X", s == "x"], [0.9, 0.3], 0.0),
                       np.where(s == ".", 1.0, 0.1))


def test_a_piece_is_dated_between_the_last_empty_and_first_filled_look():
    f = nodes.find_fill(trace("......##XXXXXX"))
    assert f.t_empty == pytest.approx(5.8) and f.t_filled == pytest.approx(8.0)
    assert f.t_empty <= f.t <= f.t_filled and f.sure == 1.0


def test_a_robot_carrying_a_piece_past_is_not_a_score():
    assert nodes.find_fill(trace("...X...........")) is None
    f = nodes.find_fill(trace("..X......XXXXXX"))
    assert f.t_filled == pytest.approx(9.0)


def test_a_node_takes_the_piece_that_was_seen_longer():
    a, b = trace("....XXXXXXXXXX", "cube"), trace("....XXX.......", "cone")
    a.row = b.row = "B"
    assert [f.piece for f in nodes.fills([a, b])] == ["cube"]


def test_a_floor_piece_seen_briefly_before_robots_hide_it_counts():
    a = trace("........XXX#####", "cube")
    a.row = "B"
    assert [f.t_filled for f in nodes.fills([a])] == [pytest.approx(8.0)]
    assert nodes.find_fill(trace("........X#######")) is None     # under 2 s: not enough


def floor(cone, cube, col=0):
    a, b = trace(cone, "cone"), trace(cube, "cube")
    for tr in (a, b):
        tr.row, tr.col = "B", col
    return [a, b]


def test_a_cone_lying_on_the_floor_spot_counts_but_not_the_one_next_door():
    lying = floor("....xxxx####", "....########")
    assert [f.piece for f in nodes.fills(lying)] == ["cone"]
    beside = floor("...XXXXXXXXX", "...#########", col=1)         # nearer the camera, shows in both
    assert [f.col for f in nodes.fills(lying + beside)] == [1]


def test_a_floor_piece_that_is_gone_at_the_end_does_not_count():
    assert nodes.fills(floor("....XXXXXXXXXXXXXXXX...", "....################...")) == []
    assert len(nodes.fills(floor("....XXXXXXXXXXXXXXXX...", "....###################"))) == 1   # one patch alone


def test_a_floor_piece_that_comes_and_goes_is_not_counted():
    a = trace("....XX.XX.XX.XX", "cube")
    a.row = "B"
    f = nodes.find_fill(a)
    assert f is not None and f.sure < nodes.FLOOR_SURE
    assert nodes.fills([a]) == []


def test_a_cone_partly_out_of_its_patch_counts_when_it_stays():
    f = nodes.find_fill(trace("....xxxx#xxxxxxx"))                # 2023cur_qm115: 34% yellow for a minute
    assert f is not None and f.t_filled == pytest.approx(4.0)
    assert nodes.find_fill(trace("....xxxxx#######")) is None     # 5 s: someone in yellow walking by
    assert nodes.find_fill(trace("....xxxxxxxxxxxx", "cube")) is None


def test_colour_behind_the_grid_is_not_a_piece():
    share = np.zeros((100, 2))
    share[:, 0] = 0.9                                   # a purple screen, there all match
    share[60:, 1] = 0.8                                 # a cube, set down later
    best = nodes._best_rest(share, 5)
    assert best[:60].max() == 0 and best[60:].min() == 0.8


def test_cubes_are_looked_for_all_over_their_shelf():
    assert len(nodes.patches(RIGHT, "blue", "M", 4, "cube")) == 12
    assert len(nodes.patches(RIGHT, "blue", "T", 3, "cone")) == 1


def test_links_use_each_node_once():
    row = lambda r, cs: {(r, c) for c in cs}
    assert scoring.links(row("T", range(9))) == 3
    assert scoring.links(row("T", (0, 1, 2, 3, 4)) | row("M", (4, 5, 6))) == 2


# ----------------------------------------------------------------- robots
def box_at(cal, x, y, z, wide=0.85, tall=robots.BUMPER_LOOK_M):
    """A bumper box as the detector would draw it for a robot centred at x, y."""
    c = C.camera_xyz(cal)
    d = np.array([x - c[0], y - c[1]])
    face = np.array([x, y]) - d / np.linalg.norm(d) * robots.HALF_ROBOT
    u, v = cal.field_to_image((face[0], face[1], z))
    k = cal.K[0, 0] / np.linalg.norm([face[0] - c[0], face[1] - c[1], z - c[2]])
    return (u - wide * k / 2, v - tall * k / 2, u + wide * k / 2, v + tall * k / 2)


@pytest.mark.parametrize("x,y,up", [(1.85, 2.2, False), (1.85, 4.4, False), (3.9, 2.8, True), (3.6, 1.9, True),
                                    (2.35, 3.9, False)])
def test_robots_are_placed_on_the_carpet_or_the_platform(x, y, up):
    z = robots.BUMPER_Z + (F.CS_TOP_Z if up else 0.0)
    xy, on = robots.locate(RIGHT, box_at(RIGHT, x, y, z))
    assert on is up
    assert np.hypot(xy[0] - x, xy[1] - y) < 0.35


def test_repeats_of_a_bumper_merge_but_neighbours_do_not():
    got = robots.merge([((0, 0, 100, 30), "red", .5), ((5, 2, 60, 28), "red", .9), ((90, 0, 190, 30), "red", .8),
                        ((5, 2, 60, 28), "blue", .7)])
    assert sorted((b[0][0], b[1], b[2]) for b in got) == [(0, "red", .9), (5, "blue", .7), (90, "red", .8)]


def seen(t, xy, probs, al="blue", up=False):
    return robots.Seen(t, nodes.VIEW[al], al, xy, (0, 0, 80, 25), 0.9, probs, on_platform=up)


SURE = {"1": 0.97, "2": 0.02, "3": 0.01}


def test_a_title_card_before_the_match_is_not_a_piece():
    """2023cur_qm1: the video opens on a yellow logo, the cone came 15 s later."""
    tr = trace("XXX......XXXXXX")
    assert nodes.find_fill(tr, tr.t[3]).t > tr.t[7]


def test_the_robot_in_front_of_the_node_scored():
    fill = nodes.Fill("blue", "T", 0, "cone", 10.0, 9.4, 10.2, 50, 1.0)
    here = [seen(t, (1.8, F.node_y(0) + .1), SURE) for t in np.arange(8.6, 10.4, .2)]
    there = [seen(t, (1.8, F.node_y(6)), {"1": .01, "2": .98, "3": .01}) for t in np.arange(8.6, 10.4, .2)]
    tracks = scoring.link(here + there)
    assert len(tracks) == 2
    team, share, _ev, n = scoring.who(fill, tracks)
    assert team == "1" and share > 0.9 and n >= 5


def test_nobody_is_named_when_no_robot_was_there():
    fill = nodes.Fill("blue", "T", 0, "cone", 10.0, 9.4, 10.2, 50, 1.0)
    assert scoring.who(fill, scoring.link([seen(10, (7.0, 4.0), SURE)]))[0] is None
    # the main tracker stands in
    assert scoring.who(fill, [], [(9.9, "3", (1.8, F.node_y(0)))])[0] == "3"


def test_two_clearly_different_numbers_never_join():
    a = [seen(t, (1.8, 2.0), SURE) for t in (1, 1.2, 1.4)]
    b = [seen(t, (1.8, 2.1), {"1": .01, "2": .98, "3": .01}) for t in (1.6, 1.8)]
    assert len(scoring.link(a + b)) == 2


# ---------------------------------------------------------------- balance
def station(share):
    t = np.arange(0, 20, .2)
    return B.Station("blue", t, np.full(len(t), share))


@pytest.mark.parametrize("share,state", [(0.8, "level"), (0.0, "tilted"), (0.09, "unclear")])
def test_level_and_tilted(share, state):
    assert station(share).state(10, 12)[0] == state


def test_an_unnamed_robot_at_the_node_is_not_ignored():
    """2023cur_qm33, blue floor spot 1: 4003 had just left, the robot that
    scored had no name, and 4003 got the piece with full certainty."""
    fill = nodes.Fill("blue", "B", 0, "cone", 10.0, 9.4, 10.2, 50, 1.0)
    y = F.node_y(0)
    leaving = [(7.2, "4003", (2.5, 0.1))]
    there = [(9.8, "?blue", (2.1, y)), (10.2, "?blue", (2.0, y))]
    assert scoring.who(fill, [], leaving + there)[0] is None
    # named at the node most of the time: still theirs
    assert scoring.who(fill, [], [(9.7, "3616", (2.1, y)), (10.0, "3616", (2.0, y)), (10.3, "?blue", (2.0, y))])[0] == "3616"
    # the other alliance's robots, named or not, do not count
    near = [(10.0, "5940", (2.0, y)), (10.0, "?red", (2.0, y)), (9.8, "3616", (2.2, y))]
    assert scoring.who(fill, [], near, ["7220", "4003", "3616"])[:2] == ("3616", 1.0)


def test_the_tracker_rows_keep_unnamed_robots_apart():
    meta = {"frames": [{"frame_num": 30, "robots": [
        {"slot": "R1", "team_number": 5940, "field_pos": [14.0, 2.0]}, {"slot": "B2", "field_pos": [3.0, 1.0]},
        {"slot": "B3", "team_number": "4003", "field_pos": None}]}]}
    assert match.tracker_rows(meta, 30.0) == [(1.0, "5940", (14.0, 2.0)), (1.0, "?blue", (3.0, 1.0))]


def test_balance_points_and_who_is_on():
    up = [seen(t, (3.9, 2.8), SURE, up=True) for t in np.arange(10, 14, .2)]
    down = [seen(t, (1.8, 4.4), {"1": .01, "2": .98, "3": .01}) for t in np.arange(10, 14, .2)]
    b = B.assess(station(0.8), "endgame", 10.0, scoring.link(up + down)).public()
    assert b["docked"] == ["1"] and b["engaged"] and b["points"] == 10
    tipped = B.assess(station(0.0), "endgame", 10.0, scoring.link(up)).public()
    assert not tipped["engaged"] and tipped["points"] == 6


def close(cam, wall, y, probs, n=5, u=100, up=True):
    return [robots.Seen(160 + .7 * k, cam, "blue", (wall, y), (u, 50, u + 60, 80), .8, probs, on_platform=up)
            for k in range(n)]


TWO = {"1": 0.02, "2": 0.96, "3": 0.02}
DIM = {"1": 0.34, "2": 0.33, "3": 0.33}


def test_the_main_camera_tells_on_from_beside():
    rows = close("main", 3.7, 2.6, SURE) + close("main", 2.1, 4.0, TWO, u=300)
    assert B.from_close_ups(rows, "blue", ["1", "2", "3"], 159.5, 164.5) == {"1": True, "2": False}


def test_a_robot_missing_from_the_field_is_hidden_on_the_platform():
    rows = close("main", 3.7, 2.6, SURE) + close("main", 2.1, 4.0, TWO, u=300) + close("wide", 2.1, 4.0, TWO, u=300)
    b = B.assess(station(0.8), "endgame", 159.5, [], close=rows, teams=["1", "2", "3"])
    assert b.docked == ["1", "3"] and b.hidden == ["3"]
    # seen somewhere else, number or not: nobody is hidden
    rows += close("wide", 9.0, 5.0, DIM, u=700)
    assert B.assess(station(0.8), "endgame", 159.5, [], close=rows, teams=["1", "2", "3"]).docked == ["1"]


# --------------------------------------------------- names, results, event
def test_corner_names_go_only_to_unnamed_robots_at_the_same_spot():
    tracks = scoring.link([seen(t, (1.8, 2.0), SURE) for t in np.arange(0, 3, .2)])
    frames = [{"frame_num": k * 10, "robots": [{"slot": "B1", "field_pos": [1.9, 2.2], "team_number": None},
                                               {"slot": "B2", "field_pos": [6.0, 6.0], "team_number": None},
                                               {"slot": "R1", "field_pos": [1.9, 2.2], "team_number": "9"}]}
              for k in range(8)]
    got = names.fill(frames, 30.0, tracks)
    assert got["named_frames"] == 8 and got["compared"] == 0
    assert [r["team_number"] for r in frames[3]["robots"]] == ["1", None, "9"]


def result():
    fill = lambda row, col, piece, t: nodes.Fill("blue", row, col, piece, t, t - .4, t + .2, 60, 1.0)
    rows = [seen(t, (1.8, F.node_y(c)), SURE) for c, t0 in ((0, 8), (4, 40), (2, 60)) for t in np.arange(t0 - 1.5, t0 + .4, .2)]
    rows += [seen(t, (3.9, 2.8), SURE, up=True) for t in np.arange(159, 164, .2)]
    t = np.arange(0, 170, .2)
    obs = {"match_key": "2023tst_qm1", "roster": {"red": ["7", "8", "9"], "blue": ["1", "2", "3"]},
           "clock": {"start": 6.5, "auto_end": 21.5, "teleop": 24.5, "end": 159.5},
           "fills": [fill("T", 0, "cone", 8.0), fill("M", 4, "cube", 40.0), fill("B", 2, "cone", 60.0)],
           "stations": {a: B.Station(a, t, np.full(len(t), .8)) for a in ("red", "blue")},
           "tracks": scoring.link(rows), "grid_tags": {}, "corner_pictures": len(rows), "score_box": {},
           "seconds": 1.0}
    return match.conclude(obs)


def test_a_match_adds_up_per_team(tmp_path):
    res = result()
    t = res["teams"]["1"]
    assert (t["pieces"], t["auto"], t["points"]) == (3, 1, 6 + 3 + 2)
    assert t["endgame_balance"] == "engaged" and t["cycle_s"] == 20.0
    job.save(res, tmp_path / job.FILE)
    assert job.load(tmp_path) == json.loads(json.dumps(res, default=float))


def test_compare_counts_every_node_and_robot():
    res = result()
    empty = lambda: {r: ["None"] * 9 for r in "BMT"}
    final = empty()
    final["T"][0], final["M"][4], final["B"][3] = "Cone", "Cube", "Cube"     # low: one column off
    side = lambda grid, dock: {"autoCommunity": empty(), "teleopCommunity": grid, "links": [],
                               "endGameBridgeState": "Level", "autoBridgeState": "NotLevel",
                               **{f"endGameChargeStationRobot{i}": d for i, d in enumerate(dock, 1)}}
    off = {"score_breakdown": {"blue": side(final, ("Docked", "None", "None")), "red": side(empty(), ("None",) * 3)},
           "alliances": {"blue": {"team_keys": ["frc1", "frc2", "frc3"]}, "red": {"team_keys": ["frc7", "frc8", "frc9"]}}}
    c = match.compare(res, off)
    assert (c["node_right"], c["node_total"]) == (52, 54)
    assert (c["dock_right"], c["dock_total"]) == (12, 12) and (c["level_right"], c["level_total"]) == (1, 1)


def test_event_table_ranks_by_points():
    res = result()
    rows = summary.teams([res, res])
    assert rows[0]["team"] == "1" and rows[0]["matches"] == 2 and rows[0]["points_per_match"] == 11
    assert rows[0]["spots"][0][0] == 2 and rows[0]["endgame_balance"]["engaged"] == 2


def test_2023_jobs_keep_their_corner_views():
    from web.job_config import JobConfig
    cfg = JobConfig()
    assert cfg.corner_per_match_calib and cfg.corner_drop_on_fail
    job.set_config(cfg)
    assert not (cfg.corner_per_match_calib or cfg.corner_drop_on_fail or cfg.calib_auto_on_move)


def test_2023_jobs_cap_sam_unless_the_job_chose():
    from web.job_config import JobConfig
    cfg = JobConfig()
    job.set_config(cfg)
    assert cfg.selective_sam_budget_frac == cfg.selective_corner_budget_frac == job.SAM_BUDGET
    cfg = JobConfig()
    cfg.selective_sam_budget_frac = 0.5
    job.set_config(cfg)
    assert cfg.selective_sam_budget_frac == 0.5 and cfg.selective_corner_budget_frac == job.SAM_BUDGET


def test_an_event_that_is_not_set_up_says_so():
    assert "2023none.json" in job.calibration_note("2023none")


def station_case(piece="cube", alliance="blue", col=2, t=140.0, jump=False):
    p = {"alliance": alliance, "team": "1", "sure": 1.0, "piece": piece, "row": "low", "column": col,
         "period": "teleop", "points": 2, "video_s": t, "view": "corner_right", "match_s": t - 6.5, "evidence": {}}
    box = {"red": [], "blue": []}
    if jump:
        box[alliance] = [(t + 1.8, 2, 100)]
    return {"pieces": [p], "clock": {"start": 6.5, "auto_end": 21.5, "teleop": 24.5, "end": 159.5},
            "score_box": box, "behind_station": {"blue": [1, 2, 3, 4], "red": [6, 7, 8, 9]}}


@pytest.mark.parametrize("kw,set_aside", [
    ({}, True),                                    # endgame, behind the station, no points for it
    ({"jump": True}, False),                       # the score box has its 2 points
    ({"t": 120.0}, False),                         # before the endgame
    ({"alliance": "red", "col": 7}, False),        # red bumpers do not look like a cube
    ({"piece": "cone"}, False),                    # nor blue ones like a cone
    ({"col": 6}, False),                           # a spot the station does not hide
    ({"t": 150.0, "jump": True}, True),            # the last 12 s cannot be checked: not enough
])
def test_a_robot_on_the_charge_station_is_not_a_cube(kw, set_aside):
    assert scorecheck.lookalikes(station_case(**kw)) == ([0] if set_aside else [])


def test_a_cube_the_score_clearly_paid_for_is_no_bumper():
    case = station_case()
    assert scorecheck.lookalikes(case) == [0]
    case["paid_floor"] = [["blue", 2]]           # ledger.paid(): put down while hidden, paid later
    assert scorecheck.lookalikes(case) == []


def test_revise_sets_aside_once_and_adds_up_again():
    res = result()
    extra = station_case()["pieces"][0]
    res["pieces"].append(dict(extra, team="1"))
    res.pop("set_aside", None)
    out = match.revise(res, behind={"blue": [1, 2, 3, 4], "red": [6, 7, 8, 9]})
    assert len(out["pieces"]) == len(res["pieces"]) - 1 and out["set_aside"][0]["column"] == 2
    assert "charge station" in out["set_aside"][0]["reason"]
    assert out["teams"]["1"] == result()["teams"]["1"]          # as if the cube had never been seen
    assert match.revise(out) == out                               # applied once


def test_spots_behind_the_charge_station_on_curie():
    from web.chargedup import calibrate
    from web.field import store
    from web.field.match_order import select_epoch
    got = {}
    for al, cam in nodes.VIEW.items():
        vs = [v for v in store.load_versions("2023cur", cam) if (v.get("source") or {}).get("method") == "chargedup"]
        if not vs:
            pytest.skip("no Curie calibration here")
        cal = select_epoch(vs, "2023cur_qm60")["calibration"]
        got[al] = nodes.behind_station(cal, al, calibrate.camera_xyz(cal))
    assert got == {"blue": [1, 2, 3, 4], "red": [6, 7, 8, 9]}


def test_an_unclear_station_with_robots_on_it_counts_as_level():
    res = result()
    b = next(x for x in res["balance"] if x["alliance"] == "blue" and x["period"] == "endgame")
    b.update(state="unclear", engaged=False)
    out = match.revise(res)
    nb = next(x for x in out["balance"] if x["alliance"] == "blue" and x["period"] == "endgame")
    assert nb["docked"] and nb["state"] == "level" and nb["level_assumed"] and nb["engaged"]
    assert match.revise(out) == out


def test_mobility_is_left_or_unknown_never_a_guess_that_it_stayed():
    clock = {"start": 10.0, "auto_end": 25.0}
    far = next(x for x in np.linspace(0.0, F.LENGTH, 400) if F.from_wall("blue", x) > F.COMMUNITY_X[1] + 1.0)
    near = next(x for x in np.linspace(0.0, F.LENGTH, 400) if F.from_wall("blue", x) < F.COMMUNITY_X[1] - 1.0)
    rows = [(12.0, "1", (far, 4.0)), (12.5, "1", (far, 4.0)),            # seen out in the field
            *[(10.5 + i, "2", (near, 4.0)) for i in range(14)]]          # seen at home all auto long
    got = match.mobility([], rows, {"blue": ["1", "2", "3"], "red": []}, clock)
    assert got == {"1": True, "2": None, "3": None}


def test_one_robot_docks_in_auto_the_one_the_corner_camera_saw_on_it():
    robots = {"1": 1.0, "2": 1.0, "3": 0.0}
    looks = {"1": ({1.0, 1.2}, {1.0, 1.2, 1.4, 1.6}), "2": (set(), {1.0, 1.2, 1.4, 1.6})}
    assert B.one_in_auto(robots, looks) == {"1": 1.0, "2": 0.0, "3": 0.0}
    assert B.one_in_auto({"1": 1.0, "2": 0.2}, looks) == {"1": 1.0, "2": 0.2}      # one already


# ------------------------------------------------------------------ the score on screen
def test_the_score_on_screen_drops_a_floor_piece_never_paid_and_adds_one_that_was():
    clock = {"start": 5.0, "auto_end": 20.0, "teleop": 23.5, "end": 158.5}
    fill = lambda row, col, t: nodes.Fill("blue", row, col, "cone", t, t - 1, t, 50, 1.0, "corner_right")
    real, high, ghost = fill("B", 4, 40.0), fill("T", 0, 60.0), fill("B", 8, 50.0)
    box = {"blue": [(42.0, 2, 2), (62.0, 5, 7)]}
    assert ledger.settle([real, high, ghost], box, clock, {}) == [real, high]
    assert ledger.settle([real, high], {"blue": []}, clock, {}) == [real, high]
    box["blue"].append((90.0, 2, 9))
    got = ledger.settle([real, high], box, clock, {("blue", 7): ("cube", 85.0)})
    assert [(f.col, f.piece) for f in got if f not in (real, high)] == [(7, "cube")]


def test_in_auto_the_score_box_says_whether_a_robot_docked():
    b = lambda: B.Balance("blue", "auto", "level", 1.0, {"1": 0.9, "2": 0.6})
    assert B._scored_in_auto(b(), 20.0, [], [(22.0, 12, 30)]).docked == ["1"]
    assert B._scored_in_auto(b(), 20.0, [], [(12.0, 12, 30), (21.0, 6, 36)]).docked == []


def test_a_corner_camera_that_was_moved_far_is_followed_when_three_tags_say_so():
    near = C._look_at([8.4, 8.3, 0.75], [15.7, 2.5, 0.6])
    far = C._look_at([8.55, 7.55, 0.75], [15.7, 2.5, 0.6])
    K, D = np.array([[1130, 0, 465], [0, 1130, 250], [0, 0, 1.0]]), np.zeros(5)
    cal = lambda p: CameraCalibration(K=K, D=D, rvec=p[0].reshape(3, 1), tvec=p[1].reshape(3, 1), image_size=(931, 446),
                                      field_season=C.LAYOUT, mode="pinhole", rms_error=0.0)
    see = lambda ids: {i: cv2.projectPoints(F.tag_corners(i, C._tags()[i]["t"]), far[0], far[1], K, D)[0].reshape(-1, 2) for i in ids}
    assert np.allclose(C.camera_xyz(C.repose(cal(near), see((1, 2, 3)))[0]), [8.55, 7.55, 0.75], atol=0.05)
    assert C.camera_xyz(C.repose(cal(near), see((1, 2)))[0])[1] == pytest.approx(8.3)     # two tags: not sure enough


def test_a_piece_with_nobody_close_by_goes_to_the_robot_that_was_there_a_little_earlier():
    fill = nodes.Fill("blue", "T", 4, "cube", 60.0, 59.5, 60.2, 50, 1.0)
    y = F.node_y(4)
    early = scoring.Track()
    for k in range(8):                       # 5 s before the cube showed, half a metre to the side
        early.add(seen(55.0 + 0.2 * k, (1.6, y + 0.5), SURE))
    assert scoring._who(fill, [early])[0] is None
    assert scoring.who(fill, [early])[0] == "1"
    assert scoring.who(fill, [])[0] is None


def test_a_robot_scores_one_piece_at_a_time_so_the_doubtful_second_goes_to_a_teammate():
    fill = lambda col, t: nodes.Fill("blue", "T", col, "cone", t, t - 0.5, t + 0.2, 50, 1.0)
    sure = scoring.Score(fill(0, 10.0), "teleop", 0.0, 5, "1", 1.0, {"1": 3.0}, 5)
    doubtful = scoring.Score(fill(2, 12.0), "teleop", 0.0, 5, "1", 0.7, {"1": 1.0, "2": 0.5}, 3)
    scoring.one_at_a_time([sure, doubtful], {"blue": ["1", "2", "3"]}, {})
    assert (sure.team, doubtful.team) == ("1", "2")


def test_a_piece_nobody_was_seen_scoring_goes_to_the_robot_that_could_have_been_there():
    f = nodes.Fill("blue", "M", 3, "cone", 50.0, 49.0, 50.5, 50, 1.0)
    piece = scoring.Score(f, "teleop", 0.0, 3, None, 0.0, {}, 0)
    at_node = (F.GRID_DEPTH + F.ROBOT_HALF_M, F.node_y(3))
    seen = {"1": np.array([[47.0, 11.0, 2.0], [53.0, 11.5, 2.0]]),
            "2": np.array([[46.0, at_node[0] + 1.0, at_node[1]], [54.0, at_node[0] + 1.5, at_node[1]]]),
            "3": np.array([[47.0, 12.0, 6.0], [53.0, 12.5, 6.0]])}
    scoring.nobody_seen([piece], {"blue": ["1", "2", "3"]}, seen)
    assert piece.team == "2"
    piece.team = None                         # a robot never seen then could have been anywhere: the
    del seen["1"]                             # one whose number nobody could read, most often
    scoring.nobody_seen([piece], {"blue": ["1", "2", "3"]}, seen)
    assert piece.team == "1"


def test_a_robot_last_seen_far_out_in_the_field_is_not_hidden_on_the_station():
    on_station = (F.to_field("blue", (F.CS_X[0] + F.CS_X[1]) / 2), (F.CS_Y[0] + F.CS_Y[1]) / 2)
    assert not B._outside("blue", on_station)
    assert B._outside("blue", (F.LENGTH / 2, 4.0))                      # midfield
    assert not B._outside("red", (F.to_field("red", 2.0), 1.0))          # by its own grid
