"""Naming unread windows by looks (web/field/window_looks.py): pure parts."""
import numpy as np
import pytest

from web.field import window_labels as wl
from web.field import window_looks as lk

RED, BLUE = ["1", "2", "3"], ["4", "5", "6"]
DIRS = {t: np.eye(8)[j] for j, t in enumerate(RED + BLUE)}
FPS, STEP, N = 30.0, 10, 12                        # 3 frames a second, 4 s windows


def look(team, n=4, mix=None, amount=0.0):
    v = DIRS[team] + (DIRS[mix] * amount if mix else 0)
    return np.tile(v / np.linalg.norm(v), (n, 1))


def build(plan):
    """``plan``: slot -> [(team the robot looks like, read?) or None] per 4 s
    window. Robots stand still. Returns the arguments of name_windows."""
    n_win = max(len(v) for v in plan.values())
    frames = [{"frame_num": i * STEP, "robots": []} for i in range(n_win * N)]
    windows, digit, embs, lab, bumpers = [], {}, {}, {}, {}
    for s, (slot, row) in enumerate(sorted(plan.items())):
        for k, cell in enumerate(row):
            if cell is None:
                continue
            idx = list(range(k * N, (k + 1) * N))
            for i in idx:
                frames[i]["robots"].append({"slot": slot, "field_pos": [1.0, 1.5 * s]})
            wid = len(windows)
            windows.append(wl.Window(wid, slot, 0, idx, idx[::3]))
            team, read = cell[0], cell[1]
            embs[wid] = cell[2] if len(cell) > 2 else look(team)
            col = "red" if slot[0] == "R" else "blue"
            for k in range(1, 5):
                bumpers[(wid, k)] = cell[3][k - 1] if len(cell) > 3 else (col, None)
            if read:
                digit[wid] = (team, 0.99)
                for i in idx:
                    lab[(i, slot)] = (team, wl.RANK_DIGITS, 0.99, N)
    return dict(frames=frames, windows=windows, lab=lab, digit=digit, embs=embs, fps=FPS,
                ks={w: [1, 2, 3, 4] for w in embs}, bumpers=bumpers,
                red=RED, blue=BLUE, rank=wl.RANK_LOOKS)


def reads(team, k=8):
    return [(team, True)] * k


def plan_with(cell, r3=None):
    return {"R1": reads("1") + [cell], "R2": reads("2") + [None],
            "R3": reads("3") + [r3]}


def test_an_unread_window_takes_the_team_it_looks_like():
    a = build(plan_with(("1", False)))
    before = dict(a["lab"])
    st, _ = lk.name_windows(**a)
    assert st["looks_named"] == 1 and st["looks_frames"] == N and st["looks_off"] is None
    assert all(a["lab"][(i, "R1")][:2] == ("1", wl.RANK_LOOKS) for i in range(8 * N, 9 * N))
    assert {k: a["lab"][k] for k in before} == before      # nothing already named changed


def test_a_close_call_stays_unnamed():
    a = build(plan_with(("1", False, look("1", mix="2", amount=0.95))))
    assert lk.name_windows(**a)[0]["looks_named"] == 0


def test_a_robot_unlike_every_team_stays_unnamed():
    a = build(plan_with(("1", False, np.tile(np.eye(8)[7], (4, 1)))))
    assert lk.name_windows(**a)[0]["looks_named"] == 0


def test_a_team_already_on_another_slot_is_not_named_twice():
    a = build(plan_with(("3", False), r3=("3", True)))
    st, rec = lk.name_windows(**a)
    assert st["looks_named"] == 0
    assert [r["why"] for r in rec if r["truth"] is None] == ["team is on another slot"]


def test_two_unread_windows_that_look_the_same_name_only_one():
    a = build({"R1": reads("1") + [("1", False)], "R2": reads("2") + [("1", False)],
               "R3": reads("3") + [None]})
    assert lk.name_windows(**a)[0]["looks_named"] == 1


def test_no_names_when_a_team_was_never_read():
    a = build({"R1": reads("1") + [("1", False)], "R2": reads("2") + [None]})
    assert lk.name_windows(**a)[0]["looks_named"] == 0


def test_a_match_that_fails_its_self_test_gets_no_names():
    a = build(plan_with(("1", False)))
    for team, other in (("1", "2"), ("2", "3"), ("3", "1")):   # one misread window each
        a["embs"][next(w for w, d in a["digit"].items() if d[0] == team)] = look(other)
    st, _ = lk.name_windows(**a)
    assert st["looks_named"] == 0 and st["looks_off"] == "self-test 21/24"


def test_one_misread_window_does_not_carry_a_team():
    a = build(plan_with(("1", False)))
    a["embs"][next(w for w, d in a["digit"].items() if d[0] == "2")] = look("1")
    st, _ = lk.name_windows(**a)
    assert st["looks_named"] == 1 and st["looks_off"] is None
    assert a["lab"][(8 * N, "R1")][0] == "1"


def test_a_robot_that_could_not_have_driven_there_stays_unnamed():
    here = (10.0, 12.0, (0.0, 0.0), (0.0, 0.0))
    assert lk.reachable(here, [(5.0, 9.0, (5.0, 0.0), (5.0, 0.0))])
    assert not lk.reachable(here, [(5.0, 9.9, (5.0, 0.0), (5.0, 0.0))])
    assert not lk.reachable(here, [(12.1, 15.0, (5.0, 0.0), (5.0, 0.0))])
    assert lk.reachable(here, [])


def test_frames_another_pass_cleared_are_left_alone():
    a = build(plan_with(("1", False)))
    a["lab"][(8 * N, "R1")] = None
    lk.name_windows(**a)
    assert a["lab"][(8 * N, "R1")] is None
    assert a["lab"][(8 * N + 1, "R1")][0] == "1"


def probs(**p):
    return {**{t: 0.01 for t in RED + BLUE}, **{k[1:]: v for k, v in p.items()}}


def test_part_of_a_number_settles_a_close_call():
    close = look("1", mix="2", amount=0.95)
    a = build(plan_with(("1", False, close, [("red", probs(_1=0.05, _2=0.9))] * 4)))
    assert lk.name_windows(**a)[0]["looks_named"] == 1
    assert a["lab"][(8 * N, "R1")][0] == "2"


def test_a_misread_digit_cannot_overrule_clear_looks():
    a = build(plan_with(("1", False, look("1"), [("red", probs(_1=0.0, _2=0.9))] * 4)))
    lk.name_windows(**a)
    assert a["lab"][(8 * N, "R1")][0] == "1"


def test_hidden_bumpers_name_nobody():
    a = build(plan_with(("1", False, look("1"), [(None, None)] * 4)))
    assert lk.name_windows(**a)[0]["looks_named"] == 0


def test_a_track_that_jumps_to_another_robot_is_named_only_where_it_shows_one():
    both = np.concatenate([look("1", n=2), look("2", n=2)])
    a = build(plan_with(("1", False, both)))
    st, _ = lk.name_windows(**a)
    got = [(a["lab"].get((i, "R1")) or [None])[0] for i in range(8 * N, 9 * N)]
    assert st["looks_split"] == 1
    assert got == ["1"] * 4 + [None] * 8                # samples at 0 and 3: one robot, then the swap


def test_a_robot_of_the_other_alliance_in_the_middle_stops_the_name():
    P = lk.one_robot
    assert P([("1", .99), ("1", .9), "other", ("1", .99)]) == ("1", .99, 0, 1)
    assert P([("1", .99), None, ("1", .7), None]) == ("1", .99, None, None)
    assert P([("1", .99), None, None, None]) is None            # one picture is not enough
    assert P([("1", .9), ("1", .9), ("1", .9), ("1", .9)]) is None   # none of them is sure


def test_without_a_bumper_detector_looks_decide_alone():
    a = build(plan_with(("1", False)))
    a["bumpers"] = None
    assert lk.name_windows(**a)[0]["looks_named"] == 1


@pytest.mark.parametrize("u,v,ok", [(100, 100, True), (-200, 100, False)])
def test_robot_box_is_clamped_to_the_view(u, v, ok):
    box = lk.robot_box(u, v, 80, 1920, 723)
    assert (box is not None) is ok
    if ok:
        assert box == (40, 12, 160, 140)


def test_the_stage_runs_the_pass_only_when_asked_and_survives_a_broken_model():
    from tests.field.test_window_labels_student import FakeStudent, _run, _two_slots
    from tests.field.test_window_labels import FakeSession

    class Broken:
        def embed_crops(self, crops):
            raise RuntimeError("no model")

    def go(**kw):
        return wl.run_window_labels(_two_slots(), "video.mp4", tw._Cal(), FakeSession(),
                                    tw._params(reader="student_only", **kw), student=FakeStudent(),
                                    frame_source=tw._source, embedder=Broken())
    from tests.field import test_window_labels as tw
    off, on = go(), go(looks=True)
    assert "looks_named" not in off["stats"]
    assert on["aborted"] is None and on["stats"]["looks_failed"] == "RuntimeError: no model"
    assert on["labels"] == off["labels"]
