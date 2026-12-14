"""scripts/explorer.py: the numbers behind the explorer page. No video."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("explorer_script", ROOT / "scripts" / "explorer.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)


def meta(n=60, fps=30.0, step=10, team=5940, speed=1.0):
    """One robot driving along x at `speed` m/s, sampled every `step` frames."""
    return {"_fps": fps, "frames": [{"frame_num": i * step, "robots": [
        {"team_number": team, "field_pos": [1 + speed * i * step / fps, 4.0]}, {"team_number": None, "field_pos": [9, 2]}]}
        for i in range(n)]}


def test_a_path_is_thinned_and_its_distance_is_driven_distance():
    got = X.paths(meta(), 0.0, 20.0)
    assert list(got) == ["5940"]
    p = got["5940"]
    assert p["metres"] == pytest.approx(20, abs=1) and p["seen"] == pytest.approx(20, abs=0.5)
    gaps = [b[0] - a[0] for a, b in zip(p["path"], p["path"][1:])]
    assert min(gaps) >= 1 / X.PATH_HZ - 0.06


def test_a_jump_is_not_driving():
    m = meta()
    for f in m["frames"][30:]:
        f["robots"][0]["field_pos"][0] += 6          # the name moved to another robot
    assert X.paths(m, 0.0, 20.0)["5940"]["metres"] == pytest.approx(20, abs=1)


def test_tracked_counts_six_robots_and_names_only_the_followed():
    assert X.tracked(meta(), 0, 10 ** 9) == (round(2 / 6, 4), 0.5)


def res_and_official():
    al = {"pieces": 1, "auto": 0, "points": 5, "high": 1, "mid": 0, "low": 0, "cones": 1, "cubes": 0, "cycle_s": None,
          "auto_balance": "no", "endgame_balance": "docked", "alliance": "red"}
    res = {"match_key": "2023cur_qm1", "clock": {"start": 10.0, "auto_end": 25.0, "teleop": 28.0, "end": 163.0},
           "pieces": [{"alliance": "red", "team": "1", "sure": 0.9, "piece": "cone", "row": "high", "column": 1,
                       "period": "teleop", "points": 5, "video_s": 40.0, "view": "corner_left", "match_s": 30.0,
                       "evidence": {"1": 3.0, "2": 0.01}}],
           "balance": [{"alliance": "red", "period": "endgame", "state": "level", "docked": ["1"]}],
           "links": {"red": 0, "blue": 0}, "score_box": {"red": [(40.0, 5, 5)], "blue": []}, "teams": {"1": al},
           "official": {"node_wrong": [["red", "low", 3, "cube", None], ["blue", "mid", 2, None, "cone"]],
                        "level_right": 1, "level_total": 1, "dock_right": 12, "dock_total": 12}}
    side = {"endGameChargeStationRobot1": "Docked", "endGameBridgeState": "Level", "links": []}
    tba = {"key": "2023cur_qm1", "match_number": 1, "videos": [{"type": "youtube", "key": "abc"}],
           "alliances": {"red": {"team_keys": ["frc1", "frc2", "frc3"], "score": 15},
                         "blue": {"team_keys": ["frc4", "frc5", "frc6"], "score": 0}},
           "score_breakdown": {"red": side, "blue": {"links": []}}}
    return res, tba


def test_a_2023_match_splits_floor_mistakes_from_the_rest(monkeypatch):
    monkeypatch.setattr(X, "newest_replay", lambda key: None)
    m = X.match_2023(*res_and_official())
    assert m["acc"]["low"] == [17, 18] and m["acc"]["high"] == [35, 36] and m["acc"]["named"] == [1, 1]
    assert m["balance"][0]["real"] == ["1"] and m["balance"][0]["real_level"]
    assert m["pieces"][0]["ev"] == {"1": 3.0} and m["line"]["red"] == [[30.0, 5]] and m["yt"] == "abc"
