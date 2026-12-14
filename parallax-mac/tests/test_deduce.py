from web.chargedup import deduce, robots, scoring

TEAMS = {"blue": ["1", "2", "3"], "red": []}


def look(t, xy, probs=None):
    return robots.Seen(t, "corner_right", "blue", xy, (0, 0, 9, 9), 0.9, probs or {})


def rows(team, xy, n=12):
    return [(10 + k * .2, team, xy) for k in range(n)]


def track(probs=None, n=8):
    return scoring.link([look(10 + k * .2, (2.0, 1.0), probs) for k in range(n)])


def test_the_third_robot_is_named_when_the_other_two_are_elsewhere():
    tr = track()
    assert deduce.name_tracks(tr, rows("1", (8, 4)) + rows("2", (12, 6)), TEAMS) == 1
    assert max(tr[0].probs, key=tr[0].probs.get) == "3" and tr[0].probs["3"] < 0.95


def test_no_guess_when_a_teammate_is_near_or_unseen_or_the_look_is_short():
    far = rows("1", (8, 4))
    assert deduce.name_tracks(track(), far + rows("2", (3.5, 1.0)), TEAMS) == 0
    assert deduce.name_tracks(track(), far, TEAMS) == 0
    assert deduce.name_tracks(track(n=3), far + rows("2", (12, 6)), TEAMS) == 0


def test_a_number_that_rules_the_team_out_wins():
    assert deduce.name_tracks(track({"1": .5, "2": .49, "3": .01}), rows("1", (8, 4)) + rows("2", (12, 6)), TEAMS) == 0


def test_tracker_frames():
    frames = [{"frame_num": k * 6, "robots": [
        {"slot": "B1", "team_number": "1", "field_pos": [8, 4]}, {"slot": "B2", "team_number": "2", "field_pos": [12, 6]},
        {"slot": "B3", "team_number": None, "field_pos": [2, 1]}]} for k in range(10)]
    assert deduce.name_frames(frames, 30.0, TEAMS) == 10 and frames[0]["robots"][2]["team_number"] == "3"
