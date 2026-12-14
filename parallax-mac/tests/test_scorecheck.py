from web.chargedup import scorecheck as X


def p(t, pts):
    return {"video_s": t, "points": pts}


def test_a_jump_confirms_the_piece_before_it_and_links_add_five():
    got = X.check([p(50, 3), p(60, 5), p(70, 2)], [(51.8, 3, 3), (62, 10, 13)], 30, 150)
    assert got["confirmed"] == [0, 1] and got["unconfirmed"] == [2] and got["unexplained"] == []


def test_points_nobody_scored_are_reported():
    assert X.check([p(50, 3)], [(51.8, 3, 3), (80, 2, 5)], 30, 150)["unexplained"] == [(80, 2)]


def test_two_pieces_can_share_a_jump():
    assert X.check([p(50, 3), p(50.5, 5)], [(52, 8, 8)], 30, 150)["confirmed"] == [0, 1]
