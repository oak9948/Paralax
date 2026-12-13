"""Choosing one video per match when TBA lists several (web/tba.py)."""
import asyncio

from web.tba import pick_match_videos


def _m(key, *videos):
    return {"key": key, "videos": [{"type": "youtube", "key": v} for v in videos]}


def _pick(matches, channels):
    async def fn(v):
        return channels.get(v)
    return asyncio.run(pick_match_videos(matches, fn))


def test_team_pov_listed_first_loses_to_the_event_channel():
    ms = [_m("qm1", "pov", "cast1"), _m("qm2", "cast2"), _m("qm3", "cast3"), _m("qm4")]
    ch = {"pov": "team", "cast1": "first", "cast2": "first", "cast3": "first"}
    assert _pick(ms, ch) == {"qm1": "cast1", "qm2": "cast2", "qm3": "cast3", "qm4": None}


def test_first_video_when_channels_are_unknown_and_timestamps_are_dropped():
    ms = [_m("qm1", "a?t=16", "a"), _m("qm2", "b", "c"), _m("qm3", "d")]
    assert _pick(ms, {}) == {"qm1": "a", "qm2": "b", "qm3": "d"}
