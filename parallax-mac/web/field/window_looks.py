"""Name unread track windows by what the robot looks like and the part of its
number that can be read (window_labels_looks).

The digit reader names a window only when it can read a whole number in it.
This pass takes every picture of the other windows and scores each team of the
slot's alliance on two things:

  * looks: how much the robot resembles that team in windows whose number WAS
    read, in the SAME match (S4 same-robot embedder, web/students/s4_embedder.py);
  * number: the reader's score for that team's number, which it has for every
    bumper even when it abstains. A "?817" says a lot about 8817 and little
    against 8877. It is weighed, never used to rule a team out: an unclear
    digit is often read as another one.

Local: no Jev call, no token. On bumpers the reader abstained on, inside
windows whose team is known (14 matches, 1,487 pictures): looks alone name 23%
at 99% right, both together 62% at 99%.

Pictures are judged one by one, because a track can jump to another robot
inside a window. The window, or the part of it that shows one robot, is named
when at least MIN_PICTURES pictures point to one team and one of them is sure.
A picture without a bumper of the slot's colour never counts for a team.

It runs last in the window-label stage and only writes frames that have no
label, so no name from another pass ever changes. A window also stays unnamed
when a team of its alliance has nothing to compare with, when the team is
already on another slot then, or when the robot could not have driven there
from where its number was last read, or on to where it is read next.

Each match tests itself: every digit-named window is guessed from the others
by looks alone (none within SELF_GAP_S). When too few of the accepted guesses
are right, the match gets no names from this pass.

Everything here is pure (no torch, no files)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

TOP_K = 3                 # a team's looks score is the mean over its TOP_K best-matching windows
MIN_NAMED = 2             # digit-named windows every team of the alliance needs
MIN_LOOKS = 0.50          # lowest similarity (cosine) of a picture that counts
LOOKS_WEIGHT = 16.0       # log-odds per unit of cosine
NUMBER_POWER = 2.0        # the reader's probabilities are at temperature 4; 2 fits best
NUMBER_FLOOR = 0.02       # a number never counts more against a team than this
SURE_P = 0.95             # a picture that can carry a name
AGAINST_P = 0.80          # a picture that speaks for another robot
MIN_PICTURES = 2          # pictures that point to the team, the sure one included
SELF_MIN_MARGIN = 0.12    # self-test: lead over the second team on the window's mean
SELF_GAP_S = 5.0          # self-test: compare only with windows this far away in time
SELF_MIN_N = 8            # accepted self-test guesses needed to trust the match
SELF_MIN_RIGHT = 0.90     # share of them that must be right
TRAVEL_BASE_M = 1.5       # plausible travel between two sightings ...
TRAVEL_SPEED_M_S = 6.0    # ... BASE + SPEED * seconds apart
# Robot box around the projected target, in projected bumper widths.
BOX_HALF_W, BOX_UP, BOX_DOWN = 0.75, 1.10, 0.50
MIN_CROP_PX = 24


def robot_box(u: float, v: float, bumper_px: float, w: int, h: int) -> Optional[tuple]:
    """(x0, y0, x1, y1) around the robot whose bumper is ``bumper_px`` wide at
    (u, v), clamped to the view; None when little of it is in view."""
    x0, x1 = int(max(0, u - BOX_HALF_W * bumper_px)), int(min(w, u + BOX_HALF_W * bumper_px))
    y0, y1 = int(max(0, v - BOX_UP * bumper_px)), int(min(h, v + BOX_DOWN * bumper_px))
    return (x0, y0, x1, y1) if min(x1 - x0, y1 - y0) >= MIN_CROP_PX else None


def looks_scores(emb: np.ndarray, photos: dict, teams: list) -> np.ndarray:
    """(n pictures, teams) similarity. ``emb``: (n, d) unit vectors; ``photos``:
    team -> [(m, d) per digit-named window]. Each named window counts once, by
    its best photo, so one misread window cannot carry a team."""
    out = []
    for t in teams:
        best = np.stack([(emb @ p.T).max(axis=1) for p in photos[t]], axis=1)
        out.append(np.sort(best, axis=1)[:, -TOP_K:].mean(axis=1))
    return np.stack(out, axis=1)


def number_scores(probs: Optional[dict], teams: list) -> np.ndarray:
    """Log score per team from the reader's probabilities for one bumper
    (window_student / DigitReader ``probs``), over ``teams`` only. Zeros when
    there are none."""
    p = np.array([float((probs or {}).get(t, 0.0)) for t in teams])
    if p.sum() <= 0:
        return np.zeros(len(teams))
    p = p ** NUMBER_POWER
    return np.log(p / p.sum() + NUMBER_FLOOR)


def judge(looks: np.ndarray, probs: Optional[dict], teams: list) -> tuple:
    """(best team, its probability) for one picture."""
    z = LOOKS_WEIGHT * looks + number_scores(probs, teams)
    z = np.exp(z - z.max())
    j = int(z.argmax())
    return teams[j], float(z[j] / z.sum())


def one_robot(pictures: list) -> Optional[tuple]:
    """``pictures``, in time order: (team, p) | "other" (another alliance's
    bumper) | None (nothing to go by). Returns (team, p, first, last): the
    team and the pictures it spans; first / last are None when the span is
    open to the window's start / end. None when no team is sure, or two are."""
    sure = {x[0] for x in pictures if isinstance(x, tuple) and x[1] >= SURE_P}
    best = None
    for team in sorted(sure):
        runs, cur = [], []
        for k, x in enumerate(pictures):
            if isinstance(x, tuple) and x[0] == team:
                cur.append(k)
            elif x == "other" or (isinstance(x, tuple) and x[1] >= AGAINST_P):
                runs.append(cur)
                cur = []
        runs.append(cur)
        for run in runs:
            ps = [pictures[k][1] for k in run]
            if len(run) < MIN_PICTURES or max(ps) < SURE_P:
                continue
            cand = (len(run), max(ps), team, run)
            if best is None or cand[:2] > best[:2]:
                best = cand
    if best is None:
        return None
    _n, p, team, run = best
    whole = not any(x == "other" or (isinstance(x, tuple) and x[0] != team and x[1] >= AGAINST_P)
                    for x in pictures)
    return team, p, None if whole else run[0], None if whole else run[-1]


def photo_sets(teams: list, named: dict, embs: dict, times: dict, away_from=None) -> Optional[dict]:
    """team -> [photos of each digit-named window]; None when a team has fewer
    than MIN_NAMED windows. ``away_from`` (start s, end s): leave out
    windows within SELF_GAP_S of it (self-test)."""
    out = {}
    for t in teams:
        rows = [embs[w] for w, name in named.items() if name == t and w in embs
                and (away_from is None or times[w][0] - away_from[1] >= SELF_GAP_S
                     or away_from[0] - times[w][1] >= SELF_GAP_S)]
        if len(rows) < MIN_NAMED:
            return None
        out[t] = rows
    return out


def reachable(here: tuple, sightings: list) -> bool:
    """``here`` and each sighting: (start s, end s, start xy, end xy). Checks
    the nearest sighting before and after ``here``."""
    before = [s for s in sightings if s[1] <= here[0]]
    after = [s for s in sightings if s[0] >= here[1]]
    pairs = []
    if before:
        s = max(before, key=lambda s: s[1])
        pairs.append((s[3], here[2], here[0] - s[1]))
    if after:
        s = min(after, key=lambda s: s[0])
        pairs.append((here[3], s[2], s[0] - here[1]))
    return all(p is None or q is None
               or math.dist(p, q) <= TRAVEL_BASE_M + TRAVEL_SPEED_M_S * dt for p, q, dt in pairs)


def name_windows(frames: list, windows: list, lab: dict, digit: dict, embs: dict, ks: dict,
                 bumpers: Optional[dict], fps: float, red: list, blue: list, rank: int) -> tuple:
    """Write names into ``lab`` (window_labels.assemble_labels' format) for
    frames that have no entry. ``digit``: window id -> (team, p); ``embs``:
    window id -> (n, d) unit vectors, one per picture; ``ks``: window id ->
    the pictures' sample numbers (1-based, as Window.samples); ``bumpers``:
    (window id, k) -> (colour, reader probs) of the bumper nearest the robot,
    absent when none was found. None: no bumper detector ran, looks only.
    Returns (stats, records); a record per compared window says what was
    decided and why."""
    from web.field.window_labels import _slot_xy, slot_alliance
    rosters = {"red": [str(t) for t in red], "blue": [str(t) for t in blue]}
    sec = [f["frame_num"] / float(fps) for f in frames]
    times = {w.wid: (sec[w.idx[0]], sec[w.idx[-1]]) for w in windows}
    named = {wid: t for wid, (t, _p) in digit.items()}

    def span(w, i, j):
        return sec[i], sec[j], _slot_xy(frames, i, w.slot), _slot_xy(frames, j, w.slot)

    spans = {w.wid: span(w, w.idx[0], w.idx[-1]) for w in windows if w.wid in named}
    held: dict = {}                                  # (frame, team) -> slots
    for (i, slot), e in lab.items():
        if e:
            held.setdefault((i, e[0]), set()).add(slot)
    st = {"looks_named": 0, "looks_frames": 0, "looks_split": 0, "looks_self_right": 0,
          "looks_self_n": 0, "looks_off": None}
    records, wanted = [], []
    for w in windows:
        a = slot_alliance(w.slot)
        teams, emb = rosters.get(a) or [], embs.get(w.wid)
        if emb is None or not len(emb) or len(teams) < 2:
            continue
        truth = named.get(w.wid)
        if truth is not None and truth not in teams:     # slot on the wrong alliance
            continue
        if truth is None and all((i, w.slot) in lab for i in w.idx):
            continue
        photos = photo_sets(teams, {k: t for k, t in named.items() if k != w.wid}, embs, times,
                            times[w.wid] if truth is not None else None)
        if photos is None:
            continue
        looks = looks_scores(emb, photos, teams)
        rec = {"wid": w.wid, "slot": w.slot, "truth": truth, "team": None, "why": "unclear",
               "scores": {t: round(float(s), 4) for t, s in zip(teams, looks.mean(axis=0))}}
        records.append(rec)
        if truth is not None:                            # looks alone: its number is known
            m = np.sort(looks.mean(axis=0))
            if m[-1] >= MIN_LOOKS and m[-1] - m[-2] >= SELF_MIN_MARGIN:
                rec["team"] = teams[int(looks.mean(axis=0).argmax())]
                st["looks_self_n"] += 1
                st["looks_self_right"] += rec["team"] == truth
            continue
        pictures = []
        for j, k in enumerate(ks[w.wid]):
            colour, probs = (a, None) if bumpers is None else bumpers.get((w.wid, k), (None, None))
            if colour in ("red", "blue") and colour != a:
                pictures.append("other")
            elif colour is None or looks[j].max() < MIN_LOOKS:
                pictures.append(None)
            else:
                pictures.append(judge(looks[j], probs, teams))
        rec["pictures"] = [list(x) if isinstance(x, tuple) else x for x in pictures]
        got = one_robot(pictures)
        if got is None:
            continue
        team, p, k0, k1 = got
        lo = w.idx[0] if k0 is None else w.samples[ks[w.wid][k0] - 1]
        hi = w.idx[-1] if k1 is None else w.samples[ks[w.wid][k1] - 1]
        here = [i for i in w.idx if lo <= i <= hi]
        todo = [i for i in here if (i, w.slot) not in lab]
        rec.update(team=team, p=round(p, 4), why=None)
        if not todo:
            rec["why"] = "already named"
        elif not reachable(span(w, here[0], here[-1]), [spans[k] for k, t in named.items()
                                                        if t == team]):
            rec["why"] = "too far"
        elif any(held.get((i, team), set()) - {w.slot} for i in here):
            rec["why"] = "team is on another slot"
        else:
            wanted.append((w, here, todo, team, p, k0 is not None, rec))
    n, right = st["looks_self_n"], st["looks_self_right"]
    if n < SELF_MIN_N or right < SELF_MIN_RIGHT * n:
        st["looks_off"] = f"self-test {right}/{n}"
        for *_x, rec in wanted:
            rec["why"] = "self-test"
        return st, records
    wanted.sort(key=lambda x: (-x[4], x[0].wid))     # the surer window wins a tie for a team
    for w, here, todo, team, p, split, rec in wanted:
        if any(held.get((i, team), set()) - {w.slot} for i in here):
            rec["why"] = "team is on another slot"
            continue
        for i in todo:
            lab[(i, w.slot)] = (team, rank, float(p), len(w.idx))
            held.setdefault((i, team), set()).add(w.slot)
        st["looks_named"] += 1
        st["looks_split"] += split
        st["looks_frames"] += len(todo)
    return st, records
