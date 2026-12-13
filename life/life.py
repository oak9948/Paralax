#!/usr/bin/env python3
"""Conway's Game of Life in the terminal. No dependencies.

Usage:
    python3 life.py                 # random soup
    python3 life.py --pattern glider-gun
    python3 life.py --width 80 --height 30 --fps 15 --density 0.3
Press Ctrl+C to quit.
"""
import argparse
import random
import sys
import time

PATTERNS = {
    "glider": [".O.", "..O", "OOO"],
    "pulsar": [
        "..OOO...OOO..",
        ".............",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        "..OOO...OOO..",
        ".............",
        "..OOO...OOO..",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        ".............",
        "..OOO...OOO..",
    ],
    "glider-gun": [
        "........................O...........",
        "......................O.O...........",
        "............OO......OO............OO",
        "...........O...O....OO............OO",
        "OO........O.....O...OO..............",
        "OO........O...O.OO....O.O...........",
        "..........O.....O.......O...........",
        "...........O...O....................",
        "............OO......................",
    ],
}


def seed_random(w, h, density):
    return {(x, y) for y in range(h) for x in range(w) if random.random() < density}


def seed_pattern(name, w, h):
    rows = PATTERNS[name]
    ox = max(0, (w - len(rows[0])) // 2) if name != "glider-gun" else 1
    oy = max(0, (h - len(rows)) // 2) if name != "glider-gun" else 1
    return {(ox + x, oy + y) for y, row in enumerate(rows) for x, c in enumerate(row) if c == "O"}


def step(alive, w, h):
    counts = {}
    for x, y in alive:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    key = ((x + dx) % w, (y + dy) % h)  # wraps around the edges
                    counts[key] = counts.get(key, 0) + 1
    return {c for c, n in counts.items() if n == 3 or (n == 2 and c in alive)}


def render(alive, w, h, gen):
    lines = []
    for y in range(0, h, 2):  # two cells per character row using half blocks
        row = []
        for x in range(w):
            top, bot = (x, y) in alive, (x, y + 1) in alive
            row.append("█" if top and bot else "▀" if top else "▄" if bot else " ")
        lines.append("".join(row))
    status = f" generation {gen}   population {len(alive)}   Ctrl+C to quit "
    return "\x1b[H" + "\n".join(lines) + "\n" + status


def main():
    p = argparse.ArgumentParser(description="Conway's Game of Life")
    p.add_argument("--width", type=int, default=60)
    p.add_argument("--height", type=int, default=40)
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--density", type=float, default=0.25)
    p.add_argument("--pattern", choices=sorted(PATTERNS))
    p.add_argument("--seed", type=int, help="random seed, for repeatable soups")
    a = p.parse_args()
    if a.seed is not None:
        random.seed(a.seed)

    alive = seed_pattern(a.pattern, a.width, a.height) if a.pattern else seed_random(a.width, a.height, a.density)
    sys.stdout.write("\x1b[2J\x1b[?25l")  # clear screen, hide cursor
    gen = 0
    try:
        while True:
            sys.stdout.write(render(alive, a.width, a.height, gen))
            sys.stdout.flush()
            alive = step(alive, a.width, a.height)
            gen += 1
            time.sleep(1 / a.fps)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\n")  # show cursor again


if __name__ == "__main__":
    main()
