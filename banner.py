"""Draws banner.gif: a drone light show spelling my GitHub name over a lake at dusk.

Usage: python3 banner.py   (needs numpy, Pillow and ffmpeg)
"""
import os, subprocess, tempfile
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from PIL import Image

NAME = "zaidzaihan"
W, H, FPS, SECS = 960, 320, 20, 10
WATER = 236                       # y of the shoreline
HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(7)

def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * x * (x * (6 * x - 15) + 10)

def arc(cx, cy, rx, ry, a0, a1):
    t = np.radians(np.linspace(a0, a1, 120))
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1).tolist()

# letters as single strokes: x to the right, y up from the baseline is negative
ARCH = [(0, -50)] + arc(30, -52, 30, 34, 180, 360) + [(60, 0)]
LETTERS = {
    "z": (58, [[(0, -86), (57, -86), (0, 0), (58, 0)]]),
    "a": (54, [arc(27, -58, 27, 28, 212, 360) + [(54, 0)], arc(27, -25, 27, 25, 0, 360)]),
    "i": (0, [[(0, -86), (0, 0)], [(0, -112)]]),
    "d": (60, [[(60, -124), (60, 0)], arc(30, -43, 30, 43, 0, 360)]),
    "h": (60, [[(0, -124), (0, 0)], ARCH]),
    "n": (60, [[(0, -86), (0, 0)], ARCH]),
}

def name_points(spacing=5.6, gap=36, baseline=174):
    """Evenly spaced lights along every stroke of the name."""
    x = (W - sum(LETTERS[c][0] for c in NAME) - gap * (len(NAME) - 1)) / 2
    keep = []
    for c in NAME:
        width, strokes = LETTERS[c]
        for st in strokes:
            p = np.array(st, float)
            at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
            for v in np.linspace(0, at[-1], max(1, round(at[-1] / spacing)) + (len(st) > 1)):
                q = np.array([x + np.interp(v, at, p[:, 0]), baseline + np.interp(v, at, p[:, 1])])
                if all(np.hypot(*(q - k)) > spacing * .62 for k in keep[-120:]):
                    keep.append(q)
        x += width + gap
    return np.array(keep)

def background():
    stops = [(0, (9, 12, 32)), (.42, (30, 30, 72)), (.72, (92, 58, 104)), (.92, (196, 104, 104)), (1, (240, 156, 112))]
    y = np.linspace(0, 1, WATER)
    sky = np.stack([np.interp(y, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], 1)
    img = np.zeros((H, W, 3)); img[:WATER] = sky[:, None]
    x = np.arange(W)
    for base, amp, col, ph in ((24, 9, (74, 48, 88), 0), (12, 7, (34, 27, 56), 2.1)):
        top = WATER - base - amp * (np.sin(x / 83 + ph) + .6 * np.sin(x / 37 + 2 * ph) + .25 * np.sin(x / 13))
        img[(np.arange(H)[:, None] >= top) & (np.arange(H)[:, None] < WATER)] = col
    depth = np.linspace(0, 1, H - WATER)[:, None, None]
    src = np.clip(WATER - 1 - (np.arange(H - WATER) * 2.2).astype(int), 0, WATER - 1)
    img[WATER:] = img[src] * (.62 - .3 * depth) + np.array([6, 8, 22])
    return img

def splat(buf, x, y, col, size):
    r = 7; ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            d2 = (ix + dx - x) ** 2 + (iy + dy - y) ** 2
            v = np.exp(-d2 / (2 * size ** 2)) + .11 * np.exp(-d2 / 14)
            px, py = ix + dx, iy + dy
            ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (v > .004)
            np.add.at(buf, (py[ok], px[ok]), (v[:, None] * col)[ok])

def run(f):
    job(f)

def main():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t); goal = name_points(); n = len(goal); print("drones", n)
        home = np.stack([rng.uniform(10, W - 10, n), rng.uniform(8, 196, n)], 1)
        home = home[np.argsort(home[:, 0] + rng.normal(0, 110, n))]      # mostly fly to a nearby letter
        delay = .55 * goal[:, 0] / W + rng.uniform(0, .25, n)
        bend = rng.normal(0, 46, n); ph = rng.uniform(0, 2 * np.pi, (n, 3)); rate = rng.integers(2, 6, n)
        bg = background(); N = FPS * SECS
        ice, peach = np.array([176, 214, 255.]), np.array([255, 196, 150.])
        tint = ice + (peach - ice) * (goal[:, :1] / W)
        def draw(f):
            s = f / FPS; w = 2 * np.pi * f / N
            # name held 0-3.4 s, lights drift apart, then gather again by 10 s
            k = 1 - smooth((s - 3.4 - delay) / 1.9) + smooth((s - 7.0 - delay) / 2.1)
            drift = np.stack([9 * np.sin(w + ph[:, 0]), 5 * np.sin(w + ph[:, 1])], 1)
            pos = home + drift + (goal - home - drift) * k[:, None]
            swing = np.sin(np.pi * k) * bend; dirv = goal - home
            dirv = dirv / (np.linalg.norm(dirv, axis=1, keepdims=True) + 1e-6)
            pos += np.stack([-dirv[:, 1], dirv[:, 0]], 1) * swing[:, None]
            pos[:, 1] += k * 2.2 * np.sin(goal[:, 0] / 95 - 2 * w)
            tw = .42 + .3 * np.sin(rate * w + ph[:, 2])
            sweep = np.exp(-((goal[:, 0] - (s - .7) * 520) / 70) ** 2)   # glint across the name
            lum = tw * (1 - k) + k * (.95 + .7 * sweep)
            col = (tint * (1 - .5 * k[:, None] * sweep[:, None]) + 255 * .5 * k[:, None] * sweep[:, None]) * lum[:, None]
            lights = np.zeros((H, W, 3)); splat(lights, pos[:, 0], pos[:, 1], col, .8 + .35 * k)
            frame = bg + lights * (np.arange(H) < WATER)[:, None, None]
            rows = np.arange(H - WATER); src = (WATER - 1 - rows * 2.75).astype(int)
            ref = np.zeros((len(rows), W, 3))
            for r, sy in zip(rows, src):
                if sy < 1: continue
                line = lights[max(0, sy - 2):sy + 2].mean(0)
                ref[r] = np.roll(line, int(round((1 + r / 14) * np.sin(r / 2.3 + 3 * w))), 0)
            frame[WATER:] += ref * .5
            Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).save(tmp / f"{f:04d}.png")
        global job
        job = draw
        with get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
            pool.map(run, range(N), chunksize=4)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", tmp / "%04d.png", "-filter_complex",
                        "split[a][b];[a]palettegen=max_colors=128:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
                        HERE / "banner.gif"], check=True)

main()
