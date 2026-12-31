"""Elevation from plate tectonics."""
import numpy as np
from PIL import Image, ImageDraw

from . import paint
from .noise import fbm
from .util import blur, distance, grid, load_mask


def plate_layout(w, h, cfg, log=lambda _: None):
    """Plate of every pixel, its nearest neighbour and how they move."""
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["plates"]
    x, y = grid(w, h)
    wx = x + (fbm(x, y, w, w * 0.12, cfg["seed"] + 1) - 0.5) * w * 0.09
    wy = y + (fbm(x, y, w, w * 0.12, cfg["seed"] + 2) - 0.5) * w * 0.09
    sx, sy = rng.random(n) * w, rng.random(n) * h
    vel = rng.normal(size=(n, 2))

    best = np.full((2, h, w), np.inf, np.float32)
    owner = np.zeros((2, h, w), np.int16)
    for i in range(n):
        dx = (wx - sx[i] + w / 2) % w - w / 2
        d = np.hypot(dx, wy - sy[i]).astype(np.float32)
        first = d < best[0]
        second = ~first & (d < best[1])
        best[1] = np.where(first, best[0], np.where(second, d, best[1]))
        owner[1] = np.where(first, owner[0], np.where(second, i, owner[1]))
        best[0] = np.where(first, d, best[0])
        owner[0] = np.where(first, i, owner[0])

    a, b = owner[0], owner[1]
    nx = (sx[b] - sx[a] + w / 2) % w - w / 2
    ny = sy[b] - sy[a]
    norm = np.maximum(np.hypot(nx, ny), 1e-6)
    rel = vel[a] - vel[b]
    closing = (rel[..., 0] * nx + rel[..., 1] * ny) / norm
    gap = best[1] - best[0]
    painted = paint.load(cfg, (w, h))
    if "mountain" in painted:
        a, b, closing, gap = paint.bend_plates(painted["mountain"], a, b, closing, gap, log)
    return a, b, closing, gap, vel


def plates(w, h, cfg, log=lambda _: None):
    """Return (mountain uplift, rift) fields from moving plates."""
    _, _, closing, gap, _ = plate_layout(w, h, cfg, log)
    near = np.exp(-(gap / (0.028 * w)) ** 2)
    uplift = blur(np.clip(closing, 0, 2) / 1.6 * near, 0.003 * w)
    rift = blur(np.clip(-closing, 0, 2) / 2 * near, 0.003 * w)
    return uplift, rift


def minor_ranges(land, cfg):
    """Short, winding, lower chains (old collisions): a height field in [0, 1]."""
    h, w = land.shape
    rng = np.random.default_rng(cfg["seed"] + 100)  # leaves the plates untouched
    img = Image.new("L", (w, h))
    draw = ImageDraw.Draw(img)
    ys, xs = np.nonzero(distance(land) > 0.008 * w)
    count = int(cfg.get("minor_ranges", 40)) if len(xs) else 0
    for _ in range(count):
        i = rng.integers(len(xs))
        points = [(float(xs[i]), float(ys[i]))]
        angle = rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(5, 14))):
            angle += rng.normal(0, 0.35)
            x = points[-1][0] + np.cos(angle) * 0.008 * w
            y = points[-1][1] + np.sin(angle) * 0.008 * w
            if not (0 <= y < h and land[int(y), int(x) % w]):
                break
            points.append((float(x), float(y)))
        if len(points) < 3:
            continue
        level = int(rng.uniform(150, 255))
        for shift in (-w, 0, w):
            draw.line([(x + shift, y) for x, y in points], fill=level,
                      width=max(int(0.006 * w), 2), joint="curve")
    return np.clip(blur(np.array(img) / 255.0, 0.0022 * w) * 1.15, 0, 1)


def elevation(land, cfg, log=lambda _: None):
    """0 = sea level, 1 = highest peaks."""
    h, w = land.shape
    x, y = grid(w, h)
    seed = cfg["seed"]
    inland = np.clip(distance(land) / (0.06 * w), 0, 1)
    coast_fade = np.sqrt(inland)
    hills = fbm(x, y, w, w * 0.07, seed + 3, 6)
    ridges = (1 - np.abs(2 * fbm(x, y, w, w * 0.045, seed + 4) - 1)) ** 2
    uplift, rift = plates(w, h, cfg, log)

    elev = 0.04 + 0.18 * inland + cfg["hills"] * 0.55 * hills * coast_fade
    elev += cfg["tectonic_strength"] * uplift * (0.12 + 0.95 * ridges ** 1.6) * coast_fade
    elev -= 0.12 * rift
    crest = (1 - np.abs(2 * fbm(x, y, w, w * 0.018, seed + 12, 4) - 1)) ** 2
    elev += minor_ranges(land, cfg) * (0.16 + 0.3 * crest) * coast_fade

    if cfg.get("mountain_mask"):
        chain = blur(load_mask(cfg["mountain_mask"], (w, h)), 0.008 * w)
        chain /= max(chain.max(), 1e-6)
        elev += chain * (0.35 + 0.4 * ridges)

    return np.where(land, np.clip(elev, 0.01, 1), 0).astype(np.float32)
