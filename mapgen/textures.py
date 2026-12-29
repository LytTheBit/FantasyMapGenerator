"""Seamless textures, generated once. Replace any PNG with your own art."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .biomes import BIOMES, NAMES
from .noise import fbm
from .util import grid

SIZE = 256


def make_texture(color, pattern, seed):
    rng = np.random.default_rng(seed)
    x, y = grid(SIZE, SIZE)
    # blend two offset noise fields so that the vertical edges also match
    t = y / SIZE
    a = fbm(x, y, SIZE, 24, seed)
    b = fbm(x, y - SIZE, SIZE, 24, seed)
    grain = a * (1 - t) + b * t - 0.5
    speck = rng.random((SIZE, SIZE)) - 0.5
    base = np.array(color, np.float32) + (grain * 26 + speck * 9)[..., None]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    dark = tuple(int(c * 0.78) for c in color)
    light = tuple(min(int(c * 1.14) + 6, 255) for c in color)
    count = {"waves": 45, "cracks": 30, "dunes": 55, "trees": 420,
             "pines": 420, "dots": 500}.get(pattern, 190)
    for px, py in rng.integers(0, SIZE, (count, 2)).tolist():
        for ox in (-SIZE, 0, SIZE):       # wrap the motif around the edges
            for oy in (-SIZE, 0, SIZE):
                u, v = px + ox, py + oy
                if not (-12 < u < SIZE + 12 and -12 < v < SIZE + 12):
                    continue
                if pattern == "waves":
                    d.arc([u, v, u + 9, v + 5], 200, 340, fill=light)
                elif pattern == "cracks":
                    d.line([u, v, u + 7, v + 3, u + 11, v - 1], fill=dark)
                elif pattern == "dunes":
                    d.arc([u, v, u + 18, v + 9], 190, 350, fill=dark)
                elif pattern == "trees":
                    d.ellipse([u, v, u + 4, v + 4], fill=dark)
                    d.point([u + 1, v + 1], fill=light)
                elif pattern == "pines":
                    d.polygon([(u, v + 5), (u + 2, v), (u + 4, v + 5)], fill=dark)
                elif pattern == "shrubs":
                    d.ellipse([u, v, u + 3, v + 2], fill=dark)
                elif pattern == "tufts":
                    d.line([u, v, u + 1, v + 3, u + 3, v], fill=dark)
                elif pattern == "rocks":
                    d.polygon([(u, v + 4), (u + 3, v), (u + 7, v + 4)], fill=light,
                              outline=dark)
                else:
                    d.point([u, v], fill=dark)
    return img


def load_textures(folder):
    """Array (n_biomes, SIZE, SIZE, 3); creates the missing PNG files."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stack = []
    for i, name in enumerate(NAMES):
        file = folder / f"{name}.png"
        if not file.exists():
            make_texture(*BIOMES[name], seed=1000 + i).save(file)
        img = Image.open(file).convert("RGB")
        if img.size != (SIZE, SIZE):
            img = img.resize((SIZE, SIZE), Image.LANCZOS)
        stack.append(np.array(img))
    return np.stack(stack)


def paint(textures, biomes, x, y):
    """Texture color of each pixel; x, y are integer output coordinates."""
    return textures[biomes, y % SIZE, x % SIZE].astype(np.float32)
