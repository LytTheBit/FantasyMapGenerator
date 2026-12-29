"""Generate fantasy maps from a mask: black = land, white = sea.

Usage:  python generate_map.py [config.json]
The map is treated as an equirectangular planisphere (north pole at the top,
south pole at the bottom, east and west edges connected). Ideal ratio is 2:1.
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import (binary_dilation, distance_transform_edt,
                           gaussian_filter, map_coordinates)

BIOMES = ["ocean", "shallows", "ice", "tundra", "taiga", "steppe",
          "grassland", "forest", "desert", "savanna", "jungle",
          "mountain", "snow"]
ID = {name: i for i, name in enumerate(BIOMES)}


# ---------------------------------------------------------------- utilities
def load_mask(path, size):
    img = Image.open(path).convert("RGBA")
    background = Image.new("RGBA", img.size, "white")  # transparent = sea
    img = Image.alpha_composite(background, img).convert("L")
    return np.array(img.resize(size, Image.LANCZOS)) < 128


def noise(h, w, rng, scale, octaves=6):
    """Fractal noise in [0, 1], sampled on a cylinder: no east-west seam."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = x / w * 2 * np.pi
    radius = w / (2 * np.pi)
    points = (np.cos(angle) * radius, np.sin(angle) * radius, y)
    total = np.zeros((h, w), np.float32)
    amplitude, weight = 1.0, 0.0
    for o in range(octaves):
        freq = 2 ** o / (scale * w)
        lattice = rng.random((32, 32, 32)).astype(np.float32)
        coords = [p * freq + rng.random() * 32 for p in points]
        total += amplitude * map_coordinates(lattice, coords, order=1, mode="grid-wrap")
        weight += amplitude
        amplitude *= 0.55
    total /= weight
    lo, hi = np.percentile(total, (1, 99))
    return np.clip((total - lo) / (hi - lo), 0, 1)


def distance(mask):
    """Distance to the nearest False pixel, wrapping east-west."""
    w = mask.shape[1]
    tiled = np.concatenate([mask] * 3, axis=1)
    if tiled.all():
        return np.full(mask.shape, float(w), np.float32)
    return distance_transform_edt(tiled)[:, w:2 * w].astype(np.float32)


def blur(a, sigma):
    return gaussian_filter(a, sigma, mode=("nearest", "wrap"))


# ---------------------------------------------------------------- data layers
def compute_elevation(land, cfg, rng):
    """0 = sea level, 1 = highest peaks."""
    h, w = land.shape
    inland = np.clip(distance(land) / (0.06 * w), 0, 1)
    hills = noise(h, w, rng, 0.08)
    ridges = (1 - np.abs(2 * noise(h, w, rng, 0.11) - 1)) ** 4
    regions = np.clip((noise(h, w, rng, 0.25, 3) - 0.5) * 3, 0, 1)

    elev = 0.04 + 0.22 * inland + cfg["terrain_roughness"] * 0.6 * hills * np.sqrt(inland)
    elev += cfg["random_mountains"] * ridges * regions * np.sqrt(inland)

    if cfg.get("mountain_mask"):
        drawn = load_mask(cfg["mountain_mask"], (w, h))
        chain = blur(drawn.astype(np.float32), 0.008 * w)
        chain /= max(chain.max(), 1e-6)
        elev += chain * (0.45 + 0.4 * noise(h, w, rng, 0.03))

    return np.where(land, np.clip(elev, 0.01, 1), 0).astype(np.float32)


def compute_temperature(elev, lat, cfg, rng):
    """Mean annual temperature in Celsius."""
    h, w = elev.shape
    c = np.cos(np.radians(lat)) ** 1.3
    t = cfg["pole_temp"] + (cfg["equator_temp"] - cfg["pole_temp"]) * c
    t = np.repeat(t[:, None], w, axis=1)
    t += (noise(h, w, rng, 0.15, 4) - 0.5) * 8
    t -= cfg["lapse_rate"] * np.clip(elev - 0.2, 0, None)
    return t.astype(np.float32)


def compute_moisture(land, elev, lat, cfg, rng):
    """0..1 index: latitude wind bands plus rain shadow."""
    h, w = land.shape
    step = 1 / (w * cfg["moisture_reach"])
    # trade winds (<30) and polar winds (>60) blow west, the others blow east
    eastward = (np.abs(lat) >= 30) & (np.abs(lat) < 60)
    rows = np.arange(h)
    air = np.full(h, 0.7, np.float32)
    prev_elev = elev[:, 0].copy()
    rain = np.zeros((h, w), np.float32)

    for i in range(2 * w):  # two laps: the first one warms up the system
        col = np.where(eastward, i % w, (w - 1 - i) % w)
        on_land = land[rows, col]
        height = elev[rows, col]
        climb = np.clip(height - prev_elev, 0, None)
        lost = air * np.clip(step * 0.7 + climb * 2.5, 0, 1)
        air = np.where(on_land, air - lost, air + (1 - air) * min(step * 6, 1))
        if i >= w:
            rain[rows, col] = np.where(on_land, air, 1)
        prev_elev = height

    rain = blur(rain, (0.015 * w, 0.006 * w))
    bands = np.interp(np.abs(lat), [0, 12, 27, 45, 65, 90],
                      [1.35, 1.0, 0.45, 1.05, 0.85, 0.4])[:, None]
    near_sea = np.exp(-distance(land) / (0.04 * w))
    moisture = (0.75 * rain + 0.25 * near_sea) * bands * cfg["rainfall"]
    moisture += (noise(h, w, rng, 0.07) - 0.5) * 0.3
    return np.clip(moisture, 0, 1).astype(np.float32)


def compute_biomes(land, elev, temp, moist):
    b = np.full(land.shape, ID["ocean"], np.uint8)
    b[~land & (distance(~land) < 0.008 * land.shape[1])] = ID["shallows"]

    cold = temp < 5
    mild = (temp >= 5) & (temp < 20)
    hot = temp >= 20
    rules = [
        ("tundra", cold & ((temp < -1) | (moist < 0.3))),
        ("taiga", cold & (temp >= -1) & (moist >= 0.3)),
        ("steppe", mild & (moist < 0.28)),
        ("grassland", mild & (moist >= 0.28) & (moist < 0.5)),
        ("forest", mild & (moist >= 0.5)),
        ("desert", hot & (moist < 0.28)),
        ("savanna", hot & (moist >= 0.28) & (moist < 0.6)),
        ("jungle", hot & (moist >= 0.6)),
    ]
    for name, mask in rules:
        b[land & mask] = ID[name]
    b[land & (elev > 0.5)] = ID["mountain"]
    b[land & (elev > 0.5) & (temp < -3)] = ID["snow"]
    b[land & (temp < -10)] = ID["ice"]
    b[~land & (temp < -16)] = ID["ice"]  # pack ice
    return b


def compute_rivers(land, elev, moist, cfg, rng):
    """Priority flood from the sea: each cell drains into the one that found it."""
    h, w = land.shape
    n = h * w
    heights = (elev + noise(h, w, rng, 0.012, 3) * 0.08).ravel().tolist()
    sea = ~land.ravel()
    visited = bytearray(sea.astype(np.uint8).tobytes())
    downstream = [-1] * n

    shores = (~land) & binary_dilation(land)
    queue = [(0.0, int(i)) for i in np.flatnonzero(shores.ravel())]
    heapq.heapify(queue)
    order = []
    while queue:
        level, i = heapq.heappop(queue)
        order.append(i)
        y, x = divmod(i, w)
        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                       (0, 1), (1, -1), (1, 0), (1, 1)):
            ny = y + dy
            if 0 <= ny < h:
                j = ny * w + (x + dx) % w
                if not visited[j]:
                    visited[j] = 1
                    downstream[j] = i
                    heapq.heappush(queue, (max(heights[j], level), j))

    flow = (moist.ravel() ** 2 + 0.02).tolist()
    for i in reversed(order):
        if downstream[i] >= 0:
            flow[downstream[i]] += flow[i]
    flow = np.array(flow, np.float32).reshape(h, w)
    return np.where(land, flow / (cfg["river_threshold"] * n), 0)


# ---------------------------------------------------------------- rendering
def hillshade(elev, strength=14.0):
    """Light coming from the north-west."""
    dy, dx = np.gradient(blur(elev, 0.8))
    k = strength * elev.shape[1] / 1600
    return np.clip(1 + (dx + dy) * k, 0.65, 1.3)[..., None]


def color_ramp(values, stops, colors):
    colors = np.array(colors, np.float32)
    channels = [np.interp(values, stops, colors[:, c]) for c in range(3)]
    return np.stack(channels, axis=-1)


def draw_rivers(rgb, rivers, color):
    rgb[rivers >= 1] = color
    rgb[binary_dilation(rivers >= 6)] = color  # thicker main rivers


def draw_coasts(rgb, land, color):
    rgb[land & binary_dilation(~land)] = color


def color_biomes(biomes, cfg):
    """Soft transitions between biomes (the coastline stays sharp)."""
    palette = np.array([cfg["colors"][n] for n in BIOMES], np.float32)
    rgb = palette[biomes]
    land = biomes > ID["shallows"]
    weight = blur(land.astype(np.float32), 2)
    soft = np.stack([blur(rgb[..., c] * land, 2) for c in range(3)], axis=-1)
    soft /= np.maximum(weight, 1e-6)[..., None]
    return np.where(land[..., None], soft, rgb)


def apply_textures(rgb, biomes, cfg):
    """If textures/<biome>.png exists, tile it over that biome."""
    h, w = biomes.shape
    for i, name in enumerate(BIOMES):
        file = Path(cfg["texture_dir"]) / f"{name}.png"
        if not file.exists():
            continue
        tex = np.array(Image.open(file).convert("RGB"), np.float32)
        reps = (h // tex.shape[0] + 1, w // tex.shape[1] + 1, 1)
        tiled = np.tile(tex, reps)[:h, :w]
        rgb[biomes == i] = tiled[biomes == i]


def draw_icons(img, biomes, rivers, rng):
    """Stylised mountains and trees, drawn from north to south."""
    d = ImageDraw.Draw(img)
    h, w = biomes.shape
    s = max(w // 220, 4)
    step = max(s, 5)
    for y in range(step, h - step, step):
        for x in range(step, w - step, step):
            px = x + int(rng.integers(-step // 3, step // 3 + 1))
            py = y + int(rng.integers(-step // 3, step // 3 + 1))
            name = BIOMES[biomes[py, px]]
            if rivers[py, px] >= 1:
                continue
            if name in ("mountain", "snow") and rng.random() < 0.55:
                peak = (px, py - s)
                left, right = (px - s, py + s // 2), (px + s, py + s // 2)
                d.polygon([left, peak, (px, py + s // 2)], fill=(172, 156, 136))
                d.polygon([(px, py + s // 2), peak, right], fill=(96, 82, 72))
                if name == "snow":
                    d.polygon([(px - s // 2, py - s // 3), peak,
                               (px + s // 2, py - s // 3)], fill=(250, 250, 250))
                d.line([left, peak, right], fill=(55, 45, 38))
            elif name in ("forest", "taiga", "jungle") and rng.random() < 0.6:
                r = max(s // 3, 2)
                color = {"forest": (48, 92, 45), "taiga": (42, 72, 58),
                         "jungle": (20, 72, 40)}[name]
                if name == "taiga":
                    d.polygon([(px - r, py + r), (px, py - r - 1),
                               (px + r, py + r)], fill=color)
                else:
                    d.ellipse([px - r, py - r, px + r, py + r], fill=color)


def save(rgb, path):
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


# ---------------------------------------------------------------- main
def main():
    cfg_file = Path(sys.argv[1] if len(sys.argv) > 1 else "config.json").resolve()
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    # paths in the config are relative to the config's folder
    for key in ("land_mask", "mountain_mask", "output_dir", "texture_dir"):
        if cfg.get(key):
            cfg[key] = str(cfg_file.parent / cfg[key])

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    orig_w, orig_h = Image.open(cfg["land_mask"]).size
    w = cfg["width"]
    h = round(w * orig_h / orig_w)
    land = load_mask(cfg["land_mask"], (w, h))
    lat = 90 - (np.arange(h) + 0.5) / h * 180
    colors = cfg["colors"]

    print("Elevation...")
    elev = compute_elevation(land, cfg, rng)
    print("Climate...")
    temp = compute_temperature(elev, lat, cfg, rng)
    moist = compute_moisture(land, elev, lat, cfg, rng)
    biomes = compute_biomes(land, elev, temp, moist)
    print("Rivers...")
    rivers = compute_rivers(land, elev, moist, cfg, rng)

    print("Rendering...")
    shade = hillshade(elev)

    save(elev * 255, out / "elevation.png")

    rgb = color_ramp(temp, [-30, -10, 0, 10, 20, 30],
                     [(60, 30, 120), (50, 90, 190), (130, 200, 220),
                      (170, 210, 110), (245, 180, 60), (190, 40, 35)])
    draw_coasts(rgb, land, (20, 20, 20))
    save(rgb, out / "temperature.png")

    rgb = color_ramp(moist, [0, 0.3, 0.6, 1],
                     [(215, 180, 120), (210, 220, 140),
                      (80, 170, 150), (30, 70, 150)])
    rgb[~land] = (200, 210, 220)
    draw_coasts(rgb, land, (20, 20, 20))
    save(rgb, out / "moisture.png")

    palette = np.array([colors[n] for n in BIOMES], np.float32)
    save(palette[biomes], out / "biomes.png")

    # physical geography
    rgb = color_ramp(elev, [0.01, 0.2, 0.4, 0.6, 0.8, 1],
                     [(120, 165, 100), (175, 195, 120), (215, 195, 135),
                      (165, 125, 90), (130, 105, 95), (250, 250, 250)]) * shade
    rgb[~land] = colors["ocean"]
    draw_rivers(rgb, rivers, colors["river"])
    draw_coasts(rgb, land, colors["coast"])
    save(rgb, out / "geography.png")

    # combined map
    rgb = color_biomes(biomes, cfg)
    apply_textures(rgb, biomes, cfg)
    rgb = rgb + ((noise(h, w, rng, 0.006, 3) - 0.5) * 22)[..., None]  # grain
    rgb = np.where(land[..., None], rgb * shade, rgb)
    draw_rivers(rgb, np.where(biomes == ID["ice"], 0, rivers), colors["river"])
    draw_coasts(rgb, land, colors["coast"])
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))
    if cfg["icons"]:
        draw_icons(img, biomes, rivers, rng)
    img.save(out / "combined.png")

    print(f"Done: {out}")


if __name__ == "__main__":
    main()
