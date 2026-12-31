"""First pass: the whole planet at base resolution."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from . import cache, paint
from .biomes import ID, classify
from .climate import climate
from .config import output_folder
from .hydrology import accumulate, find_lakes, flood, segments
from .noise import fbm
from .render import render_world
from .terrain import elevation
from .textures import load_textures
from .util import blur, distance, grid, load_mask


def build_world(cfg, width=None, log=print, folder=None):
    """Return the world, reusing folder/cache/world.npz when still valid."""
    if folder is None:
        return compute_world(cfg, width, log)
    key = cache.key(cfg, width or cfg["width"])
    path = Path(folder) / "cache" / "world.npz"
    world = cache.load(path, key)
    if world is None:
        world = compute_world(cfg, width, log)
        cache.save(path, key, world)
    else:
        log("World loaded from cache")
    world["key"] = key
    return world


def compute_world(cfg, width=None, log=print):
    orig_w, orig_h = Image.open(cfg["land_mask"]).size
    w = width or cfg["width"]
    h = round(w * orig_h / orig_w)
    land = load_mask(cfg["land_mask"], (w, h))
    x, y = grid(w, h)

    log("Tectonics and elevation...")
    painted = paint.load(cfg, (w, h))
    if "river" in painted:
        painted["river"] = paint.meander(painted["river"], cfg["seed"])
    nothing = np.zeros_like(land)
    painted_lakes = painted.get("lake", nothing) & land
    elev = elevation(land, cfg, log)
    if "mountain" in painted:
        elev = paint.raise_mountains(elev, painted["mountain"], land, cfg["seed"])
    log("Seasonal climate...")
    data = climate(land, elev, cfg)
    if painted:
        paint.apply_climate(data, painted, land)
        radius = cfg.get("climate_lock_radius_km", 0)
        if radius:  # keep the unpainted climate far from the edits
            plain = dict(cfg, paint_mask=None)
            before = climate(land, elevation(land, plain), plain)
            anything = np.logical_or.reduce(list(painted.values()))
            km_per_px = cfg.get("planet_circumference_km", 40075) / w
            near = np.clip(2 - distance(~anything) * km_per_px / radius, 0, 1)
            for name in data:
                data[name] = (before[name] + (data[name] - before[name]) * near).astype(np.float32)

    log("Erosion, rivers and lakes...")
    rough = fbm(x, y, w, w * 0.012, cfg["seed"] + 9, 3) * 0.05
    rain = data["moist"] ** 2 + 0.02
    major = cfg["river_threshold"] * w * h
    if "river" in painted:
        elev = paint.carve_rivers(elev, painted["river"], land, painted_lakes, log)
        rough = np.where(binary_dilation(painted["river"], iterations=2), 0, rough)
        rain = rain + np.where(painted["river"] & land, major / 25, 0)
    order, down, _ = flood(elev + rough, land)
    flow = accumulate(order, down, rain)
    valleys = np.clip(np.log1p(flow / major * 4) / 4, 0, 1)
    elev = np.where(land, np.clip(elev - 0.09 * cfg["erosion"] * valleys, 0.01, 1), 0)
    elev = elev.astype(np.float32)
    order, down, level = flood(elev + rough, land)
    flow = accumulate(order, down, rain)
    lakes = find_lakes(level, elev + rough, land, cfg["lake_depth"])

    if "river" in painted:
        flow = np.where(painted["river"] & land, np.maximum(flow, major), flow)
    lakes = lakes | painted_lakes
    ice_edge = (fbm(x, y, w, w * 0.02, cfg["seed"] + 10) - 0.5) * 7
    biomes = classify(land, elev, data["temp"] + ice_edge, data["moist"],
                      data["summer_dry"], data["winter_wet"])
    biomes[~land & binary_dilation(land, iterations=max(w // 130, 1))
           & (biomes != ID["ice"])] = ID["shallows"]
    biomes[lakes & (biomes != ID["ice"])] = ID["lake"]

    segs = segments(flow, down, land & ~lakes, major, 1.0, cfg["seed"])
    data.update(land=land, elev=elev, lakes=lakes, biomes=biomes,
                rivers=segs, major_flow=major)
    return data


def changes_map(before, after, path):
    """The new map in grey, with what the painting changed highlighted."""
    changed = ((before["biomes"] != after["biomes"])
               | (np.abs(before["elev"] - after["elev"]) > 0.05))
    grey = np.where(after["land"], 90 + after["elev"] * 150, 45)
    rgb = np.repeat(grey[..., None], 3, -1)
    rgb[changed] = rgb[changed] * 0.3 + np.array((230, 40, 160)) * 0.7
    Image.fromarray(rgb.astype(np.uint8)).save(path)
    return changed.mean()


def generate_world(cfg, width=None, out=None, log=print, use_cache=True):
    out = Path(out or output_folder(cfg))
    world = build_world(cfg, width, log, out if use_cache else None)
    out.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in cfg.items() if k != "seed_in_name"}
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log("Rendering layers...")
    render_world(world, cfg, load_textures(cfg["texture_dir"]), out)
    if cfg.get("paint_mask"):
        log("Comparing with the unpainted world...")
        plain = build_world(dict(cfg, paint_mask=None), width, lambda _: None)
        share = changes_map(plain, world, out / "changes.png")
        log(f"Changed area: {share:.1%} (see changes.png)")
    log(f"World map saved in {out}")
    return world
