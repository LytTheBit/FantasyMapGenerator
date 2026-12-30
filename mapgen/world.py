"""First pass: the whole planet at base resolution."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from .biomes import ID, classify
from .climate import climate
from .config import output_folder
from .hydrology import accumulate, find_lakes, flood, segments
from .noise import fbm
from .render import render_world
from .terrain import elevation
from .textures import load_textures
from .util import distance, grid, load_mask


def build_world(cfg, width=None, log=print):
    orig_w, orig_h = Image.open(cfg["land_mask"]).size
    w = width or cfg["width"]
    h = round(w * orig_h / orig_w)
    land = load_mask(cfg["land_mask"], (w, h))
    x, y = grid(w, h)

    log("Tectonics and elevation...")
    elev = elevation(land, cfg)
    log("Seasonal climate...")
    data = climate(land, elev, cfg)

    log("Erosion, rivers and lakes...")
    rough = fbm(x, y, w, w * 0.012, cfg["seed"] + 9, 3) * 0.05
    rain = data["moist"] ** 2 + 0.02
    major = cfg["river_threshold"] * w * h
    order, down, _ = flood(elev + rough, land)
    flow = accumulate(order, down, rain)
    valleys = np.clip(np.log1p(flow / major * 4) / 4, 0, 1)
    elev = np.where(land, np.clip(elev - 0.09 * cfg["erosion"] * valleys, 0.01, 1), 0)
    elev = elev.astype(np.float32)
    order, down, level = flood(elev + rough, land)
    flow = accumulate(order, down, rain)
    lakes = find_lakes(level, elev + rough, land, cfg["lake_depth"])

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


def generate_world(cfg, width=None, out=None, log=print):
    world = build_world(cfg, width, log)
    out = Path(out or output_folder(cfg))
    out.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in cfg.items() if k != "seed_in_name"}
    (out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    log("Rendering layers...")
    render_world(world, cfg, load_textures(cfg["texture_dir"]), out)
    log(f"World map saved in {out}")
    return world
