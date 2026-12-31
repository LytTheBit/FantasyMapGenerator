"""Second pass: zoomable tiles that add detail on top of the world map."""
import json
import math
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, maximum_filter

from . import cache
from .biomes import ID, classify, refine
from .config import output_folder
from .hydrology import accumulate, flood, segments
from .noise import fbm
from .render import (COAST, draw_icons, draw_rivers, hillshade, paint_land,
                     sea_tint, to_image)
from .textures import load_textures, paint
from .util import blur, distance, extend_over_sea, sample
from .viewer import write_viewer

TILE = 512
MARGIN = 32


class Detail:
    """Evaluates the refined world at any coordinate (in base-map pixels)."""

    def __init__(self, world, cfg):
        self.cfg = cfg
        land, lakes = world["land"], world["lakes"]
        self.h, self.w = land.shape
        self.sea_temp = world["temp"].astype(np.float32)
        self.depth = distance(~land)
        self.land = blur(land, 0.9)
        # how far the warped coast can reach: used to skip open-sea tiles safely
        reach = int(2 * (10 * cfg["coast_roughness"] + 2)) + 1
        self.reach = maximum_filter(self.land, reach, mode=("nearest", "wrap"))
        self.lakes = blur(lakes, 0.8)
        self.fields = {k: extend_over_sea(world[k], land).astype(np.float32)
                       for k in ("elev", "temp", "moist", "summer_dry", "winter_wet")}

    def shape(self, x, y, px, hills=True):
        """Land, lakes and elevation. px = size of an output pixel."""
        seed, w, rough = self.cfg["seed"], self.w, self.cfg["coast_roughness"]
        n = lambda wl, s, o=6: fbm(x, y, w, wl, seed + s, o, 2 * px) - 0.5
        wx = x + (n(16, 40) * 14 + n(4, 44) * 3) * rough
        wy = y + (n(16, 41) * 14 + n(4, 45) * 3) * rough
        coast = sample(self.land, wx, wy)
        land = coast + n(3, 42) * 0.9 * rough > 0.5
        lake = land & (sample(self.lakes, wx, wy) + n(2, 43) * 0.4 > 0.5)
        base = sample(self.fields["elev"], wx, wy)
        ridges = (1 - np.abs(2 * n(9, 51))) ** 2
        relief = 0.02 + 0.45 * np.clip(base - 0.2, 0, 0.5)
        elev = base + (ridges - 0.55) * relief + n(2.5, 52, 5) * (0.015 + relief * 0.25)
        if hills:  # small local ranges, too little to show on the world map
            area = np.clip((n(30, 53, 3) + 0.5 - 0.52) * 5, 0, 1)
            # crests follow a contour line of smooth noise: long winding chains
            spine = np.clip(1 - np.abs(n(18, 54, 2) + n(3, 55, 3) * 0.12) / 0.055, 0, 1)
            crest = spine ** 0.8 * (0.65 + 0.7 * (n(2.5, 56, 4) + 0.5))
            inland = np.clip((coast - 0.75) * 4, 0, 1)
            elev = elev + 0.33 * area * crest * inland
        return land, lake, np.where(land, np.clip(elev, 0.01, 1), 0).astype(np.float32), coast

    def climate(self, x, y, px):
        seed, w = self.cfg["seed"], self.w
        n = lambda wl, s: fbm(x, y, w, wl, seed + s, 5, 2 * px) - 0.5
        wx, wy = x + n(14, 46) * 12, y + n(14, 47) * 12
        out = {k: sample(self.fields[k], wx, wy)
               for k in ("temp", "moist", "summer_dry", "winter_wet")}
        out["temp"] = out["temp"] + n(5, 48) * 3
        out["moist"] = np.clip(out["moist"] + n(4, 49) * 0.12, 0, 1)
        return out


def river_network(world, detail, cfg, log):
    """Rivers on an intermediate grid that follows the refined relief."""
    k = cfg["hydro_scale"]
    w, h = detail.w * k, detail.h * k
    log(f"Minor rivers on a {w}x{h} grid...")
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x + 0.5) / k, (y + 0.5) / k
    land, lake, elev, _ = detail.shape(x, y, 1 / k)
    # carve the main rivers so that they keep their world-map course
    guide = Image.new("L", (w, h))
    draw_rivers(ImageDraw.Draw(guide), world["rivers"], world["major_flow"],
                k, detail.w, color=255)
    elev = elev - 0.06 * blur(np.array(guide) > 0, 1.0)
    order, down, _ = flood(elev, land)
    rain = (sample(detail.fields["moist"], x, y) ** 2 + 0.02) / k ** 2
    flow = accumulate(order, down, rain)
    major = world["major_flow"]
    return segments(flow, down, land & ~lake, major * cfg["minor_river_ratio"],
                    1 / k, cfg["seed"])


def local_creeks(world, detail, cfg, box, scale, log):
    """Extra tributaries for deep zooms, computed on the region alone."""
    x0, y0, x1, y1 = box  # base-map coordinates
    k = min(scale / 4, (3_000_000 / max((x1 - x0) * (y1 - y0), 1)) ** 0.5)
    if k <= cfg["hydro_scale"] * 1.5:
        return None
    w, h = int((x1 - x0) * k), int((y1 - y0) * k)
    log(f"Local creeks on a {w}x{h} grid...")
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = x0 + (x + 0.5) / k, y0 + (y + 0.5) / k
    land, lake, elev, _ = detail.shape(x, y, 1 / k)
    drains = land.copy()
    drains[[0, -1], :] = False  # water leaves the region through its border
    drains[:, [0, -1]] = False
    order, down, _ = flood(elev, drains)
    flow = accumulate(order, down, (sample(detail.fields["moist"], x, y) ** 2 + 0.02) / k ** 2)
    big = world["major_flow"] * cfg["minor_river_ratio"]
    segs = segments(flow, down, drains & ~lake, big * 0.12, 1 / k, cfg["seed"])
    segs = segs[segs[:, 4] < big]  # larger ones already come from the world grid
    segs[:, [0, 2]] += x0
    segs[:, [1, 3]] += y0
    return segs


def render_tile(job):
    detail, textures, segs, major, scale, left, top, path = job
    cfg, size = detail.cfg, TILE + 2 * MARGIN
    x0, y0 = left - MARGIN, top - MARGIN
    iy, ix = np.mgrid[y0:y0 + size, x0:x0 + size].astype(np.int32)
    x, y = (ix + 0.5).astype(np.float32) / scale, (iy + 0.5).astype(np.float32) / scale
    px = 1 / scale
    # level of detail: far levels keep only large rivers and mountains
    smallest = 0.008 if scale >= 16 else 0.02
    segs = segs[segs[:, 4] >= major * np.clip(0.08 * (8 / scale) ** 1.7, smallest, 1.2)]

    def sea_depth():
        noise = fbm(x, y, detail.w, detail.w * 0.03, cfg["seed"] + 31, 5, 2 * px)
        return sample(detail.depth, x, y) + (noise - 0.5) * 8

    # fast path for open sea
    step = int(np.clip(8 * scale, 1, 16))
    probe = sample(detail.reach, x[::step, ::step], y[::step, ::step])
    if (probe.max() < 0.01 and
            sample(detail.sea_temp, x[::step, ::step], y[::step, ::step]).min() > -8):
        rgb = paint(textures, np.full(x.shape, ID["ocean"]), ix, iy)
        rgb = rgb * sea_tint(sea_depth())
        to_image(rgb[MARGIN:-MARGIN, MARGIN:-MARGIN]).save(path, quality=92)
        return

    land, lake, elev, coast = detail.shape(x, y, px, hills=scale >= 4)
    c = detail.climate(x, y, px)
    biomes = classify(land, elev, c["temp"], c["moist"], c["summer_dry"],
                      c["winter_wet"])
    ice_noise = fbm(x, y, detail.w, detail.w * 0.02, cfg["seed"] + 10, 7, 2 * px)
    frozen = sample(detail.sea_temp, x, y) + (ice_noise - 0.5) * 7 < -15
    biomes[~land] = np.where(frozen[~land], ID["ice"], ID["ocean"])

    rivers = Image.new("L", (size, size))
    draw_rivers(ImageDraw.Draw(rivers), segs, major, scale, detail.w, x0, y0,
                color=255)
    water = np.array(rivers) > 0
    if scale >= 4:  # sub-biomes only appear up close
        near = binary_dilation(water | lake, iterations=6) & land
        dy, dx = np.gradient(elev)
        slope = np.hypot(dx, dy) * scale / 10
        patch = fbm(x, y, detail.w, 4, cfg["seed"] + 50, 4, 2 * px)
        biomes = refine(biomes, elev, c["moist"], slope, patch, near)
    biomes[lake & (biomes != ID["ice"])] = ID["lake"]

    rgb = paint_land(textures, biomes, land & ~lake, ix, iy,
                     float(np.clip(scale * 0.6, 1, 8)),
                     float(np.clip(scale / 5, 0.25, 1)))
    open_sea = ~land & (biomes != ID["ice"])
    rgb = np.where(open_sea[..., None], rgb * sea_tint(sea_depth()), rgb)
    rgb = np.where(land[..., None] & ~lake[..., None],
                   rgb * hillshade(elev, 4.2 * scale), rgb)
    rgb[land & binary_dilation(~land)] = COAST
    img = to_image(rgb)
    draw_rivers(ImageDraw.Draw(img), segs, major, scale, detail.w, x0, y0)
    if cfg["icons"]:  # separate transparent tile, so the viewer can hide it
        icons = draw_icons(biomes, elev, water | lake | ~land,
                           float(np.clip(8 + scale * 0.35, 8, 17)), x0, y0,
                           cfg["seed"], trees=scale >= 2.5)
        icons = icons.crop((MARGIN, MARGIN, MARGIN + TILE, MARGIN + TILE))
        if icons.getbbox():
            icons.save(str(Path(path).with_suffix(".png")))
    img.crop((MARGIN, MARGIN, MARGIN + TILE, MARGIN + TILE)).save(path, quality=92)


_SHARED = {}


def _init(detail, textures, segs, major):
    _SHARED["data"] = (detail, textures, segs, major)


def _job(args):
    render_tile(_SHARED["data"] + args)


def generate_detail(world, cfg, region=None, scale=None, workers=None, log=print, use_cache=True):
    """region = (lon_min, lat_min, lon_max, lat_max), or None for the planet."""
    scale = scale or cfg["detail_scale"]
    detail = Detail(world, cfg)
    base = output_folder(cfg)
    path = base / "cache" / "rivers.npz"
    key = cache.key(cfg, world.get("key"), "rivers")
    stored = cache.load(path, key) if use_cache else None
    if stored:
        segs = stored["segs"]
        log("Minor rivers loaded from cache")
    else:
        segs = river_network(world, detail, cfg, log)
        if use_cache:
            cache.save(path, key, {"segs": segs})
    W, H = int(detail.w * scale), int(detail.h * scale)
    if region:
        lon0, lat0, lon1, lat1 = region
        left, right = int((lon0 + 180) / 360 * W), int((lon1 + 180) / 360 * W)
        top, bottom = int((90 - lat1) / 180 * H), int((90 - lat0) / 180 * H)
        name = f"region_{lon0:g}_{lat0:g}_{lon1:g}_{lat1:g}_x{scale:g}"
    else:
        left, top, right, bottom, name = 0, 0, W, H, f"world_x{scale:g}"
    if right <= left or bottom <= top:
        raise ValueError("Empty region: use LON_MIN LAT_MIN LON_MAX LAT_MAX")
    max_zoom = max(0, math.ceil(math.log2(max(right - left, bottom - top) / TILE)))
    align = 2 ** max_zoom  # every level must start on a whole pixel
    left, top = left // align * align, top // align * align
    width, height = right - left, bottom - top

    creeks = local_creeks(world, detail, cfg, (left / scale, top / scale, right / scale,
                                               bottom / scale), scale, log) if region else None
    if creeks is not None:
        segs = np.concatenate([segs, creeks])

    folder = base / "detail" / name
    shutil.rmtree(folder, ignore_errors=True)
    jobs = []
    for z in range(max_zoom + 1):
        k = 2 ** (max_zoom - z)
        for tx in range(math.ceil(width / k / TILE)):
            column = folder / "tiles" / str(z) / str(tx)
            column.mkdir(parents=True, exist_ok=True)
            jobs += [(scale / k, left // k + tx * TILE, top // k + ty * TILE,
                      str(column / f"{ty}.jpg"))
                     for ty in range(math.ceil(height / k / TILE))]
    log(f"Rendering {len(jobs)} tiles on {max_zoom + 1} zoom levels "
        f"({width}x{height} px)...")
    init = (detail, load_textures(cfg["texture_dir"]), segs, world["major_flow"])
    with mp.get_context("spawn").Pool(workers, _init, init) as pool:
        for done, _ in enumerate(pool.imap_unordered(_job, jobs), 1):
            if done % max(len(jobs) // 10, 1) == 0:
                log(f"  {done}/{len(jobs)}")
    write_viewer(folder, dict(
        name=name, width=width, height=height, maxZoom=max_zoom, tile=TILE,
        left=left, top=top, worldWidth=W, worldHeight=H, scale=scale,
        km=cfg.get("planet_circumference_km", 40075),
        seedArg=f" --seed {cfg['seed']}" if cfg.get("seed_in_name") else ""))
    log(f"Open {folder / 'viewer.html'}")
    return folder
