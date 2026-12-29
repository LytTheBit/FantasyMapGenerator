"""Second pass: zoomable tiles that add detail on top of the world map."""
import json
import math
import multiprocessing as mp
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, maximum_filter

from .biomes import ID, classify, refine
from .hydrology import accumulate, flood, segments
from .noise import fbm
from .render import COAST, draw_icons, draw_rivers, hillshade, to_image
from .textures import load_textures, paint
from .util import blur, extend_over_sea, sample

TILE = 512
MARGIN = 32


class Detail:
    """Evaluates the refined world at any coordinate (in base-map pixels)."""

    def __init__(self, world, cfg):
        self.cfg = cfg
        land, lakes = world["land"], world["lakes"]
        self.h, self.w = land.shape
        self.land = blur(land, 0.9)
        # how far the warped coast can reach: used to skip open-sea tiles safely
        reach = int(2 * (10 * cfg["coast_roughness"] + 2)) + 1
        self.reach = maximum_filter(self.land, reach, mode=("nearest", "wrap"))
        self.lakes = blur(lakes, 0.8)
        self.fields = {k: extend_over_sea(world[k], land).astype(np.float32)
                       for k in ("elev", "temp", "moist", "summer_dry", "winter_wet")}

    def shape(self, x, y, px):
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


def render_tile(job):
    detail, textures, segs, major, scale, left, top, path = job
    cfg, size = detail.cfg, TILE + 2 * MARGIN
    x0, y0 = left - MARGIN, top - MARGIN
    iy, ix = np.mgrid[y0:y0 + size, x0:x0 + size].astype(np.int32)
    x, y = (ix + 0.5).astype(np.float32) / scale, (iy + 0.5).astype(np.float32) / scale
    px = 1 / scale

    # fast path for open sea
    probe = sample(detail.reach, x[::16, ::16], y[::16, ::16])
    lat = 90 - y / detail.h * 180
    if probe.max() < 0.01 and np.abs(lat).max() < 55:
        rgb = paint(textures, np.full(x.shape, ID["ocean"]), ix, iy)
        to_image(rgb[MARGIN:-MARGIN, MARGIN:-MARGIN]).save(path, quality=88)
        return

    land, lake, elev, coast = detail.shape(x, y, px)
    c = detail.climate(x, y, px)
    biomes = classify(land, elev, c["temp"], c["moist"], c["summer_dry"],
                      c["winter_wet"])

    rivers = Image.new("L", (size, size))
    draw_rivers(ImageDraw.Draw(rivers), segs, major, scale, detail.w, x0, y0,
                color=255)
    water = np.array(rivers) > 0
    near = binary_dilation(water | lake, iterations=6) & land
    dy, dx = np.gradient(elev)
    slope = np.hypot(dx, dy) * scale / 10
    patch = fbm(x, y, detail.w, 4, cfg["seed"] + 50, 4, 2 * px)
    biomes = refine(biomes, elev, c["moist"], slope, patch, near)
    shallow = ~land & (coast > 0.03) & (biomes != ID["ice"])
    biomes[shallow] = ID["shallows"]
    biomes[lake & (biomes != ID["ice"])] = ID["lake"]

    rgb = paint(textures, biomes, ix, iy)
    rgb = np.where(land[..., None] & ~lake[..., None],
                   rgb * hillshade(elev, 4.2 * scale), rgb)
    rgb[land & binary_dilation(~land)] = COAST
    img = to_image(rgb)
    draw_rivers(ImageDraw.Draw(img), segs, major, scale, detail.w, x0, y0)
    if cfg["icons"]:
        draw_icons(img, biomes, water | lake | ~land, max(scale * 0.9, 7),
                   x0, y0, cfg["seed"])
    img.crop((MARGIN, MARGIN, MARGIN + TILE, MARGIN + TILE)).save(path, quality=88)


_SHARED = {}


def _init(detail, textures, segs, major, scale):
    _SHARED["data"] = (detail, textures, segs, major, scale)


def _job(args):
    render_tile(_SHARED["data"] + args)


def build_pyramid(folder, max_zoom, cols, rows):
    """Lower zoom levels by halving 2x2 blocks of tiles."""
    for z in range(max_zoom - 1, -1, -1):
        prev_cols, prev_rows = cols, rows
        cols, rows = math.ceil(cols / 2), math.ceil(rows / 2)
        for tx in range(cols):
            (folder / str(z) / str(tx)).mkdir(parents=True, exist_ok=True)
            for ty in range(rows):
                canvas = Image.new("RGB", (TILE * 2, TILE * 2), (20, 20, 30))
                for i in range(2):
                    for j in range(2):
                        cx, cy = tx * 2 + i, ty * 2 + j
                        if cx < prev_cols and cy < prev_rows:
                            src = folder / str(z + 1) / str(cx) / f"{cy}.jpg"
                            canvas.paste(Image.open(src), (i * TILE, j * TILE))
                canvas.resize((TILE, TILE), Image.LANCZOS).save(
                    folder / str(z) / str(tx) / f"{ty}.jpg", quality=88)


VIEWER = """<!doctype html>
<html><head><meta charset="utf-8"><title>Fantasy map</title>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/leaflet.min.js"></script>
<style>html,body,#map{height:100%;margin:0;background:#141420}</style></head>
<body><div id="map"></div><script>
const info = __INFO__;
const map = L.map("map", {crs: L.CRS.Simple, minZoom: 0, maxZoom: info.maxZoom + 2});
const bounds = L.latLngBounds(map.unproject([0, info.height], info.maxZoom),
                              map.unproject([info.width, 0], info.maxZoom));
L.tileLayer("tiles/{z}/{x}/{y}.jpg", {tileSize: info.tile, noWrap: true,
  maxNativeZoom: info.maxZoom, maxZoom: info.maxZoom + 2, bounds: bounds}).addTo(map);
map.fitBounds(bounds);
</script></body></html>
"""


def generate_detail(world, cfg, region=None, scale=None, workers=None, log=print):
    """region = (lon_min, lat_min, lon_max, lat_max), or None for the planet."""
    scale = scale or cfg["detail_scale"]
    detail = Detail(world, cfg)
    segs = river_network(world, detail, cfg, log)
    W, H = int(detail.w * scale), int(detail.h * scale)
    if region:
        lon0, lat0, lon1, lat1 = region
        left, right = int((lon0 + 180) / 360 * W), int((lon1 + 180) / 360 * W)
        top, bottom = int((90 - lat1) / 180 * H), int((90 - lat0) / 180 * H)
        name = f"region_{lon0:g}_{lat0:g}_{lon1:g}_{lat1:g}_x{scale:g}"
    else:
        left, top, right, bottom, name = 0, 0, W, H, f"world_x{scale:g}"
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError("Empty region: use LON_MIN LAT_MIN LON_MAX LAT_MAX")
    cols, rows = math.ceil(width / TILE), math.ceil(height / TILE)
    max_zoom = max(0, math.ceil(math.log2(max(width, height) / TILE)))

    folder = Path(cfg["output_dir"]) / "detail" / name
    shutil.rmtree(folder, ignore_errors=True)
    tiles = folder / "tiles"
    jobs = []
    for tx in range(cols):
        (tiles / str(max_zoom) / str(tx)).mkdir(parents=True, exist_ok=True)
        jobs += [(left + tx * TILE, top + ty * TILE,
                  str(tiles / str(max_zoom) / str(tx) / f"{ty}.jpg"))
                 for ty in range(rows)]
    log(f"Rendering {len(jobs)} tiles ({width}x{height} px)...")
    init = (detail, load_textures(cfg["texture_dir"]), segs, world["major_flow"], scale)
    with mp.get_context("spawn").Pool(workers, _init, init) as pool:
        for done, _ in enumerate(pool.imap_unordered(_job, jobs), 1):
            if done % max(len(jobs) // 10, 1) == 0:
                log(f"  {done}/{len(jobs)}")
    build_pyramid(tiles, max_zoom, cols, rows)
    info = dict(width=width, height=height, maxZoom=max_zoom, tile=TILE)
    (folder / "viewer.html").write_text(
        VIEWER.replace("__INFO__", json.dumps(info)), encoding="utf-8")
    log(f"Open {folder / 'viewer.html'}")
    return folder
