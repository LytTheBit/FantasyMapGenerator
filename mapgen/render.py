"""Drawing helpers and the layers of the world map."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from .biomes import BIOMES, ID, MAIN, NAMES
from .noise import fbm, hash3
from .textures import paint
from .util import blur, grid, sample

RIVER = (66, 120, 168)
COAST = (60, 55, 45)


def hillshade(elev, strength):
    dy, dx = np.gradient(elev)
    return np.clip(1 + (dx + dy) * strength, 0.62, 1.32)[..., None]


def ramp(values, stops, colors):
    colors = np.array(colors, np.float32)
    return np.stack([np.interp(values, stops, colors[:, c]) for c in range(3)],
                    axis=-1)


def to_image(rgb):
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def draw_rivers(draw, segs, major, scale, world_w, x0=0, y0=0, size=None, color=RIVER):
    """Draw meandering segments. scale = output pixels per base pixel."""
    if not len(segs):
        return
    W, H = size or draw.im.size
    for shift in (-world_w, 0, world_w):
        ax = (segs[:, 0] + shift) * scale - x0
        bx = (segs[:, 2] + shift) * scale - x0
        ay, by = segs[:, 1] * scale - y0, segs[:, 3] * scale - y0
        pad = 4 * scale
        seen = ((np.maximum(ax, bx) > -pad) & (np.minimum(ax, bx) < W + pad)
                & (np.maximum(ay, by) > -pad) & (np.minimum(ay, by) < H + pad))
        s = segs[seen]
        if not len(s):
            continue
        bend = hash3((s[:, 0] * 97).astype(np.int32), (s[:, 1] * 97).astype(np.int32),
                     np.zeros(len(s), np.int32), 5) - 0.5
        ax, ay, bx, by = ax[seen], ay[seen], bx[seen], by[seen]
        mx = (ax + bx) / 2 - (by - ay) * bend * 0.7
        my = (ay + by) / 2 + (bx - ax) * bend * 0.7
        width = np.clip(np.sqrt(s[:, 4] / major) * (0.6 + 0.3 * scale), 1, 1 + scale)
        for i in range(len(s)):
            draw.line([(ax[i], ay[i]), (mx[i], my[i]), (bx[i], by[i])],
                      fill=color, width=int(round(width[i])))


def draw_icon(d, name, x, y, s, r):
    """One mountain or tree; r in [0, 1) varies its shape."""
    if name in ("mountain", "snow", "alpine", "rocky_desert"):
        if name in ("alpine", "rocky_desert"):
            s *= 0.6
        s *= 0.7 + 0.6 * r
        lean = (r - 0.5) * s * 0.7
        peak = (x + lean, y - s)
        left, mid, right = (x - s, y + s / 2), (x, y + s / 2), (x + s, y + s / 2)
        d.polygon([left, peak, mid], fill=(174, 158, 138))
        d.polygon([mid, peak, right], fill=(96, 82, 72))
        if name == "snow" or (name == "mountain" and s > 7 and r > 0.6):
            cap = [(px + (peak[0] - px) * 0.62, py + (peak[1] - py) * 0.62)
                   for px, py in (left, right)]
            d.polygon([cap[0], peak, cap[1]], fill=(250, 250, 250))
        d.line([left, peak, right], fill=(55, 45, 38))
    elif name in ("forest", "dense_forest", "jungle", "oasis", "taiga",
                  "light_forest"):
        k = max(s * (0.28 + 0.2 * r), 2)
        shade = int(r * 22)
        color = (30 + shade, 70 + shade, 38 + shade // 2)
        if name == "taiga":
            d.polygon([(x - k, y + k), (x, y - k * 1.4), (x + k, y + k)], fill=color)
        else:
            d.line([x, y, x, y + k * 1.4], fill=(70, 50, 35))
            d.ellipse([x - k, y - k, x + k, y + k], fill=color)


ICON_CHANCE = {"mountain": 0.6, "snow": 0.6, "alpine": 0.25, "rocky_desert": 0.04,
               "forest": 0.45, "dense_forest": 0.85, "jungle": 0.7, "oasis": 0.7,
               "taiga": 0.55, "light_forest": 0.2}


def draw_icons(img, biomes, water, s, x0=0, y0=0, seed=0):
    """Icons on a global jittered grid, so neighbouring tiles agree."""
    d = ImageDraw.Draw(img)
    h, w = biomes.shape
    step = max(int(s), 5)
    gy = np.arange(y0 // step, (y0 + h) // step + 1)
    gx = np.arange(x0 // step, (x0 + w) // step + 1)
    gx, gy = np.meshgrid(gx, gy)
    z = np.zeros_like(gx)
    rolls = [hash3(gx, gy, z + k, seed + 11) for k in range(4)]
    for j in range(gx.shape[0]):
        for i in range(gx.shape[1]):
            jx, jy, chance, shape = (float(r[j, i]) for r in rolls)
            x = int((gx[j, i] + jx) * step) - x0
            y = int((gy[j, i] + jy) * step) - y0
            if 0 <= x < w and 0 <= y < h and not water[y, x]:
                name = NAMES[biomes[y, x]]
                if chance < ICON_CHANCE.get(name, 0):
                    draw_icon(d, name, x, y, s, shape)


def decorate(img, cfg):
    """Graticule every 30 degrees and biome legend."""
    img = img.convert("RGBA")
    over = Image.new("RGBA", img.size)
    d = ImageDraw.Draw(over)
    w, h = img.size
    k = max(w / 1600, 0.4)
    if cfg["grid"]:
        for lon in range(-150, 180, 30):
            x = (lon + 180) / 360 * w
            d.line([x, 0, x, h], fill=(30, 30, 30, 60))
            d.text((x + 3, 4), f"{abs(lon)}{'E' if lon > 0 else 'W' if lon < 0 else ''}",
                   fill=(20, 20, 20, 220))
        for lat in range(-60, 90, 30):
            y = (90 - lat) / 180 * h
            d.line([0, y, w, y], fill=(30, 30, 30, 90 if lat == 0 else 60))
            d.text((4, y - 12), f"{abs(lat)}{'N' if lat > 0 else 'S' if lat < 0 else ''}",
                   fill=(20, 20, 20, 220))
    if cfg["legend"]:
        names = [n for n in MAIN if n not in ("ocean", "shallows")]
        row = int(16 * k) + 2
        top = h - row * len(names) - 16
        d.rectangle([8, top, 8 + int(150 * k), h - 8], fill=(245, 238, 220, 225),
                    outline=(60, 50, 40, 255))
        for i, n in enumerate(names):
            y = top + 4 + i * row
            d.rectangle([14, y, 14 + row - 4, y + row - 4], fill=BIOMES[n][0] + (255,),
                        outline=(40, 40, 40, 255))
            d.text((18 + row, y), n.capitalize(), fill=(30, 25, 20, 255))
    return Image.alpha_composite(img, over).convert("RGB")


def render_world(world, cfg, textures, out):
    """Save every layer of the world map into `out`."""
    land, elev, lakes = world["land"], world["elev"], world["lakes"]
    h, w = land.shape
    segs, major = world["rivers"], world["major_flow"]
    coast = land & binary_dilation(~land)

    def finish(rgb, name, rivers=False):
        rgb[coast] = COAST
        img = to_image(rgb)
        if rivers:
            draw_rivers(ImageDraw.Draw(img), segs, major, 1.0, w)
        img.save(out / f"{name}.png")

    to_image(elev * 255).save(out / "elevation.png")
    stops = [-30, -10, 0, 10, 20, 30]
    colors = [(60, 30, 120), (50, 90, 190), (130, 200, 220), (170, 210, 110),
              (245, 180, 60), (190, 40, 35)]
    for suffix in ("", "_july", "_january"):
        finish(ramp(world["temp" + suffix], stops, colors), "temperature" + suffix)
        rgb = ramp(world["moist" + suffix], [0, 0.3, 0.6, 1],
                   [(215, 180, 120), (210, 220, 140), (80, 170, 150), (30, 70, 150)])
        rgb[~land] = (200, 210, 220)
        finish(rgb, "moisture" + suffix)

    palette = np.array([BIOMES[n][0] for n in NAMES], np.float32)
    biomes = world["biomes"]
    finish(palette[biomes], "biomes")

    shade = hillshade(elev, 14 * w / 1600)
    rgb = ramp(elev, [0.01, 0.2, 0.4, 0.6, 0.8, 1],
               [(120, 165, 100), (175, 195, 120), (215, 195, 135),
                (165, 125, 90), (130, 105, 95), (250, 250, 250)]) * shade
    rgb[~land] = BIOMES["ocean"][0]
    rgb[lakes] = BIOMES["lake"][0]
    finish(rgb, "geography", rivers=True)

    # combined: two warped lookups give irregular, soft biome borders
    x, y = grid(w, h)
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    seed, amp = cfg["seed"], w * 0.012
    rgb = np.zeros((h, w, 3), np.float32)
    for k, wl in ((0, 0.02), (1, 0.008)):
        dx = (fbm(x, y, w, w * wl, seed + 20 + k) - 0.5) * amp
        dy = (fbm(x, y, w, w * wl, seed + 30 + k) - 0.5) * amp
        jx = np.rint(x + dx).astype(np.int32) % w
        jy = np.clip(np.rint(y + dy), 0, h - 1).astype(np.int32)
        warped = biomes[jy, jx]
        sea_warped = warped <= ID["lake"]
        warped = np.where((sea_warped == ~land) | (warped == ID["ice"]), warped, biomes)
        rgb += 0.5 * paint(textures, warped, ix, iy)
    rgb = np.where(land[..., None], rgb * shade, rgb)
    rgb[coast] = COAST
    img = to_image(rgb)
    draw_rivers(ImageDraw.Draw(img), segs, major, 1.0, w)
    if cfg["icons"]:
        water = lakes | ~land
        draw_icons(img, biomes, water, max(w / 220, 4), seed=seed)
    decorate(img, cfg).save(out / "combined.png")
