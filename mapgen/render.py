"""Drawing helpers and the layers of the world map."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation

from .biomes import BIOMES, ID, MAIN, NAMES
from .climate import wind_wobble
from .noise import fbm, hash3
from .terrain import plate_layout
from .textures import paint
from .util import blur, distance, grid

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
        # five points per segment, displaced by noise that depends only on their
        # position, so that consecutive segments stay connected
        t = np.linspace(0, 1, 5, dtype=np.float32)
        x = s[:, :1] + (s[:, 2:3] - s[:, :1]) * t
        y = s[:, 1:2] + (s[:, 3:4] - s[:, 1:2]) * t
        cell = float(np.median(np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]))) + 0.2
        wx = fbm(x, y, world_w, cell * 2.2, 61, 3, 0.05) - 0.5
        wy = fbm(x, y, world_w, cell * 2.2, 62, 3, 0.05) - 0.5
        xs = (x + wx * cell * 1.3 + shift) * scale - x0
        ys = (y + wy * cell * 1.3) * scale - y0
        width = np.clip(np.sqrt(s[:, 4] / major) * (0.6 + 0.3 * min(scale, 12)),
                        1, 1 + scale)
        for i in range(len(s)):
            draw.line(list(zip(xs[i].tolist(), ys[i].tolist())), fill=color,
                      width=int(round(width[i])), joint="curve")


SS = 3  # icons are drawn three times larger, then shrunk (antialiasing)
OUTLINE = (52, 40, 34, 255)


def _mountain(d, name, x, y, s, r):
    low = name in ("alpine", "rocky_desert")
    s *= (0.65 if low else 0.8) + 0.5 * r
    base = y + s * 0.55
    d.ellipse([x - s * 0.8, base - s * 0.2, x + s * 1.35, base + s * 0.22],
              fill=(20, 15, 10, 60))  # cast shadow
    lean = (r - 0.5) * s * 0.5
    r2, r3, r4 = (r * 7.31) % 1, (r * 13.7) % 1, (r * 29.3) % 1  # extra variety
    peaks = [(x + lean, y - s * (0.7 + 0.55 * r2), s * (0.85 + 0.4 * r3))]
    if not low:  # a smaller shoulder on one side
        side = -1 if r < 0.5 else 1
        peaks.append((x + side * s * (0.6 + 0.3 * r4), y - s * (0.05 + 0.4 * r3),
                      s * (0.5 + 0.3 * r2)))
    light = (190, 160, 122) if name == "rocky_desert" else (178, 164, 146)
    for px, py, half in peaks:
        left, right, top = (px - half, base), (px + half, base), (px, py)
        ridge = [(px - half * 0.08, py + (base - py) * 0.33),
                 (px + half * 0.16, py + (base - py) * 0.62), (px + half * 0.05, base)]
        # broken slopes: a notch and a secondary summit instead of a plain triangle
        tall = base - py
        west = [(px - half * 0.62, py + tall * (0.5 + 0.2 * r4)),
                (px - half * 0.36, py + tall * (0.24 + 0.2 * r3)),
                (px - half * 0.18, py + tall * (0.27 + 0.16 * r2))]
        east = [(px + half * (0.22 + 0.16 * r2), py + tall * 0.3),
                (px + half * 0.4, py + tall * (0.27 + 0.18 * r4)),
                (px + half * 0.68, py + tall * (0.62 + 0.14 * r3))]
        d.polygon([left, *west, top, *ridge],
                  fill=light + (255,))
        d.polygon([top, *east, right, *ridge[::-1]],
                  fill=(100, 86, 78, 255))
        if name == "snow" or (name == "mountain" and py < y - s * 0.5 and r > 0.45):
            f = lambda end, t: (top[0] + (end[0] - top[0]) * t, top[1] + (end[1] - top[1]) * t)
            a, b = f(left, 0.4), f(right, 0.4)
            drop = (base - py) * 0.1
            d.polygon([top, a, (px - half * 0.14, a[1] - drop), (px, a[1] + drop),
                       (px + half * 0.06, a[1] - drop * 0.3)], fill=(252, 253, 255, 255))
            d.polygon([top, (px + half * 0.06, a[1] - drop * 0.3),
                       (px + half * 0.2, b[1] + drop), b], fill=(196, 208, 226, 255))
        d.line([left, *west, top, *east, right],
               fill=OUTLINE, width=max(int(s * 0.08), 1), joint="curve")


def _conifer(d, x, y, k, color):
    d.line([x, y + k, x, y + k * 1.6], fill=(74, 52, 36, 255), width=max(int(k * 0.35), 1))
    for i, (top, half) in enumerate(((-1.7, 0.6), (-1.0, 0.8), (-0.3, 1.0))):
        apex, base = y + k * top, y + k * (top + 1.3)
        d.polygon([(x, apex), (x - k * half, base), (x, base)],
                  fill=tuple(c + 22 for c in color) + (255,))
        d.polygon([(x, apex), (x + k * half, base), (x, base)], fill=color + (255,))


def _broadleaf(d, x, y, k, color):
    d.line([x, y, x, y + k * 1.5], fill=(84, 60, 40, 255), width=max(int(k * 0.35), 1))
    for dx, dy, q in ((-0.55, 0.15, 0.7), (0.55, 0.15, 0.7), (0, -0.4, 0.85)):
        cx, cy, q = x + dx * k, y + dy * k, q * k
        d.ellipse([cx - q, cy - q, cx + q, cy + q], fill=color + (255,))
    d.ellipse([x - k * 0.6, y - k, x, y - k * 0.4],
              fill=tuple(c + 34 for c in color) + (255,))


def _palm(d, x, y, k):
    top = (x + k * 0.3, y - k)
    d.line([(x, y + k * 1.2), top], fill=(122, 88, 52, 255), width=max(int(k * 0.3), 1))
    for dx, dy in ((-1.3, 0.2), (-1.0, -0.6), (0.1, -1.0), (1.1, -0.5), (1.3, 0.35)):
        mid = (top[0] + dx * k * 0.6, top[1] + dy * k * 0.6 - k * 0.3)
        d.line([top, mid, (top[0] + dx * k, top[1] + dy * k)], fill=(48, 112, 48, 255),
               width=max(int(k * 0.3), 1), joint="curve")


def draw_icon(d, name, x, y, s, r):
    """One map symbol on an RGBA canvas; r in [0, 1) varies its shape."""
    k = max(s * (0.3 + 0.16 * r), 2 * SS)
    shade = int(r * 20)
    if name in ("mountain", "snow", "alpine", "rocky_desert"):
        _mountain(d, name, x, y, s, r)
        return
    if name == "dunes":
        w = max(int(s * 0.09), 1)
        for dx, dy, q in ((0, 0, s * 0.8), (s * 0.6, s * 0.35, s * 0.55)):
            d.arc([x + dx - q, y + dy - q * 0.35, x + dx + q, y + dy + q * 0.9],
                  200, 340, fill=(150, 112, 62, 220), width=w)
        return
    if name == "marsh":
        for dx in (-0.6, -0.2, 0.2, 0.6):
            d.line([(x + dx * s * 0.6, y + s * 0.2),
                    (x + dx * s * 0.9, y - s * (0.45 - abs(dx) * 0.3))],
                   fill=(46, 78, 52, 255), width=max(int(s * 0.08), 1))
        d.line([x - s * 0.7, y + s * 0.28, x + s * 0.7, y + s * 0.28],
               fill=(70, 122, 150, 220), width=max(int(s * 0.1), 1))
        return
    d.ellipse([x - k * 0.6, y + k * 1.1, x + k * 1.4, y + k * 1.7], fill=(20, 15, 10, 55))
    if name == "taiga":
        _conifer(d, x, y, k, (34 + shade, 74 + shade, 58 + shade // 2))
    elif name == "oasis":
        _palm(d, x, y, k * 1.15)
    elif name == "jungle":
        _broadleaf(d, x, y, k * 1.05, (18 + shade, 86 + shade, 42))
    else:
        _broadleaf(d, x, y, k, (48 + shade, 100 + shade, 44 + shade // 2))


ICON_CHANCE = {"mountain": 0.6, "snow": 0.6, "alpine": 0.25, "rocky_desert": 0.04,
               "forest": 0.45, "dense_forest": 0.8, "jungle": 0.65, "oasis": 0.6,
               "taiga": 0.5, "light_forest": 0.2, "dunes": 0.18, "marsh": 0.3}


def draw_icons(biomes, elev, water, s, x0=0, y0=0, seed=0, trees=True):
    """Transparent layer of symbols on a global grid. Mountains snap to the
    highest point of their cell, so they line up along the crests."""
    h, w = biomes.shape
    found = []
    mountain_ids = [ID["mountain"], ID["snow"]]
    for peaks, step in ((True, max(int(s * 1.9), 6)), (False, max(int(s), 5))):
        if not peaks and not trees:
            continue
        gx, gy = np.meshgrid(np.arange(x0 // step, (x0 + w) // step + 1),
                             np.arange(y0 // step, (y0 + h) // step + 1))
        z = np.zeros_like(gx)
        rolls = [hash3(gx, gy, z + k, seed + 11 + int(peaks)) for k in range(4)]
        for j in range(gx.shape[0]):
            for i in range(gx.shape[1]):
                jx, jy, chance, shape = (float(r[j, i]) for r in rolls)
                left, top = int(gx[j, i]) * step - x0, int(gy[j, i]) * step - y0
                if peaks:
                    u, v = max(left, 0), max(top, 0)
                    block = elev[v:max(top + step, 0), u:max(left + step, 0)]
                    if not block.size:
                        continue
                    by, bx = np.unravel_index(np.argmax(block), block.shape)
                    x, y = u + int(bx), v + int(by)
                else:
                    x, y = left + int(jx * step), top + int(jy * step)
                if 0 <= x < w and 0 <= y < h and not water[y, x]:
                    name = NAMES[biomes[y, x]]
                    is_peak = biomes[y, x] in mountain_ids
                    if is_peak == peaks and chance < (0.85 if peaks else
                                                      ICON_CHANCE.get(name, 0)):
                        found.append((y, x, name, shape))
    layer = Image.new("RGBA", (w * SS, h * SS))
    d = ImageDraw.Draw(layer)
    for y, x, name, shape in sorted(found):  # north first
        draw_icon(d, name, x * SS, y * SS, s * SS, shape)
    return layer.resize((w, h), Image.LANCZOS)


def paint_land(textures, biomes, land, x, y, sigma, detail_weight=1.0):
    """Blend the biome base colors smoothly, then add each texture's grain."""
    means = textures.reshape(len(textures), -1, 3).mean(axis=1).astype(np.float32)
    base = means[biomes]
    weight = np.maximum(blur(land, sigma), 1e-6)
    soft = np.stack([blur(base[..., c] * land, sigma) for c in range(3)], -1)
    soft /= weight[..., None]
    rgb = paint(textures, biomes, x, y)
    return np.where(land[..., None], soft + (rgb - base) * detail_weight, rgb)


def sea_tint(depth):
    """Brightness of the water: light near the coast, dark in the open ocean."""
    return np.interp(depth, [0, 2, 6, 14, 35, 90],
                     [1.42, 1.28, 1.12, 1.0, 0.9, 0.74]).astype(np.float32)[..., None]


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


def render_plates(land, cfg, path):
    """Plates, their motion (arrows) and boundary types."""
    h, w = land.shape
    a, _, closing, gap, vel = plate_layout(w, h, cfg)
    hues = np.random.default_rng(1).integers(90, 215, (len(vel), 3))
    rgb = hues[a].astype(np.float32)
    rgb[land] *= 0.7
    edge = gap < 0.004 * w
    rgb[edge & (closing > 0.25)] = (205, 45, 35)    # colliding
    rgb[edge & (closing < -0.25)] = (35, 80, 205)   # separating
    rgb[edge & (np.abs(closing) <= 0.25)] = (60, 60, 60)
    rgb[land & binary_dilation(~land)] = (15, 15, 15)
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    size = w * 0.02
    for i, (vx, vy) in enumerate(vel):
        ys, xs = np.nonzero(a == i)
        if not len(xs):
            continue
        angle = xs / w * 2 * np.pi  # circular mean: plates may cross the seam
        cx = (np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()) % (2 * np.pi)) * w / (2 * np.pi)
        cy = ys.mean()
        ex, ey = cx + vx * size, cy + vy * size
        d.line([cx, cy, ex, ey], fill=(0, 0, 0), width=max(w // 500, 2))
        heading = np.arctan2(vy, vx)
        head = [(ex + np.cos(heading + t) * size * 0.3, ey + np.sin(heading + t) * size * 0.3)
                for t in (2.6, -2.6)]
        d.polygon([(ex, ey), *head], fill=(0, 0, 0))
        d.text((cx - 3, cy + 4), str(i + 1), fill=(0, 0, 0))
    d.rectangle([8, h - 62, 190, h - 8], fill=(245, 238, 220))
    for row, (color, text) in enumerate((((205, 45, 35), "Colliding (mountains)"),
                                         ((35, 80, 205), "Separating (rifts)"),
                                         ((60, 60, 60), "Sliding"))):
        y = h - 56 + row * 16
        d.rectangle([14, y, 26, y + 10], fill=color)
        d.text((32, y), text, fill=(20, 20, 20))
    img.save(path)


def render_winds(land, cfg, path, month):
    """Prevailing surface winds as short streamlines. month = 'july' or 'january'."""
    h, w = land.shape
    sign = 1 if month == "july" else -1
    lat = 90 - (np.arange(h) + 0.5) / h * 180
    belts = lat[:, None] - sign * cfg["season_shift"] + wind_wobble(w, h, cfg["seed"])
    a = np.abs(belts)
    # trades blow west and towards the equator, westerlies east and poleward
    east = np.where((a >= 30) & (a < 60), 1.0, -1.0)
    north = np.where((a >= 30) & (a < 60), np.sign(belts), -np.sign(belts)) * 0.45
    u, v = blur(east, w * 0.012), blur(-north, w * 0.012)  # v points down the image
    rgb = np.where(land[..., None], (172, 166, 140), (62, 96, 132)).astype(np.float32)
    rgb[land & binary_dilation(~land)] = (50, 45, 40)
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    step = max(w // 28, 8)
    for y0 in range(step // 2, h, step):
        for x0 in range(step // 2, w, step):
            x, y, points = float(x0), float(y0), []
            for _ in range(10):
                points.append((x, y))
                ix, iy = int(x) % w, int(np.clip(y, 0, h - 1))
                x += u[iy, ix] * step * 0.085
                y += v[iy, ix] * step * 0.085
            band = a[min(y0, h - 1), x0]
            color = (255, 214, 120) if band < 30 else (190, 235, 255) if band >= 60 else (255, 255, 255)
            d.line(points, fill=color, width=max(w // 800, 1), joint="curve")
            heading = np.arctan2(points[-1][1] - points[-3][1], points[-1][0] - points[-3][0])
            tip, size = points[-1], step * 0.22
            d.polygon([tip] + [(tip[0] + np.cos(heading + t) * size, tip[1] + np.sin(heading + t) * size)
                               for t in (2.6, -2.6)], fill=color)
    d.rectangle([8, h - 62, 240, h - 8], fill=(20, 25, 35))
    d.text((16, h - 56), f"Winds in {month.capitalize()}", fill=(255, 255, 255))
    d.text((16, h - 40), "Yellow: trade winds  White: westerlies", fill=(220, 220, 220))
    d.text((16, h - 26), "Blue: polar winds", fill=(220, 220, 220))
    img.save(path)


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
    render_plates(land, cfg, out / "plates.png")
    for month in ("july", "january"):
        render_winds(land, cfg, out / f"winds_{month}.png", month)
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

    # combined: warped biome lookup for irregular borders, then soft blending
    x, y = grid(w, h)
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    seed, amp = cfg["seed"], w * 0.012
    dx = (fbm(x, y, w, w * 0.016, seed + 20) - 0.5) * amp
    dy = (fbm(x, y, w, w * 0.016, seed + 30) - 0.5) * amp
    jx = np.rint(x + dx).astype(np.int32) % w
    jy = np.clip(np.rint(y + dy), 0, h - 1).astype(np.int32)
    warped = biomes[jy, jx]
    warped = np.where((warped <= ID["lake"]) == ~land, warped, biomes)
    warped[warped == ID["shallows"]] = ID["ocean"]
    rgb = paint_land(textures, warped, land & ~lakes, ix, iy, w / 640)
    depth = distance(~land) + (fbm(x, y, w, w * 0.03, seed + 31) - 0.5) * 8
    open_sea = ~land & (warped != ID["ice"])
    rgb = np.where(open_sea[..., None], rgb * sea_tint(depth), rgb)
    rgb = np.where(land[..., None], rgb * shade, rgb)
    rgb[coast] = COAST
    img = to_image(rgb)
    draw_rivers(ImageDraw.Draw(img), segs, major, 1.0, w)
    if cfg["icons"]:
        layer = draw_icons(biomes, elev, lakes | ~land, max(w / 200, 4), seed=seed)
        img = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    decorate(img, cfg).save(out / "combined.png")
