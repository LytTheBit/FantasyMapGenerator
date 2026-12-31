"""Manual control: features painted on an image are imposed on the world."""
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from .noise import fbm
from .util import blur, grid

COLORS = {
    "mountain": (255, 0, 0), "river": (0, 0, 255), "lake": (0, 255, 255),
    "desert": (255, 255, 0), "forest": (0, 255, 0), "jungle": (0, 128, 0),
    "grassland": (255, 128, 0), "savanna": (128, 64, 0), "steppe": (255, 0, 255),
    "taiga": (0, 0, 128), "tundra": (128, 0, 255),
}
# temperature (C) and moisture that produce each painted biome
CLIMATE = {"desert": (26, 0.08), "forest": (12, 0.7), "jungle": (27, 0.85),
           "grassland": (12, 0.39), "savanna": (26, 0.44), "steppe": (12, 0.15),
           "taiga": (1.5, 0.55), "tundra": (-5, 0.2)}


def load(cfg, size):
    """Boolean mask per feature, or an empty dict when nothing is painted."""
    if not cfg.get("paint_mask"):
        return {}
    img = Image.open(cfg["paint_mask"]).convert("RGBA").resize(size, Image.NEAREST)
    data = np.array(img).astype(np.int32)
    out = {}
    for name, color in COLORS.items():
        mask = (np.abs(data[..., :3] - color).sum(-1) < 60) & (data[..., 3] > 128)
        if mask.any():
            out[name] = mask
    return out


def template(land, path):
    """A picture of the coastlines to paint over (grey and white are ignored)."""
    rgb = np.where(land[..., None], (190, 190, 190), (255, 255, 255))
    Image.fromarray(rgb.astype(np.uint8)).save(path)


def bend_plates(stroke, a, b, closing, gap, log):
    """Move nearby plate boundaries under painted mountains; others stay put."""
    h, w = stroke.shape
    boundary = gap < 0.004 * w
    if not boundary.any():
        return a, b, closing, gap
    away, (by, bx) = distance_transform_edt(~boundary, return_indices=True)
    pieces, count = label(stroke, structure=np.ones((3, 3)))
    active = np.zeros_like(stroke)
    for i in range(1, count + 1):
        piece = pieces == i
        if np.median(away[piece]) < 0.07 * w:
            active |= piece
            log(f"  painted range {i}: the nearby plate boundary is bent to follow it")
        else:
            log(f"  painted range {i}: far from any boundary, kept as an old range")
    if not active.any():
        return a, b, closing, gap
    y, x = np.indices(stroke.shape)
    dist, (sy, sx) = distance_transform_edt(~active, return_indices=True)
    falloff = np.exp(-(dist / (0.035 * w)) ** 2)
    dy = blur((sy - by[sy, sx]) * falloff, 0.008 * w)
    dx = blur((sx - bx[sy, sx]) * falloff, 0.008 * w)
    fy = np.clip(np.rint(y - dy), 0, h - 1).astype(int)
    fx = np.rint(x - dx).astype(int) % w
    a, b, closing, gap = a[fy, fx], b[fy, fx], closing[fy, fx], gap[fy, fx]
    closing = np.where((dist < 0.012 * w) & (gap < 0.03 * w),
                       np.maximum(closing, 1.3), closing)
    return a, b, closing, gap


def raise_mountains(elev, stroke, land, seed):
    h, w = elev.shape
    x, y = grid(w, h)
    height = np.clip(blur(stroke, 0.004 * w) * 1.8, 0, 1)
    crest = (1 - np.abs(2 * fbm(x, y, w, w * 0.015, seed + 70, 4) - 1)) ** 2
    target = 0.55 + 0.35 * crest
    return np.where(land, elev + np.clip(target - elev, 0, None) * height, 0).astype(np.float32)


def meander(mask, seed):
    """Bend a painted line a little, so that it does not look like a canal."""
    h, w = mask.shape
    x, y = grid(w, h)
    big = binary_dilation(mask, iterations=2)
    dx, dy = ((fbm(x, y, w, w * 0.018, seed + s, 4) - 0.5) * w * 0.012 for s in (71, 72))
    fx = np.rint(x + dx).astype(int) % w
    fy = np.clip(np.rint(y + dy), 0, h - 1).astype(int)
    return big[fy, fx]


def carve_rivers(elev, stroke, land, lakes, log):
    """Cut a channel that goes steadily down to the sea or to a painted lake."""
    path = binary_dilation(stroke, iterations=1) & land
    outlet = ~land | lakes
    steps = np.full(land.shape, -1, np.int32)
    front = path & binary_dilation(outlet, iterations=2)
    n = 0
    while front.any():
        steps[front] = n
        front = binary_dilation(front, structure=np.ones((3, 3))) & path & (steps < 0)
        n += 1
    lost = path & (steps < 0)
    if lost.any():
        log("  warning: a painted river does not reach the sea or a painted lake")
    centre = np.minimum(distance_transform_edt(path), 4)
    target = 0.02 + 0.0009 * steps - 0.004 * centre
    reached = steps >= 0
    if reached.any() and np.percentile((elev - target)[reached], 95) > 0.35:
        log("  warning: a painted river cuts through high ground (not very plausible)")
    out = np.where(reached, np.minimum(elev, np.maximum(target, 0.01)), elev)
    return out.astype(np.float32)


def apply_climate(data, painted, land):
    for name, (temp, moist) in CLIMATE.items():
        if name not in painted:
            continue
        soft = np.clip(blur(painted[name] & land, 1.5) * 1.6, 0, 1)
        targets = {"temp": temp, "moist": moist, "summer_dry": moist, "winter_wet": moist}
        for field, target in targets.items():
            data[field] = (data[field] * (1 - soft) + target * soft).astype(np.float32)
