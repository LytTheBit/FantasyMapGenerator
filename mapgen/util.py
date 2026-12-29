"""Array helpers. All of them treat the map as wrapping east-west."""
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter


def load_mask(path, size):
    img = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")  # transparent = sea
    img = Image.alpha_composite(white, img).convert("L")
    return np.array(img.resize(size, Image.LANCZOS)) < 128


def grid(w, h):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return x, y


def distance(mask):
    """Distance from each True pixel to the nearest False one."""
    w = mask.shape[1]
    tiled = np.concatenate([mask] * 3, axis=1)
    if tiled.all():
        return np.full(mask.shape, float(w), np.float32)
    return distance_transform_edt(tiled)[:, w:2 * w].astype(np.float32)


def blur(a, sigma):
    return gaussian_filter(a.astype(np.float32), sigma, mode=("nearest", "wrap"))


def extend_over_sea(values, land):
    """Copy the nearest land value onto sea pixels (safe coastal sampling)."""
    if not land.any():
        return values
    w = land.shape[1]
    tiled_land = np.concatenate([land] * 3, axis=1)
    iy, ix = distance_transform_edt(~tiled_land, return_distances=False,
                                    return_indices=True)
    return np.concatenate([values] * 3, axis=1)[iy, ix][:, w:2 * w]


def sample(a, x, y):
    """Bilinear sampling of a base array at fractional coordinates."""
    h, w = a.shape
    y = np.clip(y - 0.5, 0, h - 1.001)
    x = x - 0.5
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    tx, ty = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x0 %= w
    x1 = (x0 + 1) % w
    y1 = np.minimum(y0 + 1, h - 1)
    top = a[y0, x0] * (1 - tx) + a[y0, x1] * tx
    bottom = a[y1, x0] * (1 - tx) + a[y1, x1] * tx
    return top * (1 - ty) + bottom * ty
