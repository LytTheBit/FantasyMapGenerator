"""Seeded value noise that is a pure function of world coordinates.

Because a value depends only on (x, y), separately rendered tiles match
perfectly. x wraps around the world (noise is sampled on a cylinder).
"""
import numpy as np

from . import fast


def hash3(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(374761393)
         + iy.astype(np.uint32) * np.uint32(668265263)
         + iz.astype(np.uint32) * np.uint32(2246822519)
         + np.uint32((seed * 3266489917) & 0xFFFFFFFF))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return (h ^ (h >> np.uint32(16))).astype(np.float32) * np.float32(1 / 2 ** 32)


def _value(px, py, pz, seed):
    if fast.njit:
        px, py, pz = np.broadcast_arrays(px, py, pz)
        term = (seed * 3266489917) & 0xFFFFFFFF
        return fast.value(np.ascontiguousarray(px).ravel(), np.ascontiguousarray(py).ravel(),
                          np.ascontiguousarray(pz).ravel(), term).reshape(px.shape)
    fx, fy, fz = np.floor(px), np.floor(py), np.floor(pz)
    ix, iy, iz = fx.astype(np.int32), fy.astype(np.int32), fz.astype(np.int32)
    tx, ty, tz = px - fx, py - fy, pz - fz
    tx, ty, tz = (t * t * (3 - 2 * t) for t in (tx, ty, tz))

    def plane(dz):
        a = hash3(ix, iy, iz + dz, seed)
        a += (hash3(ix + 1, iy, iz + dz, seed) - a) * tx
        b = hash3(ix, iy + 1, iz + dz, seed)
        b += (hash3(ix + 1, iy + 1, iz + dz, seed) - b) * tx
        return a + (b - a) * ty

    low = plane(0)
    return low + (plane(1) - low) * tz


def fbm(x, y, world_w, wavelength, seed, octaves=5, min_wavelength=2.0):
    """Fractal noise centred on 0.5. x, y and wavelength share the same unit."""
    angle = x * np.float32(2 * np.pi / world_w)
    radius = np.float32(world_w / (2 * np.pi))
    cx, cz = np.cos(angle) * radius, np.sin(angle) * radius
    total = np.zeros(x.shape, np.float32)
    amp, weight = 1.0, 0.0
    for o in range(octaves):
        wl = wavelength / 2 ** o
        if o and wl < min_wavelength:
            break
        total += amp * _value(cx / wl, y / wl, cz / wl, seed + o * 101)
        weight += amp
        amp *= 0.55
    return np.clip((total / weight - 0.5) * 1.9 + 0.5, 0, 1)
