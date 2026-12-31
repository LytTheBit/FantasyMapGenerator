"""Two-season climate: shifting wind bands, rain shadow and ocean currents."""
import numpy as np

from .noise import fbm
from .util import blur, distance, grid


def current_anomaly(land, lat):
    """Cold or warm water along coasts, depending on latitude and coast side."""
    w = land.shape[1]
    soft = blur(land, 0.02 * w)
    side = np.gradient(soft, axis=1) * w * 0.05
    west = np.clip(side, 0, 1)    # land lies to the east: western coast
    east = np.clip(-side, 0, 1)
    a = np.abs(lat)[:, None]

    def band(lo, hi):
        return np.clip(1 - np.abs(a - (lo + hi) / 2) / ((hi - lo) / 2), 0, 1)

    return -7 * west * band(8, 42) + 8 * west * band(42, 75) + 4 * east * band(10, 45)


def advect(land, elev, lat, cfg):
    """Humid air carried by the prevailing winds for a given latitude layout."""
    h, w = land.shape
    step = 1 / (w * cfg["moisture_reach"])
    lat = np.broadcast_to(lat[:, None] if lat.ndim == 1 else lat, (h, w))
    eastward = (np.abs(lat) >= 30) & (np.abs(lat) < 60)
    rows = np.arange(h)
    air = np.full(h, 0.7, np.float32)
    prev = elev[:, 0].copy()
    rain = np.zeros((h, w), np.float32)
    for i in range(2 * w):  # two laps: the first one warms up the system
        col = np.where(eastward[rows, i % w], i % w, (w - 1 - i) % w)
        on_land = land[rows, col]
        height = elev[rows, col]
        climb = np.clip(height - prev, 0, None)
        lost = air * np.clip(step * 0.7 + climb * 4, 0, 1)
        air = np.where(on_land, air - lost, air + (1 - air) * min(step * 6, 1))
        if i >= w:
            rain[rows, col] = np.where(on_land, air, 1)
        prev = height
    return blur(rain, (0.015 * w, 0.006 * w))


def wind_wobble(w, h, seed):
    """Degrees of latitude by which the wind belts meander."""
    x, y = grid(w, h)
    return (fbm(x, y, w, w * 0.22, seed + 14, 3) - 0.5) * 22


def climate(land, elev, cfg):
    """Return dict with annual, July and January temperature and moisture."""
    h, w = land.shape
    x, y = grid(w, h)
    seed = cfg["seed"]
    lat = (90 - (np.arange(h) + 0.5) / h * 180).astype(np.float32)
    inland = np.clip(distance(land) / (0.1 * w), 0, 1)
    near_sea = np.exp(-distance(land) / (0.04 * w))

    base = cfg["pole_temp"] + (cfg["equator_temp"] - cfg["pole_temp"]) \
        * np.cos(np.radians(lat)) ** 1.3
    temp = base[:, None] + (fbm(x, y, w, w * 0.15, seed + 5, 4) - 0.5) * 8
    temp += current_anomaly(land, lat) * cfg["ocean_currents"] * (1 - inland)
    temp -= cfg["lapse_rate"] * np.clip(elev - 0.2, 0, None)
    swing = (2 + 16 * np.abs(lat)[:, None] / 90) * (0.4 + 0.6 * inland)
    swing = swing * np.sin(np.radians(lat))[:, None] * 1.3

    speckle = (fbm(x, y, w, w * 0.06, seed + 6) - 0.5) * 0.25
    speckle += (fbm(x, y, w, w * 0.16, seed + 13, 4) - 0.5) * 0.3
    wobble = wind_wobble(w, h, seed)
    moist = {}
    for name, sign in (("july", 1), ("january", -1)):
        shifted = lat[:, None] - sign * cfg["season_shift"] + wobble
        rain = advect(land, elev, shifted, cfg)
        band = np.interp(np.abs(shifted), [0, 12, 27, 45, 65, 90],
                         [1.4, 1.05, 0.4, 1.05, 0.85, 0.4])
        # monsoon: tropical coasts of the summer hemisphere get extra rain
        summer = (np.clip(sign * lat / 10, 0, 1)
                  * np.clip(1 - np.abs(np.abs(lat) - 18) / 18, 0, 1))[:, None]
        m = (0.75 * rain + 0.25 * near_sea) * band * cfg["rainfall"]
        m += 0.35 * summer * near_sea + speckle
        moist[name] = np.clip(m, 0, 1).astype(np.float32)

    annual = (moist["july"] + moist["january"]) / 2
    south = lat[:, None] < 0
    return {
        "temp": temp.astype(np.float32),
        "temp_july": (temp + swing).astype(np.float32),
        "temp_january": (temp - swing).astype(np.float32),
        "moist": annual,
        "moist_july": moist["july"],
        "moist_january": moist["january"],
        "summer_dry": np.where(south, moist["january"], moist["july"]),
        "winter_wet": np.where(south, moist["july"], moist["january"]),
    }
