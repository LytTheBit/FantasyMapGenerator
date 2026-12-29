"""Biome and sub-biome classification (pure per-pixel rules)."""
import numpy as np

# name: (color, texture pattern)
BIOMES = {
    "ocean": ((52, 92, 138), "waves"),
    "shallows": ((96, 145, 180), "waves"),
    "lake": ((88, 146, 184), "waves"),
    "ice": ((232, 239, 243), "cracks"),
    "tundra": ((160, 163, 140), "dots"),
    "taiga": ((74, 108, 86), "pines"),
    "steppe": ((180, 170, 112), "tufts"),
    "grassland": ((140, 170, 90), "tufts"),
    "forest": ((80, 132, 68), "trees"),
    "mediterranean": ((158, 160, 84), "shrubs"),
    "desert": ((222, 194, 132), "dots"),
    "savanna": ((188, 170, 88), "shrubs"),
    "jungle": ((36, 104, 58), "trees"),
    "mountain": ((134, 118, 102), "rocks"),
    "snow": ((244, 245, 248), "cracks"),
    # sub-biomes, used by the detailed generation
    "dunes": ((232, 204, 138), "dunes"),
    "rocky_desert": ((190, 156, 112), "rocks"),
    "oasis": ((92, 146, 70), "trees"),
    "marsh": ((96, 124, 92), "tufts"),
    "dense_forest": ((52, 102, 52), "trees"),
    "light_forest": ((112, 152, 78), "shrubs"),
    "meadow": ((158, 186, 96), "dots"),
    "scrub": ((160, 150, 96), "shrubs"),
    "alpine": ((126, 144, 100), "rocks"),
}
NAMES = list(BIOMES)
ID = {name: i for i, name in enumerate(NAMES)}
MAIN = NAMES[:15]


def classify(land, elev, temp, moist, summer_dry, winter_wet):
    b = np.full(land.shape, ID["ocean"], np.uint8)
    cold, mild, hot = temp < 5, (temp >= 5) & (temp < 20), temp >= 20
    rules = [
        ("tundra", cold & ((temp < -1) | (moist < 0.3))),
        ("taiga", cold & (temp >= -1) & (moist >= 0.3)),
        ("steppe", mild & (moist < 0.28)),
        ("grassland", mild & (moist >= 0.28) & (moist < 0.5)),
        ("forest", mild & (moist >= 0.5)),
        ("desert", hot & (moist < 0.28)),
        ("savanna", hot & (moist >= 0.28) & (moist < 0.6)),
        ("jungle", hot & (moist >= 0.6)),
        ("mediterranean", (temp >= 11) & (temp < 23) & (summer_dry < 0.38)
         & (winter_wet > summer_dry + 0.1)),
        ("mountain", elev > 0.52),
        ("snow", (elev > 0.52) & (temp < -3)),
        ("ice", temp < -10),
    ]
    for name, mask in rules:
        b[land & mask] = ID[name]
    b[~land & (temp < -15)] = ID["ice"]
    return b


def refine(biomes, elev, moist, slope, patch, water_near):
    """Split biomes into sub-biomes. `patch` is mid-scale noise in [0, 1]."""
    out = biomes.copy()

    def put(source, mask, target):
        out[(biomes == ID[source]) & mask] = ID[target]

    put("desert", patch > 0.62, "dunes")
    put("desert", (slope > 0.012) | (patch < 0.3), "rocky_desert")
    put("desert", water_near & (patch > 0.58), "oasis")
    put("forest", patch > 0.55, "dense_forest")
    put("forest", patch < 0.32, "light_forest")
    put("jungle", patch < 0.3, "light_forest")
    put("grassland", patch > 0.64, "meadow")
    put("grassland", patch < 0.26, "light_forest")
    put("steppe", patch < 0.32, "scrub")
    put("savanna", patch > 0.66, "scrub")
    put("mountain", (elev < 0.62) & (moist > 0.35) & (patch > 0.45), "alpine")
    flat_wet = water_near & (slope < 0.006) & (moist > 0.4) & (patch > 0.45)
    for source in ("grassland", "forest", "tundra", "taiga", "jungle"):
        put(source, flat_wet, "marsh")
    return out
