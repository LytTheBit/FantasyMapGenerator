"""Saves the computed world so that later runs can skip the heavy work."""
import hashlib
import json
from pathlib import Path

import numpy as np

IGNORED = {"output_dir", "texture_dir", "icons", "grid", "legend", "detail_scale",
           "seed_in_name", "planet_circumference_km", "land_mask", "mountain_mask",
           "paint_mask"}


def key(cfg, *extra):
    """Changes whenever the settings, the input images or the code change."""
    digest = hashlib.sha1()
    settings = {k: v for k, v in cfg.items() if k not in IGNORED}
    digest.update(json.dumps([settings, extra], sort_keys=True).encode())
    for name in ("land_mask", "mountain_mask", "paint_mask"):
        if cfg.get(name):
            digest.update(name.encode() + Path(cfg[name]).read_bytes())
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.read_bytes())
    return digest.hexdigest()


def load(path, expected):
    try:
        with np.load(path, allow_pickle=False) as data:
            if str(data["key"]) != expected:
                return None
            return {k: (data[k] if data[k].ndim else data[k].item())
                    for k in data.files if k != "key"}
    except (OSError, ValueError, KeyError):
        return None


def save(path, value, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, key=value, **data)
