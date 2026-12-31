"""Configuration loading."""
import json
from pathlib import Path

PATH_KEYS = ("land_mask", "mountain_mask", "paint_mask", "output_dir", "texture_dir")


def load_config(path="config.json"):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for key in PATH_KEYS:  # paths are relative to the config file
        if cfg.get(key):
            cfg[key] = str(path.parent / cfg[key])
    return cfg


def output_folder(cfg):
    """output/Output <input file name>, so that every mask keeps its own results."""
    name = f"Output {Path(cfg['land_mask']).stem}"
    if cfg.get("seed_in_name"):
        name += f" seed{cfg['seed']}"
    return Path(cfg["output_dir"]) / name
