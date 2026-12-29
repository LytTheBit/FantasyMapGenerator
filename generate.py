"""Command line entry point.

python generate.py                      world map only
python generate.py --detail             world map + zoomable planet (x10)
python generate.py --region -120 0 -60 45 --scale 30
"""
import argparse
import time

from mapgen.config import load_config
from mapgen.detail import generate_detail
from mapgen.world import generate_world


def main():
    p = argparse.ArgumentParser(description="Fantasy map generator")
    p.add_argument("config", nargs="?", default="config.json")
    p.add_argument("--detail", action="store_true", help="render the whole planet in detail")
    p.add_argument("--region", nargs=4, type=float,
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--scale", type=float, help="detail scale (default from config)")
    p.add_argument("--workers", type=int, help="processes (default: all cores)")
    args = p.parse_args()

    start = time.time()
    cfg = load_config(args.config)
    world = generate_world(cfg)
    if args.detail or args.region:
        generate_detail(world, cfg, args.region, args.scale, args.workers)
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
