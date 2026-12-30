"""Command line entry point.

python generate.py                        world map only
python generate.py --seed 123             a specific world
python generate.py --random 6             six random worlds to choose from
python generate.py --seed 123 --detail    zoomable planet of that world
python generate.py --region -120 0 -60 45 --scale 30
"""
import argparse
import multiprocessing as mp
import os
import random
import time

from PIL import Image, ImageDraw

from mapgen.config import load_config, output_folder
from mapgen.detail import generate_detail
from mapgen.world import generate_world


def quiet_world(cfg):
    generate_world(cfg, log=lambda _: None)
    return cfg["seed"], output_folder(cfg)


def random_worlds(cfg, count, workers):
    """Generate `count` worlds in parallel, plus a sheet to compare them."""
    seeds = random.sample(range(1, 100000), count)
    jobs = [dict(cfg, seed=s, seed_in_name=True) for s in seeds]
    # each world needs a lot of memory: keep the default number of processes low
    processes = workers or max(1, min(count, (os.cpu_count() or 1) // 2, 4))
    # create the textures once, before the processes need them
    from mapgen.textures import load_textures
    load_textures(cfg["texture_dir"])
    results = []
    with mp.get_context("spawn").Pool(processes) as pool:
        for seed, folder in pool.imap(quiet_world, jobs):
            results.append((seed, folder))
            print(f"  [{len(results)}/{count}] seed {seed}: {folder.name}")

    thumbs = []
    for seed, folder in results:
        img = Image.open(folder / "combined.png").convert("RGB")
        img.thumbnail((640, 640))
        d = ImageDraw.Draw(img)
        d.rectangle([img.width - 110, 6, img.width - 6, 26], fill=(0, 0, 0))
        d.text((img.width - 102, 10), f"seed {seed}", fill=(255, 255, 255))
        thumbs.append(img)
    columns = min(3, count)
    w, h = thumbs[0].size
    sheet = Image.new("RGB", (w * columns, h * ((count + columns - 1) // columns)))
    for i, img in enumerate(thumbs):
        sheet.paste(img, (i % columns * w, i // columns * h))
    path = output_folder(dict(cfg, seed_in_name=False)).with_suffix("")
    path = path.parent / f"{path.name} comparison.png"
    sheet.save(path)
    print(f"Compare them in {path}")
    print("Then: python generate.py --seed <number> --detail")


def main():
    p = argparse.ArgumentParser(description="Fantasy map generator")
    p.add_argument("config", nargs="?", default="config.json")
    p.add_argument("--seed", type=int, help="override the config seed")
    p.add_argument("--random", type=int, metavar="N", help="generate N random worlds")
    p.add_argument("--detail", action="store_true", help="render the whole planet in detail")
    p.add_argument("--region", nargs=4, type=float,
                   metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    p.add_argument("--scale", type=float, help="detail scale (default from config)")
    p.add_argument("--workers", type=int, help="parallel processes")
    args = p.parse_args()
    if args.random is not None and (args.random < 1 or args.detail or args.region or args.seed is not None):
        p.error("--random N needs N >= 1 and cannot be combined with --seed, --detail or --region")

    start = time.time()
    cfg = load_config(args.config)
    if args.random:
        random_worlds(cfg, args.random, args.workers)
    else:
        if args.seed is not None:
            cfg.update(seed=args.seed, seed_in_name=True)
        world = generate_world(cfg)
        if args.detail or args.region:
            generate_detail(world, cfg, args.region, args.scale, args.workers)
    print(f"Done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
