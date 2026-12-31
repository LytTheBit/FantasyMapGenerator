# Fantasy Map Generator

Turns a black and white mask (black = land, white = sea) into a fantasy planet: plate tectonics, seasonal climate, rivers, lakes, biomes and a zoomable detailed map.

![World map](output/Output%20Test/combined.png)

Every run also writes the data layers. These come from the same test mask:

| Biomes | Physical geography |
|---|---|
| ![Biomes](output/Output%20Test/biomes.png) | ![Geography](output/Output%20Test/geography.png) |

| Temperature | Moisture |
|---|---|
| ![Temperature](output/Output%20Test/temperature.png) | ![Moisture](output/Output%20Test/moisture.png) |

## Install

Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

The graphical interface also needs Tkinter (included in the Windows and macOS installers from python.org; on Debian/Ubuntu: `sudo apt install python3-tk`).

## Use

Set `land_mask` in `config.json` to your image (2:1 ratio, north pole at the top), then:

```bash
python gui.py                                  # sliders and preview
python generate.py                             # world map only
python generate.py --detail                    # whole planet, x10, zoomable
python generate.py --region -15 40 45 75       # only a region (lon_min lat_min lon_max lat_max)
python generate.py --region 0 40 15 50 --scale 30
```

Results are saved in `output/Output <mask name>/`. Detailed maps go to its `detail/<name>/` folder, which Git ignores.

### Viewer

Double-click `viewer.html` to open a detailed map in a browser. No internet connection or server is needed.

- Wheel, `+`/`-` or double click to zoom, drag to move, `Fit` to see everything.
- Each zoom level is rendered separately: large mountains and main rivers from far away, tributaries, trees and sub-biomes up close.
- `Hide icons` removes mountains, trees and other symbols from the detailed map.
- `Compare size...` adds the true-size outline of Italy, Europe, the USA, South America, Africa or Australia (data: Natural Earth, public domain). Drag it around; double-click it to remove it.
- The drop-down switches to the world layers (temperature, moisture, ...).
- `Grid` and `Legend` toggle the overlays; the status box shows the coordinates under the mouse.
- `Select region` (or Shift + drag) draws a rectangle and gives you the command that renders it in more detail.
- Rendered regions show up as yellow frames on less detailed maps: click one to open it.

Inside `tiles/`, the folders are `zoom level/column/row.jpg`; the viewer picks them for you.

The region arguments are degrees: `LON_MIN LAT_MIN LON_MAX LAT_MAX` (west and south are negative).

Start with a region or with `--detail --scale 3`: the whole planet at x10 is 16000 pixels wide and takes a long time.

## Seeds

```bash
python generate.py --random 6           # six worlds, one folder each, plus a comparison sheet
python generate.py --seed 4821          # regenerate one of them
python generate.py --seed 4821 --detail # then add the detail
```

With `--seed` or `--random` the folder is `output/Output <mask name> seed<N>/` (ignored by Git). Every folder also holds `plates.png` (tectonic plates) and `settings.json` (the settings used).

In the viewer, the scale bar and `Measure` use `planet_circumference_km` from `config.json` (default 40075, as Earth).

## Manual painting

```bash
python generate.py --paint-template   # creates paint_template.png and lists the colors
```

Paint over a copy of the template (or on a transparent image of the same ratio), then set `paint_mask` in `config.json`.

| Color | Feature | Color | Feature |
|---|---|---|---|
| `#FF0000` | mountains | `#00FF00` | forest |
| `#0000FF` | river (thin line ending in the sea or a painted lake) | `#008000` | jungle |
| `#00FFFF` | lake | `#FF8000` | grassland |
| `#FFFF00` | desert | `#804000` | savanna |
| `#FF00FF` | steppe | `#000080` | taiga |
| `#8000FF` | tundra | | |

Mountains close to a plate boundary bend it locally; far from one they are treated as an old range. Rivers, lakes and climate are recomputed, and `changes.png` highlights what differs from the unpainted world. `climate_lock_radius_km` (0 = off) keeps the climate unchanged far from your edits.

## Speed, cache and tests

Install `numba` for much faster generation (optional). The world and its minor rivers are cached in `cache/` inside each output folder; `--no-cache` recomputes them.

```bash
python -m unittest discover tests
```

## Winds, notes and images

`winds_july.png` and `winds_january.png` show the prevailing winds. In the viewer you can add notes (click one to edit it) and save and load them as JSON: keep a saved file, because browser storage can be cleared. `Export PNG` needs the map opened with:

```bash
python generate.py --view
```

## Layout

| File | Role |
|---|---|
| `mapgen/terrain.py` | Plate tectonics and elevation |
| `mapgen/climate.py` | Winds, currents, July and January climate |
| `mapgen/hydrology.py` | Drainage, lakes, river paths |
| `mapgen/biomes.py` | Biomes and sub-biomes |
| `mapgen/textures.py` | Procedural textures |
| `mapgen/render.py` | World layers, icons, legend, grid |
| `mapgen/world.py` | World pipeline and erosion |
| `mapgen/detail.py` | Zoom levels, tiles, minor rivers |
| `mapgen/viewer.py` | HTML viewer |
| `mapgen/paint.py` | Manual painting |
| `mapgen/cache.py`, `mapgen/fast.py` | Cache and compiled kernels |
| `tests/` | Automated checks |

## Main settings

| Key | Effect |
|---|---|
| `seed` | A different world with the same coastlines |
| `plates`, `tectonic_strength`, `hills` | Relief |
| `minor_ranges` | Number of lower, shorter chains on the world map; even smaller ones appear from scale 4 up |
| `mountain_mask` | Optional mask with your own mountain ranges in black |
| `erosion` | Depth of river valleys |
| `season_shift` | How far wind bands move between seasons |
| `ocean_currents` | Strength of warm and cold coastal currents |
| `moisture_reach`, `rainfall` | Moisture |
| `river_threshold`, `minor_river_ratio` | Lower values give more rivers |
| `lake_depth` | Lower values give more lakes |
| `detail_scale`, `coast_roughness` | Detailed generation |
| `hydro_scale` | Resolution of minor rivers (higher is slower) |

## Textures

Missing textures are created in `textures/` on the first run. Replace any PNG with your own seamless 256x256 image; delete it to get the default back.

## Limitations

- Climate and tectonics are plausible approximations, not simulations.
- Minor rivers come from a grid `hydro_scale` times the world size: at very high scales they look sparse.
- A region does not add new tributaries beyond the `hydro_scale` grid; raise it for very deep zooms.
- Shapes near the poles are distorted when projected on a globe.
