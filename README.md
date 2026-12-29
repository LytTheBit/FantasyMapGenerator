# Fantasy Map Generator

Turns a black and white mask (black = land, white = sea) into a fantasy planet: plate tectonics, seasonal climate, rivers, lakes, biomes and a zoomable detailed map.

![World map](example/world.png)

Detailed generation of one region:

![Detail](example/detail.png)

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

Results are saved in `output/Output <mask name>/`. Detailed maps go to its `detail/<name>/` folder: double-click `viewer.html` to open it in a browser (wheel or +/- to zoom, drag to move).

Inside `tiles/`, the folders are `zoom level/column/row.jpg`: level 0 is the whole map in one image, each following level doubles the resolution. The viewer picks them for you.

The region numbers are degrees of longitude and latitude: read them on the grid of `combined.png`.

Start with a region: the whole planet at x10 is a 16000x8000 image and takes several minutes.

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
| `mapgen/detail.py` | Tiles, minor rivers, viewer |

## Main settings

| Key | Effect |
|---|---|
| `seed` | A different world with the same coastlines |
| `plates`, `tectonic_strength`, `hills` | Relief |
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
- River paths follow a grid, so some straight or diagonal stretches remain.
- Minor rivers come from a grid `hydro_scale` times the world size: at very high scales they look sparse.
- The legend and graticule appear only on the world map.
- Shapes near the poles are distorted when projected on a globe.
