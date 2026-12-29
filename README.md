# Fantasy Map Generator

Turns a black and white mask (black = land, white = sea) into a textured fantasy world map with several data layers.

![Example output](example/combined.png)

## Quick start

```bash
pip install -r requirements.txt
python generate_map.py
```

This renders the bundled `example/mask.png`. To use your own map, point `land_mask` in `config.json` to your file, or run `python generate_map.py other_config.json`.

The mask is read as a whole planet: north pole at the top, south pole at the bottom, east and west edges connected. A 2:1 ratio works best.

## Output layers (`output/`)

| File | Content |
|---|---|
| `elevation.png` | Grayscale heightmap |
| `temperature.png` | Mean annual temperature |
| `moisture.png` | Moisture index |
| `biomes.png` | Flat biome colors |
| `geography.png` | Relief and rivers |
| `combined.png` | Biomes, relief, rivers, coasts and icons |

## Configuration

Paths are relative to the config file.

| Key | Effect |
|---|---|
| `seed` | Different terrain and climate details, same coastlines |
| `width` | Output width in pixels (height follows the mask ratio) |
| `mountain_mask` | Optional mask with mountain ranges drawn in black |
| `random_mountains`, `terrain_roughness` | Amount of relief |
| `equator_temp`, `pole_temp` | Temperature range in °C |
| `lapse_rate` | How fast temperature drops with elevation |
| `rainfall` | Global moisture multiplier |
| `moisture_reach` | How far humid air travels inland |
| `river_threshold` | Lower values give more rivers |
| `icons` | Draw mountain and tree icons |
| `colors` | Palette |

## Custom textures

Put seamless images in `textures/`, named after the biomes: `ice.png`, `tundra.png`, `taiga.png`, `steppe.png`, `grassland.png`, `forest.png`, `desert.png`, `savanna.png`, `jungle.png`, `mountain.png`, `snow.png`, `ocean.png`, `shallows.png`. They only affect `combined.png`.

## Limitations

The climate is a plausible approximation, not a simulation: there are no ocean currents or seasons. Shapes near the poles look distorted when the map is projected on a globe.
