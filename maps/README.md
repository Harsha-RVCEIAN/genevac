# Building Environment Maps

This directory contains JSON configurations representing floor plans and environments for GenEvac-Sentinel.

## Purpose of this Directory
The `maps/` directory is dedicated to canonical and reference environment definitions in JSON format (such as `building_main.json`). Procedural generators (`OpenHall`, `Bottleneck`, `CorridorNetwork`, `MultiRoom`) generate layouts programmatically as canonical `Building` data models and JSON geometry rather than raster image files.

Image files are **never automatically generated or saved** into `maps/` or other project directories. Image generation is strictly an explicit, caller-initiated action.

## Included Map Files
- **`building_main.json`**: The canonical $40.0\text{ m} \times 30.0\text{ m}$ educational building layout featuring:
  - 4 rooms (`room_1`, `room_2`, `room_3`, `room_4`)
  - 1 central horizontal corridor (`main_corridor`, $3.0\text{ m}$ width)
  - 4 doorway portals connecting each room to the corridor ($2.0\text{ m}$ width)
  - 3 exterior boundary exits (`exit_left`, `exit_right`, `exit_bottom`)
  - 4 static interior furniture obstacles ($2.0\text{ m} \times 1.5\text{ m}$)
  - Full $0.2\text{ m}$ wall footprints

## Schema Specification
All JSON map files conform to schema version `"1.0"`. Deserialization verifies:
- Top-level `"schema_version": "1.0"`
- Geometry coordinates in continuous metres
- Non-overlapping boundary and doorway constraints

## Usage Examples

### Loading a Map
```python
from genevac.environment.serialization import load_building

building = load_building("maps/building_main.json")
print(f"Loaded {building.id}: {building.width}m x {building.height}m")
```

### Visualizing a Map Interactively
```bash
PYTHONPATH=src .venv/bin/python3 -m genevac.visualization.app --json maps/building_main.json
```
Interactive viewer controls:
- `[SPACE]`: Pause / Resume simulation stepping
- `[R]`: Deterministic reset to initial state
- `[D]`: Toggle debug overlay (clearance buffers, component IDs, route vectors)
- `[Q]` / `[ESC]`: Quit viewer

### Exporting Layout Images
To export a static image render (PNG, JPG, BMP) headlessly without opening an interactive window:

**Via CLI:**
```bash
# Export the canonical building to a caller-chosen destination:
PYTHONPATH=src .venv/bin/python3 -m genevac.visualization.app --json maps/building_main.json --export /path/to/output.png

# Export with debug overlays enabled:
PYTHONPATH=src .venv/bin/python3 -m genevac.visualization.app --json maps/building_main.json --debug --export /path/to/output_debug.png
```

**Via Python API:**
```python
from genevac.environment.serialization import load_building
from genevac.visualization import export_building_render

building = load_building("maps/building_main.json")

# Export to caller-controlled path with overwrite protection
export_building_render(
    building=building,
    output_path="render_output.png",
    width=1200,
    height=800,
    show_debug=True,
    overwrite=False,  # Set True to allow replacing an existing file
)
```

### Export Safety and Overwrite Behavior
- **Destination path**: The caller completely controls where exported files are saved.
- **Overwrite protection**: By default, `export_building_render(..., overwrite=False)` raises `FileExistsError` if the target file already exists, preventing accidental data loss. Setting `overwrite=True` replaces the file.
- **Atomic file creation**: Images are saved to an isolated temporary file and atomically renamed upon completion to avoid leaving partial or corrupted files if interrupted.
