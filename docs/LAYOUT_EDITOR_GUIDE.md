# GenEvac-Sentinel: Pygame Layout Editor Guide

## 1. Overview & Launch

The **Pygame Layout Editor** is integrated directly into [`SimulationApp`](../src/genevac/visualization/app.py) (`AppMode.EDITOR`), sharing the canonical `Building` domain model, `Viewport` coordinate system, and `EnvironmentRenderer` with Simulation Mode.

### Launch Commands
```bash
# Launch directly in Editor Mode
PYTHONPATH=src .venv/bin/python3 -m genevac.visualization.app --mode editor

# Launch in Simulation Mode (press E to switch to Editor Mode, S to return)
PYTHONPATH=src .venv/bin/python3 -m genevac.visualization.app
```

---

## 2. Implementation Status by Phase

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1** | Editor Foundation, Toolbar, Viewport, Grid & Snap | **Implemented & Manually Verified** |
| **Phase 2** | Layout Loading, Selection, Move, Rotate & Resize | **Implemented & Manually Verified** |
| **Phase 3** | Manual Drawing (Rooms, Corridors, Walls, Obstacles) | **Implemented & Manually Verified** |
| **Phase 4** | Composition Palette, Staging, Delete & Universal Scaling | **Implemented & Manually Verified** |
| **Phase 5** | Component Connection & Geometry Validation | **Implemented & Manually Verified** |
| **Phase 6** | Interactive Exit and Doorway Controls | **Implemented & Approved** |
| **Phase 6.5** | Automatic Wall Generation | **Implemented & Approved** |
| **Phase 7** | Save and Load Custom Layouts | **Implemented (Awaiting Manual Desktop Verification)** |

---

## 3. Phase 1 – Editor Foundation (Verified)

- **Dual Modes**: `AppMode.SIMULATION` (`S`) and `AppMode.EDITOR` (`E`) inside one Pygame window.
- **Workspace Layout** (`EditorController` in [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py)):
  - **Top Header Bar** (`TOP_BAR_HEIGHT = 44`): Displays active building ID, unsaved-changes `*` indicator, and building dimensions in metres.
  - **Left Vertical Toolbar** (`TOOLBAR_WIDTH = 156`): Tool buttons, viewport controls, grid/snap toggles, and mode switch.
  - **Central Clipped Canvas**: Dedicated editing viewport between toolbar and properties panel.
  - **Right Properties Panel** (`PROPS_WIDTH = 236`): Selected component/group details, action buttons, corridor width controls, scaling controls, and validation/status feedback.
  - **Bottom Status Bar** (`STATUS_BAR_HEIGHT = 28`): Active mode, tool, zoom percentage, cursor world coordinates `(x, y) m`, grid/snap state, and current selection.
- **Viewport, Zoom, Pan & Grid**:
  - Mouse wheel or `+`/`-` zooms around the cursor/canvas center.
  - Middle/right mouse drag or **Pan (`H`)** tool pans the canvas.
  - **Fit Layout (`F` / `0`)** resets zoom and pan to frame the building.
  - **Grid (`G`)** toggles the adaptive world-space coordinate grid; **Snap Grid (`Shift+G`)** snaps coordinates to `grid_spacing_m` (default `1.0 m`).

---

## 4. Phase 2 – Layout Manipulation (Verified)

- **Loading Generated Layouts & JSON (`L` / Load Layout)**:
  - Supports loading all four procedural layout families (`OpenHall`, `Bottleneck`, `CorridorNetwork`, `MultiRoom`), JSON files from `maps/`, or a **New Blank Canvas (`40x30m`)**.
  - Operates on an isolated deep copy with an unsaved-changes confirmation banner (`Replace` / `Cancel`) and rollback on load errors.
- **Selection & Click-Cycling (`V` / Select)**:
  - Selects obstacles, exits, doorways, walls, spawn regions, walkable areas (rooms/corridors), and staged groups. Repeated clicks at the same pixel cycle through overlapping hits.
- **Manipulation (`M` / Move, `R` / Rotate)**:
  - `Obstacle` and `SpawnRegion` components (`is_manipulable = True`) support drag-to-move, 90° rotation (`R`), and handle resizing.
  - Every edit is validated via `Building.validate()` and `LayoutValidator.validate_layout()`, rolling back completely on failure.

---

## 5. Phase 3 – Manual Drawing (Verified)

- **Drawing Tools**:
  - **Draw Room (`1`)**: Click-and-drag axis-aligned `WalkableArea(area_type="room")` (minimum `1.0 x 1.0 m`).
  - **Draw Corridor (`2`)**: Click-and-drag horizontal or vertical `WalkableArea(area_type="corridor")` using configurable `corridor_width_m` (default `3.0 m`, adjustable `[` / `]` in `0.5 m` steps, clamped `[0.8, 10.0] m`). Orientation is determined from actual drag direction, with `CORRIDOR_EDGE_TOLERANCE_M = 0.45 m` edge alignment for left/right/top/bottom and parallel side boundaries, establishing reciprocal `connected_area_ids`. Minimum length `1.0 m`, minimum width `0.8 m`.
  - **Draw Wall (`3`)**: Axis-aligned `Wall` segment (minimum length `0.5 m`, thickness `0.2 m`).
  - **Draw Obstacle (`4`)**: Rectangular `Obstacle` inside walkable space (minimum `0.3 x 0.3 m`).
- **Live Preview & Validation**: Displays world-space dimensions during drag; `Esc` cancels without mutating `Building`. Invalid, overlapping, or disconnected geometry is rejected and rolled back.

---

## 6. Phase 4 – Composition, Staging, Deletion & Universal Scaling (Verified)

Implemented across [`src/genevac/visualization/composition.py`](../src/genevac/visualization/composition.py) and [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py):

- **Composition Palette (`P`)**:
  - **Generated Layouts (`Group`)**: `OpenHall`, `Bottleneck`, `CorridorNetwork`, `MultiRoom` (compact template configurations).
  - **Components**: `Room`, `Corridor`, `Wall`, `Obstacle`, and `SpawnRegion` (marked `Area Req` — requires a parent `WalkableArea` underneath).
  - Dragging from the palette onto the canvas shows a live valid (cyan) / invalid (red) preview respecting zoom, pan, and snap-to-grid; `R` rotates the preview 90° clockwise; `Esc` cancels.
- **Temporary Composition Staging (`StagedGroup`)**:
  - Multiple generated layouts (of the same or mixed families) can be placed on the same canvas without being rejected as disconnected.
  - When `Building` already has walkable areas, additional layouts or disconnected components are staged in `staged_groups` with status **`Pending Connection`**, keeping the committed `Building` valid.
  - Each staged group receives globally unique regenerated IDs (`remap_group_ids_for_staging()`), retains internal doorways/walls/obstacles/exits/spawn-regions, and can be independently selected, moved, rotated, duplicated (`D`), and scaled.
- **Delete Functionality (`Del` / `Backspace` / Delete button)**:
  - Deleting a staged group or the sole walkable area prompts for confirmation (`Delete` / `Cancel`); cancelling leaves the canvas untouched.
  - Deleting committed components (`obstacle`, `spawn_region`, `wall`, `walkable_area`) performs dependency-aware cleanup and transactional rollback if remaining geometry becomes invalid.
- **Universal Resizing & Scaling System**:
  - **8 Resize Handles**: Top-left (`nw`), top-center (`n`), top-right (`ne`), middle-left (`w`), middle-right (`e`), bottom-left (`sw`), bottom-center (`s`), bottom-right (`se`) rendered for `obstacle`, `spawn_region`, `walkable_area` (room/corridor), `wall` (`is_resizable = True`), and selected `StagedGroup`s.
  - **Shared Transformation Core** (`scale_composition_group()`, `scale_building_layout()`): Supports **Uniform (`U`)** and **Non-Uniform** scaling (`Scale -10%`, `Scale +10%`, `W -1m`, `W +1m`, `H -1m`, `H +1m`, `Reset Size`) across individual components, staged groups, and entire generated layouts while preserving doorways, exits, walls, connectivity, and spawn-region parent references, with full validation rollback.

---

## 7. Phase 5 – Connections and Geometry Validation (Implemented, Awaiting Manual Approval)

Implemented across [`src/genevac/visualization/connection.py`](../src/genevac/visualization/connection.py) and [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py):

- **Connect Tool (`C`)**: Two-step click workflow — click a source `WalkableArea` (committed or inside a `StagedGroup`), hover over potential targets to see green (valid) / red (invalid) target highlights and a live connection preview, and click a target to connect (or `Esc` to cancel).
- **Supported Connections**: Room-to-room, room-to-corridor, corridor-to-corridor, staged-to-staged (merges into one unified `StagedGroup`), and staged-to-committed (merges the staged layout into the canonical `Building`).
- **Geometry Rules**:
  - **Shared Boundary**: Uses `GeometryComposer.compute_shared_boundary()` (`>= 0.8 m`), creates a `Doorway` via `GeometryComposer.create_doorway_on_boundary()`, splits overlapping `Wall` segments around the opening, and adds reciprocal `connected_area_ids`.
  - **Bridge Corridor**: For separated areas aligned along X or Y by `>= 0.8 m` with gap `>= 1.0 m` and no 2D overlaps, inserts a connecting `WalkableArea(area_type="corridor")`, splits perimeter walls, creates boundary doorways, and updates reciprocal `connected_area_ids`.
- **Validation & Rollback**: Prevents self-connections and duplicate graph edges; snapshots `Building` and `staged_groups` before every attempt, runs `Building.validate()` + `LayoutValidator.validate_layout()` (or `validate_staged_group()`), and rolls back completely on failure.

---

## 8. Phase 6 – Interactive Exit and Doorway Controls (Implemented, Awaiting Manual Verification)

Implemented across [`src/genevac/visualization/portals.py`](../src/genevac/visualization/portals.py) and [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py):

- **Add Exit (`5`)**: Click along any valid exterior boundary touching a `WalkableArea` to place an `Exit` (live green/red preview), automatically splitting overlapping perimeter walls.
- **Add Doorway (`6`)**: Click along a shared boundary between two `WalkableArea`s (`>= 0.8 m`) to place a `Doorway` (live preview), updating reciprocal `connected_area_ids` and splitting overlapping walls.
- **Move, Resize & Properties**:
  - Drag a selected `Exit` or `Doorway` in **Move (`M`)** mode to slide it along its valid boundary.
  - Use `W -1m` / `W +1m` (steps of `0.5 m` for portals) to resize opening widths (`[0.8, 10.0] m`).
  - Press `O` or click **Open/Close** to toggle an `Exit` between `OPEN` and `CLOSED` (validated against `LayoutValidator` egress reachability).
- **Safe Deletion & Rollback**: Deleting an `Exit` or `Doorway` (`Del` / `Backspace`) prompts confirmation and runs `Building.validate()` + `LayoutValidator.validate_layout()`, rolling back if removal would disconnect areas or violate egress reachability.

---

## 9. Phase 6.5 – Automatic Wall Generation

Implemented across [`src/genevac/visualization/auto_walls.py`](../src/genevac/visualization/auto_walls.py) and [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py):

- **Exposed Perimeter Detection**: Automatically generates `wall_auto_*` walls along exposed `WalkableArea` boundaries while leaving shared area boundaries, `Doorway`s, `Exit`s, and manual/generator walls unobstructed and duplicate-free.
- **Auto Walls (`A`)**: Toggleable via toolbar button or `A` hotkey; recalculates after room/corridor creation, resizing, deletion, and Phase 5 connections.

---

## 10. Phase 7 – Save and Load Custom Layouts (Implemented, Awaiting Manual Verification)

Implemented across [`src/genevac/visualization/layout_io.py`](../src/genevac/visualization/layout_io.py) and [`src/genevac/visualization/editor.py`](../src/genevac/visualization/editor.py):

- **Save (`Ctrl+S` / Save button) & Save As (`Ctrl+Shift+S` / Load menu)**: Serializes the canonical `Building` using `genevac.environment.serialization` (`schema_version: "1.0"`), plus optional `staged_groups` and `editor_settings.auto_walls_enabled`, without transient drag/UI state.
- **Load (`L` / `Ctrl+O`)**: Reconstructs and validates `Building` + `staged_groups` via `Building.validate()` and `LayoutValidator.validate_layout()`, rejecting malformed JSON, unsupported schema versions, and invalid geometry without modifying the active layout.
- **Unsaved-Change Guard**: Displays a three-choice banner (**Save**, **Discard**, **Cancel**) before replacing an unsaved layout.

---

## 11. Verified Keyboard Shortcuts

### Global (`SimulationApp`)
| Key | Action |
| :--- | :--- |
| `E` | Switch to **Editor Mode** |
| `S` | Switch to **Simulation Mode** |
| `Q` | Quit application |
| `D` | Toggle debug overlay (**Simulation Mode only**; in Editor Mode, `D` duplicates selection) |

### Editor Mode (`EditorController`)
| Key | Action |
| :--- | :--- |
| `L` | Toggle Load Layout menu |
| `Ctrl+S` / `Cmd+S` | **Save** current layout (Phase 7) |
| `Ctrl+Shift+S` | **Save As** (`maps/custom_layout.json`) (Phase 7) |
| `Ctrl+O` / `Cmd+O` | Open Load / File menu (Phase 7) |
| `A` | Toggle **Auto Walls** (Phase 6.5) |
| `P` | Toggle Composition Palette |
| `V` | **Select** tool |
| `M` | **Move** tool |
| `1` | **Draw Room** tool |
| `2` | **Draw Corridor** tool |
| `3` | **Draw Wall** tool |
| `4` | **Draw Obstacle** tool |
| `5` | **Add Exit** tool (Phase 6) |
| `6` | **Add Doorway** tool (Phase 6) |
| `C` | **Connect** tool (Phase 5) |
| `O` | Toggle selected Exit Open/Closed (Phase 6) |
| `H` | **Pan** tool |
| `D` | Duplicate selected component or staged group |
| `Delete` / `Backspace` | Delete selected component or staged group |
| `R` | Rotate selected component/group or active compose preview 90° |
| `U` | Toggle Uniform scaling (`ON` / `OFF`) |
| `[` / `]` | Decrease / Increase `corridor_width_m` by `0.5 m` |
| `G` / `Shift+G` | Toggle Grid visibility / Toggle Snap-to-Grid |
| `+` (`=`) / `-` | Zoom In / Zoom Out |
| `F` / `0` | Fit Layout to canvas |
| `Esc` | Cancel active drag, compose, connection, or load menu; otherwise clear selection |
