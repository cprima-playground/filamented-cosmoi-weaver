# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**filamented-cosmoi-weaver** generates procedural 3D cosmic web animations with perfect harmonic loops. Galaxies are placed along invisible filament structures (k-NN graph topology) and orbit around them in synchronized harmonic motion, rendered as SVG/PNG/MP4.

## Core Architecture

### Three-Phase Pipeline

1. **Generation** (`generate_cosmos.py`) → Cosmos JSON
   - Creates immutable cosmic structure (clusters, filaments, galaxies, stars)
   - Outputs to `cosmos/*.json`

2. **Animation** (`animate_cosmos.py`) → Frame sequence
   - Loads cosmos JSON, applies animation adapters, renders frames
   - Outputs to `frames/{name}/`

3. **Metadata** (`render_metadata.py`) → Observability artifacts
   - Auto-generates `!README.md`, `!filaments.svg`, `!clusters.svg` in frame directories

### Key Concepts

**Filaments = Invisible Rails**
- Filaments are straight lines connecting cluster nodes (graph edges)
- They're **metadata only** - never visible in final render
- Each galaxy has `filament_id` determining which filament it belongs to
- During animation, galaxies orbit **around** their filament centerline in 3D

**Harmonic Looping**
- Multiple adapters (orbital, camera) with different frequencies (e.g., 2.0, 3.0)
- LCM of periods determines perfect loop duration
- `--loop` flag ensures frame 0 = frame N (seamless loops)

**k-NN Filament Topology** (New in v0.3.0)
- Default: Each cluster connects to k=2 nearest neighbors
- Creates more filaments than simple loop (6+ vs 3 for 4 clusters)
- Improves spatial coverage and visual distribution
- Fallback: `filament_mode='loop'` for old circular topology

**3D Perspective Projection**
- Camera3D with view/projection matrices (projection.py)
- Depth sorting (painter's algorithm)
- Perspective size attenuation and depth fog

## Common Commands

### Generate Cosmos
```bash
# Basic generation
uv run python generate_cosmos.py --name my-cosmos --galaxies 20 --clusters 5

# With custom distribution parameters
uv run python generate_cosmos.py --name test \
  --galaxies 30 --clusters 6 --stars 200

# View metrics (auto-displayed in output)
uv run python -c "from cosmos_io import load_cosmos; from cosmos_generator import cosmos_to_summary; print(cosmos_to_summary(load_cosmos('cosmos/my-cosmos.json')))"
```

### Animate Cosmos
```bash
# Simple animation (orbital motion only)
uv run python animate_cosmos.py cosmos/my-cosmos.json \
  --animation composed \
  --adapters "orbital:frequency=2.0" \
  --duration 6 --fps 60 --format png --loop \
  -o frames/output-name

# Harmonic composition (orbital + camera)
uv run python animate_cosmos.py cosmos/my-cosmos.json \
  --animation composed \
  --adapters "orbital:frequency=2.0" \
  --adapters "camera:frequency=3.0,mode=orbit,orbit_radius=12.0" \
  --duration 60 --fps 60 --format video --loop \
  -o frames/1min-loop

# Available adapters:
# - orbital:frequency=F,orbital_radius_scale=S
# - camera:frequency=F,mode=orbit|static,orbit_radius=R
# - rotation:frequency=F
```

### Run Python Modules
```bash
uv run python <script>.py [args]
```

## Code Structure

### Data Flow: Generation

```
space_filling.py (fibonacci_sphere)
         ↓
cosmic_web.py (CosmicWeb class)
    ├─ _generate_clusters() → Fibonacci sphere + radial jitter
    ├─ _generate_filaments() → k-NN or loop topology
    └─ _place_galaxies() → Stratified sampling along filaments
         ↓
galaxy.py (Galaxy class)
    └─ star_factory.py → Fibonacci sphere star placement
         ↓
cosmos_generator.py (generate_cosmos)
    └─ cosmos_io.py (save_cosmos) → cosmos/*.json
```

### Data Flow: Animation

```
cosmos_io.py (load_cosmos) → Immutable cosmos data
         ↓
simulator.py (initialize_simulation) → Mutable sim_state
         ↓
animation_adapters.py (AnimationPipeline)
    ├─ OrbitalAdapter → Moves galaxies in circles around filament centers
    ├─ CameraAdapter → Moves camera in 3D orbits
    └─ RotationAdapter → Rotates galaxies
         ↓
animate_cosmos.py (create_frame)
    └─ projection.py (Camera3D) → 3D → 2D projection
         ↓
output_adapters.py
    ├─ SVGAdapter → frame_NNNN.svg
    ├─ PNGAdapter → frame_NNNN.png (via cairosvg)
    └─ VideoAdapter → output.mp4 (via ffmpeg)
         ↓
render_metadata.py → !README.md, !filaments.svg, !clusters.svg
```

### Key Files

**cosmos_generator.py** - Creates cosmos JSON with:
- Clusters (Fibonacci sphere positions)
- Filaments (k-NN graph edges)
- Galaxies (initial positions, star data)
- Camera (3D perspective config)
- Background (layered stars + nebula clouds)

**cosmic_web.py** - Core placement algorithm:
- `filament_mode='knn'` → k-nearest neighbor graph (default)
- `along_filament_mode='stratified'` → Even spacing prevents clustering
- `perpendicular_mode='uniform_radial'` → Even thickness (not Gaussian clumping)

**animation_adapters.py:OrbitalAdapter** - Computes orbital motion:
1. Build perpendicular basis (u_vec, v_vec) for each filament
2. For each galaxy: `new_pos = center + radius * (cos(θ) * u + sin(θ) * v)`
3. θ increases linearly with time (harmonic motion)

**projection.py** - 3D perspective:
- `Camera3D.project_point()` → NDC coordinates
- `compute_viewport_coverage()` → Grid uniformity metric
- `detect_empty_regions()` → Flood fill for blank areas
- `compute_clustering_metric()` → Nearest neighbor index

**render_metadata.py** - Observability:
- `!README.md` → Full render command, geometry, metrics
- `!filaments.svg` → Top-down topology diagram
- `!clusters.svg` → Camera perspective view

## Distribution Quality Metrics

When generating cosmos, check output for:
- **Viewport Coverage Score**: >0.70 (good uniform distribution)
- **Largest Empty Region**: <25% (no large blank areas)
- **Clustering Index (NNI)**: 0.90-1.30 (good spacing)
- **Depth Utilization**: >0.60 (uses 3D depth range)

Poor metrics → Increase galaxies/clusters or adjust filament_k parameter.

## Animation Adapter Parameters

### OrbitalAdapter
- `frequency`: Orbital cycles per duration (e.g., 2.0 = 2 complete orbits)
- `orbital_radius_scale`: Multiplier for orbit radius (default: 1.0)

### CameraAdapter
- `frequency`: Camera cycles per duration
- `mode`: 'orbit' (spherical) or 'static' (fixed position)
- `orbit_radius`: Distance from origin (default: 12.0)

### Composing Adapters
Multiple adapters create harmonic motion:
```bash
--adapters "orbital:frequency=2.0" \
--adapters "camera:frequency=3.0,mode=orbit"
```
- Orbital: 2 cycles/duration → period = duration/2
- Camera: 3 cycles/duration → period = duration/3
- LCM(2, 3) = 6 → Perfect loop every 6 seconds

## Coordinate Systems

- **World Space**: 3D cosmos centered at origin
- **Camera Space**: Camera at origin, looking down -Z
- **NDC**: Normalized Device Coordinates [-1, 1]³
- **Screen Space**: Pixel coordinates [0, width] × [0, height]

## Important Implementation Details

### Filament Basis Vectors
OrbitalAdapter builds 3D perpendicular basis for each filament:
```python
axis = normalize(cluster_b - cluster_a)  # Filament direction
u_vec = perpendicular_to(axis)
v_vec = cross(axis, u_vec)
# Orbit plane = span(u_vec, v_vec)
```

### Backward Compatibility
- Camera JSON supports both `fov` (old) and `fov_degrees` (new)
- `animate_cosmos.py` uses `.get('fov_degrees', .get('fov', 60))` pattern
- CosmicWeb supports old topology via `filament_mode='loop'`

### Output Directory Structure
```
frames/render-name/
├── !README.md          # Command, geometry, metrics
├── !clusters.svg       # Cluster visualization
├── !filaments.svg      # Topology diagram
├── frame_0000.png
├── frame_0001.png
└── ...
```
(The `!` prefix sorts metadata files to the top)

## FFmpeg Dependency

Video output requires ffmpeg in PATH. Test with:
```bash
ffmpeg -version
```

If missing, PNG frames are still generated and can be assembled manually.
