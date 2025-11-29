"""
Cosmos generator for creating complete 3D cosmic web structure.

Generates cosmos data with all persistent properties and exports to JSON format.
Includes 3D positions, camera configuration, and background space-filling elements.
"""

from datetime import datetime
from cosmic_web import CosmicWeb
from space_filling import generate_layered_background
import numpy as np


# Solarized accent colors (excluding red and orange)
SOLARIZED_PALETTE = [
    "#268BD2",  # blue
    "#2AA198",  # cyan
    "#859900",  # green
    "#B58900",  # yellow
    "#6C71C4",  # violet
    "#D33682",  # magenta
]


def generate_cosmos(
    name,
    seed,
    n_clusters=3,
    n_galaxies=12,
    stars_per_galaxy=300,
    field_size=10.0,
    filament_mode='knn',
    filament_k=2,
    along_filament_mode='stratified',
    perpendicular_mode='uniform_radial',
    filament_thickness=0.5,
):
    """
    Generate complete cosmos structure with all persistent properties.

    Args:
        name: Name for this cosmos (e.g., 'nebula-42')
        seed: Random seed for deterministic generation
        n_clusters: Number of cluster nodes (default: 3)
        n_galaxies: Number of galaxies (default: 12)
        stars_per_galaxy: Stars per galaxy (default: 300)
        field_size: Size of cosmic field (default: 10.0)
        filament_mode: 'loop' or 'knn' (default: 'knn')
        filament_k: k-nearest neighbors (default: 2)
        along_filament_mode: 'uniform' or 'stratified' (default: 'stratified')
        perpendicular_mode: 'gaussian' or 'uniform_radial' (default: 'uniform_radial')
        filament_thickness: Perpendicular offset range (default: 0.5)

    Returns:
        dict: Cosmos data structure matching cosmos_schema.json
    """
    # Generate cosmic web using existing CosmicWeb class
    cosmic_web = CosmicWeb(
        n_clusters=n_clusters,
        n_galaxies=n_galaxies,
        stars_per_galaxy=stars_per_galaxy,
        field_size=field_size,
        seed=seed,
        filament_mode=filament_mode,
        filament_k=filament_k,
        along_filament_mode=along_filament_mode,
        perpendicular_mode=perpendicular_mode,
        filament_thickness=filament_thickness,
    )

    # Build metadata
    metadata = {
        "name": name,
        "version": "1.0",
        "generated": datetime.utcnow().isoformat() + "Z",
        "seed": seed,
        "generator": "cosmic_web v0.3.0",
    }

    # Build structure (immutable)
    cluster_nodes = [
        {"id": i, "position": cluster.tolist()}
        for i, cluster in enumerate(cosmic_web.cluster_nodes)
    ]

    # Build filaments from cosmic_web (map positions back to cluster indices)
    filaments = []
    for filament_id, (start_pos, end_pos) in enumerate(cosmic_web.filaments):
        # Find cluster indices for this filament's endpoints
        cluster_a = None
        cluster_b = None

        for i, cluster_pos in enumerate(cosmic_web.cluster_nodes):
            if np.allclose(cluster_pos, start_pos, atol=1e-6):
                cluster_a = i
            if np.allclose(cluster_pos, end_pos, atol=1e-6):
                cluster_b = i

        if cluster_a is not None and cluster_b is not None:
            filaments.append({
                "id": filament_id,
                "cluster_a": cluster_a,
                "cluster_b": cluster_b
            })

    structure = {
        "field_size": field_size,
        "cluster_nodes": cluster_nodes,
        "filaments": filaments,
    }

    # Build galaxies with persistent star properties
    galaxies = []
    for galaxy_idx, galaxy in enumerate(cosmic_web.galaxies):
        # Build star data (all properties persistent!)
        stars_data = []
        for star_idx, star in enumerate(galaxy.stars):
            stars_data.append(
                {
                    "id": star_idx,
                    "offset": star["offset"],  # Already a list from star_factory
                    "luminosity": star["luminosity"],
                    "size": star["size"],
                }
            )

        galaxy_data = {
            "id": galaxy_idx,
            "filament_id": galaxy.filament_id,
            "initial_state": {
                "center": galaxy.center.tolist(),
                "velocity": galaxy.velocity.tolist(),
                "rotation": galaxy.rotation.tolist(),  # Euler angles [pitch, yaw, roll]
                "angular_velocity": 0.0,  # Start with no rotation
            },
            "properties": {
                "mass": galaxy.mass,
                "semi_major": galaxy.semi_major,
                "semi_minor": galaxy.semi_minor,
                "orientation": float(galaxy.rotation[0]),  # Ellipse orientation (pitch)
            },
            "stars": stars_data,
        }

        galaxies.append(galaxy_data)

    # Setup default 3D camera
    # Position camera at a good viewing distance from origin
    camera_distance = field_size * 1.5
    camera = {
        "position": [0.0, 0.0, camera_distance],
        "look_at": [0.0, 0.0, 0.0],
        "up": [0.0, 1.0, 0.0],
        "fov_degrees": 60.0,  # Changed from "fov" to match Camera3D constructor
        "aspect_ratio": 16.0 / 9.0,  # Standard HD aspect ratio
        "near": 0.1,
        "far": field_size * 3.0,
    }

    # Generate background stars and nebula clouds
    background = generate_layered_background(
        volume_size=field_size * 2.0,
        n_star_layers=3,
        stars_per_layer=150,
        n_clouds=10,
        seed=seed + 10000,  # Offset seed to avoid correlation with galaxy generation
    )

    # Assemble complete 3D cosmos
    cosmos = {
        "metadata": metadata,
        "structure": structure,
        "galaxies": galaxies,
        "color_palette": SOLARIZED_PALETTE,
        "camera": camera,
        "background": background,
    }

    return cosmos


def cosmos_to_summary(cosmos):
    """
    Generate human-readable summary of cosmos.

    Args:
        cosmos: Cosmos data dict

    Returns:
        str: Multi-line summary
    """
    metadata = cosmos["metadata"]
    structure = cosmos["structure"]
    galaxies = cosmos["galaxies"]

    total_stars = sum(len(g["stars"]) for g in galaxies)

    lines = [
        f"Cosmos: {metadata['name']}",
        f"  Version: {metadata['version']}",
        f"  Generated: {metadata['generated']}",
        f"  Seed: {metadata['seed']}",
        "",
        f"Structure:",
        f"  Cluster nodes: {len(structure['cluster_nodes'])}",
        f"  Filaments: {len(structure['filaments'])}",
        f"  Field size: {structure['field_size']}",
        "",
        f"Galaxies: {len(galaxies)}",
        f"  Total stars: {total_stars}",
        f"  Stars per galaxy: {total_stars // len(galaxies) if galaxies else 0}",
        "",
        "Cluster positions:",
    ]

    for cluster in structure["cluster_nodes"]:
        x, y, z = cluster["position"]
        lines.append(f"  Cluster {cluster['id']}: ({x:.2f}, {y:.2f}, {z:.2f})")

    lines.append("")
    lines.append("Camera:")
    if "camera" in cosmos:
        cam = cosmos["camera"]
        lines.append(f"  Position: {cam['position']}")
        lines.append(f"  Look at: {cam['look_at']}")
        lines.append(f"  FOV: {cam.get('fov_degrees', cam.get('fov', 60))}°")
        lines.append(f"  Aspect ratio: {cam.get('aspect_ratio', 16/9):.2f}")

    lines.append("")
    lines.append("Background:")
    if "background" in cosmos:
        bg = cosmos["background"]
        lines.append(f"  Background stars: {len(bg['background_stars'])}")
        lines.append(f"  Nebula clouds: {len(bg['nebula_clouds'])}")

    lines.append("")
    lines.append("Galaxy distribution:")
    for filament_id in range(len(structure["filaments"])):
        galaxies_on_filament = [g for g in galaxies if g["filament_id"] == filament_id]
        lines.append(f"  Filament {filament_id}: {len(galaxies_on_filament)} galaxies")

    # Add distribution quality metrics
    lines.append("")
    lines.append("Distribution Quality Metrics:")
    if "camera" in cosmos:
        try:
            from projection import (
                Camera3D,
                compute_viewport_coverage,
                detect_empty_regions,
                compute_clustering_metric,
                compute_depth_distribution,
            )

            # Reconstruct camera
            camera = Camera3D.from_cosmos_json(cosmos["camera"])

            # Extract galaxy positions
            galaxy_positions = [g["initial_state"]["center"] for g in galaxies]

            # Compute metrics
            coverage = compute_viewport_coverage(galaxy_positions, camera)
            empty = detect_empty_regions(galaxy_positions, camera)
            clustering = compute_clustering_metric(galaxy_positions, camera, 1920, 1080)
            depth = compute_depth_distribution(galaxy_positions, camera)

            # Display results with target indicators
            lines.append(f"  Viewport Coverage Score: {coverage['score']:.3f} (target: >0.70)")
            if coverage['score'] >= 0.70:
                lines.append(f"    [PASS] Good uniform distribution")
            else:
                lines.append(f"    [FAIL] Poor uniformity - consider improving placement")

            lines.append(f"  Largest Empty Region: {empty['largest_empty_pct']:.1f}% (target: <25%)")
            if empty['largest_empty_pct'] < 25:
                lines.append(f"    [PASS] No large blank areas")
            else:
                lines.append(f"    [FAIL] Large empty areas detected")

            lines.append(f"  Clustering Index (NNI): {clustering['nni']:.3f} (target: 0.90-1.30)")
            if 0.90 <= clustering['nni'] <= 1.30:
                lines.append(f"    [PASS] Good spacing, minimal clustering")
            elif clustering['nni'] < 0.90:
                lines.append(f"    [FAIL] Galaxies clustering together")
            else:
                lines.append(f"    [WARN] Galaxies too dispersed")

            lines.append(f"  Depth Utilization: {depth['utilization']:.3f} (target: >0.60)")
            if depth['utilization'] >= 0.60:
                lines.append(f"    [PASS] Good use of 3D depth")
            else:
                lines.append(f"    [FAIL] Limited depth range - scene looks flat")

        except Exception as e:
            lines.append(f"  (Metrics unavailable: {e})")
    else:
        lines.append("  (No camera defined - metrics unavailable)")

    return "\n".join(lines)
