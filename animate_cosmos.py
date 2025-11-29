"""
Animate cosmos with physics simulation.

Loads cosmos JSON, runs physics simulation, and exports frame sequence
as individual SVG files.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
from cosmos_io import load_cosmos, validate_cosmos
from simulator import initialize_simulation
from output_adapters import get_adapter, get_available_formats, describe_formats
from animation_adapters import AnimationPipeline, get_animation_adapter, list_animation_adapters, AdapterConfig
from projection import Camera3D, compute_perspective_size, compute_depth_fog


# Solarized dark background
SOLARIZED_BG = "#002b36"


def create_frame(cosmos, sim_state, width=1920, height=1080, padding=0.1):
    """
    Create SVG frame element from current 3D simulation state.

    Uses perspective projection to render 3D positions to 2D screen coordinates.

    Args:
        cosmos: Cosmos data dict with 3D positions and camera config
        sim_state: Current simulation state with 3D positions
        width: Frame width in pixels
        height: Frame height in pixels
        padding: Padding as fraction of total size (unused in 3D, kept for compatibility)

    Returns:
        ET.Element: SVG root element
    """
    structure = cosmos["structure"]
    galaxies = cosmos["galaxies"]
    color_palette = cosmos["color_palette"]
    camera_config = cosmos["camera"]
    background_config = cosmos.get("background", {"background_stars": [], "nebula_clouds": []})
    field_size = structure["field_size"]

    # Initialize 3D camera
    aspect_ratio = width / height

    # Get camera position from sim_state if animated, otherwise from cosmos
    if "camera" in sim_state:
        camera_pos = sim_state["camera"]["position"]
        camera_lookat = sim_state["camera"]["look_at"]
    else:
        camera_pos = camera_config["position"]
        camera_lookat = camera_config["look_at"]

    camera = Camera3D(
        position=camera_pos,
        look_at=camera_lookat,
        up=camera_config["up"],
        fov_degrees=camera_config.get("fov_degrees", camera_config.get("fov", 60.0)),
        aspect_ratio=camera_config.get("aspect_ratio", aspect_ratio),
        near=camera_config["near"],
        far=camera_config["far"]
    )

    # Create SVG root
    root = ET.Element(
        "svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        xmlns="http://www.w3.org/2000/svg",
    )

    # Background
    ET.SubElement(root, "rect", width=str(width), height=str(height), fill=SOLARIZED_BG)

    # Main structure group
    structure_group = ET.SubElement(root, "g", id="cosmic-web-structure")

    # Depth fog parameters
    fog_start = field_size * 1.0
    fog_end = field_size * 2.5
    fog_color_rgb = (0, 43, 54)  # Solarized dark background RGB

    # Render background stars (farthest layer)
    background_group = ET.SubElement(structure_group, "g", id="background", **{"class": "background"})
    for bg_star in background_config["background_stars"]:
        pos_3d = np.array(bg_star["position"])
        ndc_x, ndc_y, depth = camera.project_point(pos_3d)

        if not camera.is_visible(ndc_x, ndc_y, depth):
            continue

        # Convert to screen coordinates
        screen_coords = camera.ndc_to_screen(np.array([[ndc_x, ndc_y]]), width, height)
        cx, cy = screen_coords[0]

        # Perspective size and depth fog
        size = compute_perspective_size(bg_star["size"], depth, reference_depth=field_size)
        fog_factor = compute_depth_fog(depth, fog_start, fog_end)
        opacity = bg_star["luminosity"] * (1.0 - fog_factor * 0.8)

        if opacity > 0.05:
            ET.SubElement(
                background_group,
                "circle",
                cx=str(cx),
                cy=str(cy),
                r=str(size),
                fill="#586e75",  # Solarized base01 (dimmer than main stars)
                opacity=str(opacity),
                **{"class": "bg-star"}
            )

    # Collect all galaxies with their depths for sorting
    galaxy_render_data = []

    for i, galaxy_data in enumerate(galaxies):
        galaxy_id = galaxy_data["id"]
        filament_id = galaxy_data["filament_id"]

        # Get CURRENT 3D position from sim_state
        current_pos = np.array(sim_state["galaxies"][i]["position"])
        current_rotation = np.array(sim_state["galaxies"][i]["rotation"])  # Euler angles

        # Calculate galaxy center depth for sorting
        _, _, galaxy_depth = camera.project_point(current_pos)

        galaxy_render_data.append({
            "galaxy_id": galaxy_id,
            "filament_id": filament_id,
            "position": current_pos,
            "rotation": current_rotation,
            "depth": galaxy_depth,
            "data": galaxy_data,
            "index": i
        })

    # Sort galaxies back-to-front (painter's algorithm)
    galaxy_render_data.sort(key=lambda g: g["depth"], reverse=True)

    # Galaxies layer
    galaxies_group = ET.SubElement(structure_group, "g", id="galaxies", **{"class": "galaxies"})

    # Render galaxies in depth-sorted order
    for galaxy_info in galaxy_render_data:
        galaxy_id = galaxy_info["galaxy_id"]
        filament_id = galaxy_info["filament_id"]
        current_pos = galaxy_info["position"]
        current_rotation = galaxy_info["rotation"]
        galaxy_data = galaxy_info["data"]

        # Color per galaxy
        color = color_palette[galaxy_id % len(color_palette)]

        # Create galaxy group
        galaxy_group = ET.SubElement(
            galaxies_group,
            "g",
            id=f"galaxy-{galaxy_id}",
            **{"class": "galaxy", "data-galaxy": str(galaxy_id), "data-filament": str(filament_id)},
        )

        # Build 3D rotation matrix from Euler angles (simplified: only use pitch for now)
        # Full 3D rotation with yaw/pitch/roll can be added later
        pitch = current_rotation[0]
        cos_r = np.cos(pitch)
        sin_r = np.sin(pitch)
        R = np.array([[cos_r, -sin_r, 0], [sin_r, cos_r, 0], [0, 0, 1]])

        # Collect stars with depths for within-galaxy sorting
        stars_with_depth = []

        for star_idx, star in enumerate(galaxy_data["stars"]):
            # Apply 3D rotation to 3D offset
            offset_3d = np.array(star["offset"])
            rotated_offset = R @ offset_3d

            # Add to current galaxy 3D position
            star_pos_3d = current_pos + rotated_offset

            # Project to screen
            ndc_x, ndc_y, depth = camera.project_point(star_pos_3d)

            if not camera.is_visible(ndc_x, ndc_y, depth):
                continue

            stars_with_depth.append((star, star_idx, ndc_x, ndc_y, depth))

        # Sort stars within galaxy by depth (back-to-front)
        stars_with_depth.sort(key=lambda s: s[4], reverse=True)

        # Render stars
        for star, star_idx, ndc_x, ndc_y, depth in stars_with_depth:
            # Convert to screen coordinates
            screen_coords = camera.ndc_to_screen(np.array([[ndc_x, ndc_y]]), width, height)
            cx, cy = screen_coords[0]

            # Perspective size scaling
            size = compute_perspective_size(star["size"], depth, reference_depth=field_size)

            # Depth fog
            fog_factor = compute_depth_fog(depth, fog_start, fog_end)
            opacity = star["luminosity"] * (1.0 - fog_factor * 0.7)

            if opacity > 0.05 and size > 0.1:
                ET.SubElement(
                    galaxy_group,
                    "circle",
                    id=f"galaxy-{galaxy_id}-star-{star_idx}",
                    cx=str(cx),
                    cy=str(cy),
                    r=str(size),
                    fill=color,
                    opacity=str(opacity),
                    **{"class": "star"},
                )

    return root


def main():
    parser = argparse.ArgumentParser(description="Animate cosmos with physics simulation")
    parser.add_argument("cosmos_json", type=str, help="Path to cosmos JSON file")
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Output directory for frames (default: frames/{cosmos_name}/)"
    )
    parser.add_argument("--duration", type=float, default=10.0, help="Animation duration in seconds (default: 10)")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")
    parser.add_argument("--width", type=int, default=1920, help="Frame width in pixels (default: 1920)")
    parser.add_argument("--height", type=int, default=1080, help="Frame height in pixels (default: 1080)")
    parser.add_argument(
        "--mode",
        type=str,
        default="drift+rotation",
        choices=["drift", "rotation", "drift+rotation"],
        help="Animation mode (default: drift+rotation)",
    )
    parser.add_argument(
        "--animation",
        type=str,
        default="physics",
        help="Animation type: physics, orbital, procedural, keyframe, composed (default: physics)",
    )
    parser.add_argument(
        "--adapters",
        type=str,
        action="append",
        help="Animation adapters for composed mode (e.g., --adapters orbital --adapters camera)",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Check for perfect loop support (warns if animation won't loop seamlessly)",
    )
    parser.add_argument(
        "--filament-attraction", type=float, default=10.0, help="Filament attraction strength (default: 10.0)"
    )
    parser.add_argument("--cluster-gravity", type=float, default=5.0, help="Cluster gravity strength (default: 5.0)")
    parser.add_argument(
        "--galaxy-repulsion", type=float, default=50.0, help="Galaxy repulsion strength (default: 50.0)"
    )
    parser.add_argument("--damping", type=float, default=0.98, help="Velocity damping (default: 0.98)")
    parser.add_argument("--angular-damping", type=float, default=0.99, help="Angular damping (default: 0.99)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for rotation initialization")
    parser.add_argument(
        "--pattern",
        type=str,
        default="sine-wave",
        choices=["sine-wave", "spiral", "figure-eight", "lissajous"],
        help="Procedural pattern type (default: sine-wave)",
    )
    parser.add_argument("--amplitude", type=float, default=1.0, help="Pattern amplitude (default: 1.0)")
    parser.add_argument("--frequency", type=float, default=1.0, help="Pattern frequency multiplier (default: 1.0)")
    parser.add_argument(
        "--camera-mode",
        type=str,
        default="orbit",
        choices=["orbit", "zoom", "pan", "follow"],
        help="Camera animation mode (default: orbit)",
    )
    parser.add_argument("--camera-orbit-radius", type=float, default=5.0, help="Camera orbit radius (default: 5.0)")
    parser.add_argument(
        "--zoom-range",
        type=float,
        nargs=2,
        default=[1.0, 1.5],
        help="Zoom range [min, max] (default: 1.0 1.5)",
    )
    parser.add_argument(
        "--format",
        type=str,
        action="append",
        default=None,
        choices=get_available_formats(),
        help="Output format (can be specified multiple times for simultaneous output)",
    )

    args = parser.parse_args()

    # Default to SVG if no formats specified
    if args.format is None:
        args.format = ["svg"]

    # Auto-enable PNG if video is requested (video requires PNG frames)
    if "video" in args.format and "png" not in args.format:
        print("INFO: Video output requires PNG frames - auto-enabling PNG format")
        args.format.append("png")

    # Load cosmos
    print(f"Loading cosmos from: {args.cosmos_json}")
    cosmos = load_cosmos(args.cosmos_json)

    # Validate
    is_valid, error_msg = validate_cosmos(cosmos)
    if not is_valid:
        print(f"ERROR: Cosmos validation failed: {error_msg}")
        return 1

    # Determine output directory
    if args.output is None:
        cosmos_name = cosmos["metadata"]["name"]
        output_dir = os.path.join("frames", cosmos_name)
    else:
        output_dir = args.output

    # Create output directory (clear if exists)
    if os.path.exists(output_dir):
        import shutil
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Print summary
    print(f"\nAnimating cosmos: {cosmos['metadata']['name']}")
    print(f"  Mode: {args.mode}")
    print(f"  Duration: {args.duration} seconds")
    print(f"  FPS: {args.fps}")
    print(f"  Total frames: {int(args.duration * args.fps)}")
    print(f"  Formats: {', '.join(args.format)}")
    print(f"  Output: {output_dir}/")
    print()

    # Initialize simulation
    sim_state = initialize_simulation(cosmos)

    # Create animation pipeline
    pipeline = AnimationPipeline()

    if args.animation == "physics":
        # Use physics adapter (current behavior)
        from animation_adapters import PhysicsAdapter
        physics = PhysicsAdapter()
        pipeline.add_adapter(physics)
    elif args.animation == "composed":
        # Compose multiple adapters
        if args.adapters:
            for adapter_spec in args.adapters:
                # Parse adapter specification (name or name:param=value,...)
                config = AdapterConfig.from_string(adapter_spec)
                adapter = get_animation_adapter(config.name)
                pipeline.add_adapter(adapter, config.params)
        else:
            print("WARNING: No adapters specified for composed mode, using physics")
            from animation_adapters import PhysicsAdapter
            physics = PhysicsAdapter()
            pipeline.add_adapter(physics)
    else:
        # Single adapter by name
        adapter = get_animation_adapter(args.animation)
        pipeline.add_adapter(adapter)

    # Initialize all adapters with parameters
    # Different adapters use different parameters
    pipeline.initialize_all(
        cosmos, sim_state, args.duration, args.fps,
        # Physics adapter params
        filament_attraction=args.filament_attraction,
        cluster_gravity=args.cluster_gravity,
        galaxy_repulsion=args.galaxy_repulsion,
        damping=args.damping,
        angular_damping=args.angular_damping,
        mode=args.mode,
        seed=args.seed,
        # Procedural adapter params
        pattern=args.pattern,
        amplitude=args.amplitude,
        frequency=args.frequency,
        # Camera adapter params
        camera_mode=args.camera_mode,
        orbit_radius=args.camera_orbit_radius,
        zoom_range=tuple(args.zoom_range),
    )

    # Check for perfect loop
    if args.loop:
        if pipeline.check_perfect_loop():
            print("  Loop: Perfect loop (yes)")
            # Show harmonic info if multiple adapters
            harmonic_info = pipeline.get_harmonic_info()
            if harmonic_info and len(harmonic_info["periods"]) > 1:
                print(f"    Harmonic composition:")
                for i, (period, cycles) in enumerate(zip(harmonic_info["periods"], harmonic_info["cycles_per_adapter"])):
                    adapter_name = pipeline.get_adapters()[i].get_name()
                    print(f"      {adapter_name}: {cycles:.1f} cycles (period={period:.2f}s)")
                if harmonic_info["lcm_period"] != args.duration:
                    print(f"      Note: Full harmonic cycle = {harmonic_info['lcm_period']:.2f}s")
        else:
            print("  Loop: May not loop seamlessly (physics doesn't support perfect loops)")

    # Time stepping
    total_frames = int(args.duration * args.fps)
    dt = 1.0 / args.fps

    # Get adapters for requested formats
    adapters = []
    for fmt in args.format:
        try:
            adapter = get_adapter(fmt)
            adapters.append(adapter)
        except (ImportError, OSError) as e:
            print(f"WARNING: {fmt} format unavailable: {e}")
            if fmt == "video":
                print("  Video output will be skipped")
            elif fmt == "png":
                print("  PNG output will be skipped")
                # If PNG is unavailable and video was requested, remove video too
                if "video" in args.format:
                    print("  Video output also disabled (requires PNG frames)")
                    args.format = [f for f in args.format if f != "video"]

    # Animation loop
    for frame_idx in range(total_frames):
        # Update animation state via pipeline
        pipeline.update_all(cosmos, sim_state, dt, frame_idx, total_frames)

        # Create frame element once
        frame_root = create_frame(cosmos, sim_state, width=args.width, height=args.height)

        # Write in all requested formats
        for adapter in adapters:
            ext = adapter.get_extension()
            frame_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.{ext}")
            adapter.render_frame(frame_root, frame_path, args.width, args.height)

        # Progress update
        if (frame_idx + 1) % args.fps == 0 or frame_idx == 0:
            elapsed = (frame_idx + 1) / args.fps
            print(f"Rendered frame {frame_idx + 1}/{total_frames} ({elapsed:.1f}s)")

    print(f"\nAnimation complete!")
    print(f"  {total_frames} frames exported to: {output_dir}/")
    for adapter in adapters:
        ext = adapter.get_extension()
        if ext != "mp4":  # Don't list frame files for video adapter
            print(f"  frame_0000.{ext} through frame_{total_frames-1:04d}.{ext}")

    # Write metadata and visualization files
    print("")
    from render_metadata import write_render_metadata

    write_render_metadata(
        cosmos=cosmos,
        output_dir=output_dir,
        command_args=sys.argv,
        duration=args.duration,
        fps=args.fps,
        total_frames=total_frames,
        animation_mode=args.animation,
        adapters_info=args.adapters if args.adapters else [],
        loop_enabled=args.loop,
    )

    # Post-processing step (e.g., video generation)
    print("")
    for adapter in adapters:
        adapter.finalize(output_dir, args.fps)

    return 0


if __name__ == "__main__":
    exit(main())
