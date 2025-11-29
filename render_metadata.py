"""
Generate metadata and visualization files for rendered animations.

Creates observability artifacts in the frames directory:
- !README.md: Render command, cosmos info, and metrics
- !filaments.svg: Filament topology visualization
- !clusters.svg: Cluster position visualization
"""

import sys
import xml.etree.ElementTree as ET
from datetime import datetime
import numpy as np


def generate_readme(cosmos, output_dir, command_args, duration, fps, total_frames, animation_mode, adapters_info, loop_enabled):
    """
    Generate !README.md with render metadata.

    Args:
        cosmos: Cosmos data dict
        output_dir: Output directory path
        command_args: sys.argv command line arguments
        duration: Animation duration in seconds
        fps: Frames per second
        total_frames: Total number of frames
        animation_mode: Animation mode (e.g., 'composed', 'physics')
        adapters_info: List of adapter configuration strings
        loop_enabled: Whether loop mode is enabled
    """
    lines = []

    # Header
    lines.append("# Animation Render Metadata\n")
    lines.append(f"Generated: {datetime.utcnow().isoformat()}Z\n")
    lines.append("---\n")

    # Command
    lines.append("## Render Command\n")
    lines.append("```bash")
    lines.append(" ".join(command_args))
    lines.append("```\n")

    # Animation Parameters
    lines.append("## Animation Parameters\n")
    lines.append(f"- **Mode**: {animation_mode}")
    lines.append(f"- **Duration**: {duration:.2f} seconds")
    lines.append(f"- **FPS**: {fps}")
    lines.append(f"- **Total Frames**: {total_frames}")
    lines.append(f"- **Loop**: {'Yes (perfect harmonic loop)' if loop_enabled else 'No'}")

    if adapters_info:
        lines.append(f"- **Adapters**:")
        for adapter_str in adapters_info:
            lines.append(f"  - `{adapter_str}`")
    lines.append("")

    # Cosmos Metadata
    metadata = cosmos.get("metadata", {})
    lines.append("## Cosmos Metadata\n")
    lines.append(f"- **Name**: {metadata.get('name', 'unknown')}")
    lines.append(f"- **Seed**: {metadata.get('seed', 'N/A')}")
    lines.append(f"- **Generator**: {metadata.get('generator', 'N/A')}")
    lines.append(f"- **Generated**: {metadata.get('generated', 'N/A')}")
    lines.append("")

    # Structure
    structure = cosmos.get("structure", {})
    galaxies = cosmos.get("galaxies", [])

    lines.append("## Geometry\n")
    lines.append(f"- **Field Size**: {structure.get('field_size', 10.0)}")
    lines.append(f"- **Cluster Nodes**: {len(structure.get('cluster_nodes', []))}")
    lines.append(f"- **Filaments**: {len(structure.get('filaments', []))}")
    lines.append(f"- **Galaxies**: {len(galaxies)}")

    total_stars = sum(len(g.get("stars", [])) for g in galaxies)
    lines.append(f"- **Total Stars**: {total_stars}")
    if galaxies:
        lines.append(f"- **Stars per Galaxy**: {total_stars // len(galaxies)}")
    lines.append("")

    # Cluster Positions
    lines.append("### Cluster Positions\n")
    for cluster in structure.get("cluster_nodes", []):
        x, y, z = cluster["position"]
        lines.append(f"- **Cluster {cluster['id']}**: ({x:.2f}, {y:.2f}, {z:.2f})")
    lines.append("")

    # Filament Topology
    lines.append("### Filament Topology\n")
    for filament in structure.get("filaments", []):
        lines.append(f"- **Filament {filament['id']}**: Cluster {filament['cluster_a']} ↔ Cluster {filament['cluster_b']}")
    lines.append("")

    # Galaxy Distribution
    lines.append("### Galaxy Distribution\n")
    filament_counts = {}
    for galaxy in galaxies:
        fid = galaxy.get("filament_id", 0)
        filament_counts[fid] = filament_counts.get(fid, 0) + 1

    for fid in sorted(filament_counts.keys()):
        lines.append(f"- **Filament {fid}**: {filament_counts[fid]} galaxies")
    lines.append("")

    # Distribution Metrics (if available)
    if "camera" in cosmos:
        lines.append("## Distribution Quality Metrics\n")
        try:
            from projection import (
                Camera3D,
                compute_viewport_coverage,
                detect_empty_regions,
                compute_clustering_metric,
                compute_depth_distribution,
            )

            camera = Camera3D.from_cosmos_json(cosmos["camera"])
            galaxy_positions = [g["initial_state"]["center"] for g in galaxies]

            coverage = compute_viewport_coverage(galaxy_positions, camera)
            empty = detect_empty_regions(galaxy_positions, camera)
            clustering = compute_clustering_metric(galaxy_positions, camera, 1920, 1080)
            depth = compute_depth_distribution(galaxy_positions, camera)

            lines.append(f"- **Viewport Coverage Score**: {coverage['score']:.3f} (target: >0.70)")
            lines.append(f"- **Largest Empty Region**: {empty['largest_empty_pct']:.1f}% (target: <25%)")
            lines.append(f"- **Clustering Index (NNI)**: {clustering['nni']:.3f} (target: 0.90-1.30)")
            lines.append(f"- **Depth Utilization**: {depth['utilization']:.3f} (target: >0.60)")
            lines.append("")
        except Exception as e:
            lines.append(f"_(Metrics unavailable: {e})_\n")

    # Camera Configuration
    if "camera" in cosmos:
        cam = cosmos["camera"]
        lines.append("## Camera Configuration\n")
        lines.append(f"- **Position**: {cam['position']}")
        lines.append(f"- **Look At**: {cam['look_at']}")
        lines.append(f"- **Up**: {cam['up']}")
        lines.append(f"- **FOV**: {cam.get('fov_degrees', cam.get('fov', 60))}°")
        lines.append(f"- **Aspect Ratio**: {cam.get('aspect_ratio', 16/9):.2f}")
        lines.append(f"- **Near Plane**: {cam['near']}")
        lines.append(f"- **Far Plane**: {cam['far']}")
        lines.append("")

    # Write file
    readme_path = f"{output_dir}/!README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))

    return readme_path


def generate_filaments_svg(cosmos, output_dir, width=800, height=800):
    """
    Generate !filaments.svg showing filament topology.

    Creates a 2D top-down view (X-Z plane) of filaments and clusters.

    Args:
        cosmos: Cosmos data dict
        output_dir: Output directory path
        width: SVG width
        height: SVG height

    Returns:
        Path to generated SVG file
    """
    structure = cosmos.get("structure", {})
    cluster_nodes = structure.get("cluster_nodes", [])
    filaments = structure.get("filaments", [])
    field_size = structure.get("field_size", 10.0)

    # Create SVG root
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        width=str(width),
        height=str(height),
    )

    # Background
    bg = ET.SubElement(svg, "rect", width=str(width), height=str(height), fill="#002B36")

    # Title
    title = ET.SubElement(svg, "text", x="10", y="30", fill="#93A1A1",
                          style="font-family: monospace; font-size: 20px;")
    title.text = f"Filament Topology ({len(filaments)} filaments)"

    # Subtitle
    subtitle = ET.SubElement(svg, "text", x="10", y="55", fill="#586E75",
                            style="font-family: monospace; font-size: 14px;")
    subtitle.text = f"Top-down view (X-Z plane) • Field size: {field_size}"

    # Helper function to project 3D to 2D (top-down view)
    margin = 80
    scale = (min(width, height) - 2 * margin) / (2 * field_size)

    def project_point(pos):
        """Project [x, y, z] to 2D screen coords (X-Z plane)."""
        x, y, z = pos
        screen_x = width / 2 + x * scale
        screen_y = height / 2 + z * scale  # Z becomes vertical
        return screen_x, screen_y

    # Draw filaments (lines)
    filament_group = ET.SubElement(svg, "g", id="filaments")

    for filament in filaments:
        cluster_a = cluster_nodes[filament["cluster_a"]]
        cluster_b = cluster_nodes[filament["cluster_b"]]

        x1, y1 = project_point(cluster_a["position"])
        x2, y2 = project_point(cluster_b["position"])

        # Draw line
        ET.SubElement(
            filament_group,
            "line",
            x1=f"{x1:.2f}",
            y1=f"{y1:.2f}",
            x2=f"{x2:.2f}",
            y2=f"{y2:.2f}",
            stroke="#268BD2",
            **{"stroke-width": "2", "stroke-opacity": "0.6"}
        )

        # Label at midpoint
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        label = ET.SubElement(
            filament_group,
            "text",
            x=f"{mid_x:.2f}",
            y=f"{mid_y:.2f}",
            fill="#586E75",
            style="font-family: monospace; font-size: 10px;",
            **{"text-anchor": "middle"}
        )
        label.text = f"F{filament['id']}"

    # Draw clusters (circles)
    cluster_group = ET.SubElement(svg, "g", id="clusters")

    for cluster in cluster_nodes:
        cx, cy = project_point(cluster["position"])

        # Circle
        ET.SubElement(
            cluster_group,
            "circle",
            cx=f"{cx:.2f}",
            cy=f"{cy:.2f}",
            r="8",
            fill="#DC322F",
            stroke="#FDF6E3",
            **{"stroke-width": "2"}
        )

        # Label
        label = ET.SubElement(
            cluster_group,
            "text",
            x=f"{cx:.2f}",
            y=f"{cy - 15:.2f}",
            fill="#FDF6E3",
            style="font-family: monospace; font-size: 12px; font-weight: bold;",
            **{"text-anchor": "middle"}
        )
        label.text = f"C{cluster['id']}"

    # Axes labels
    axes_group = ET.SubElement(svg, "g", id="axes")

    # X-axis label
    x_label = ET.SubElement(
        axes_group, "text",
        x=f"{width - 20}", y=f"{height / 2 + 20}",
        fill="#586E75",
        style="font-family: monospace; font-size: 12px;",
        **{"text-anchor": "end"}
    )
    x_label.text = "+X"

    # Z-axis label
    z_label = ET.SubElement(
        axes_group, "text",
        x=f"{width / 2 + 10}", y="85",
        fill="#586E75",
        style="font-family: monospace; font-size: 12px;"
    )
    z_label.text = "+Z"

    # Write SVG
    svg_path = f"{output_dir}/!filaments.svg"
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)

    return svg_path


def generate_clusters_svg(cosmos, output_dir, width=800, height=800):
    """
    Generate !clusters.svg showing cluster positions.

    Creates a 2D projection from camera viewpoint.

    Args:
        cosmos: Cosmos data dict
        output_dir: Output directory path
        width: SVG width
        height: SVG height

    Returns:
        Path to generated SVG file
    """
    structure = cosmos.get("structure", {})
    cluster_nodes = structure.get("cluster_nodes", [])
    field_size = structure.get("field_size", 10.0)

    # Create SVG root
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        width=str(width),
        height=str(height),
    )

    # Background
    bg = ET.SubElement(svg, "rect", width=str(width), height=str(height), fill="#002B36")

    # Title
    title = ET.SubElement(svg, "text", x="10", y="30", fill="#93A1A1",
                          style="font-family: monospace; font-size: 20px;")
    title.text = f"Cluster Positions ({len(cluster_nodes)} clusters)"

    # Subtitle
    subtitle = ET.SubElement(svg, "text", x="10", y="55", fill="#586E75",
                            style="font-family: monospace; font-size: 14px;")
    subtitle.text = f"Camera perspective view • Field size: {field_size}"

    # Project using camera if available
    if "camera" in cosmos:
        try:
            from projection import Camera3D

            camera = Camera3D.from_cosmos_json(cosmos["camera"])

            # Project clusters
            cluster_group = ET.SubElement(svg, "g", id="clusters")

            for cluster in cluster_nodes:
                pos = np.array(cluster["position"])
                ndc_x, ndc_y, depth = camera.project_point(pos)

                if not camera.is_visible(ndc_x, ndc_y, depth):
                    continue

                # Convert NDC to screen coordinates
                screen_x = (ndc_x + 1.0) * 0.5 * width
                screen_y = (1.0 - ndc_y) * 0.5 * height

                # Size based on depth (closer = larger)
                radius = 100.0 / (depth + 1.0)
                radius = max(5, min(radius, 30))

                # Circle
                ET.SubElement(
                    cluster_group,
                    "circle",
                    cx=f"{screen_x:.2f}",
                    cy=f"{screen_y:.2f}",
                    r=f"{radius:.2f}",
                    fill="#DC322F",
                    stroke="#FDF6E3",
                    **{"stroke-width": "2", "fill-opacity": "0.8"}
                )

                # Label
                label = ET.SubElement(
                    cluster_group,
                    "text",
                    x=f"{screen_x:.2f}",
                    y=f"{screen_y + radius + 15:.2f}",
                    fill="#FDF6E3",
                    style="font-family: monospace; font-size: 12px; font-weight: bold;",
                    **{"text-anchor": "middle"}
                )
                label.text = f"C{cluster['id']}"

                # Position label
                x, y, z = pos
                pos_label = ET.SubElement(
                    cluster_group,
                    "text",
                    x=f"{screen_x:.2f}",
                    y=f"{screen_y + radius + 30:.2f}",
                    fill="#586E75",
                    style="font-family: monospace; font-size: 10px;",
                    **{"text-anchor": "middle"}
                )
                pos_label.text = f"({x:.1f}, {y:.1f}, {z:.1f})"

        except Exception as e:
            # Fallback to top-down view
            error_text = ET.SubElement(svg, "text", x="10", y="80", fill="#DC322F",
                                      style="font-family: monospace; font-size: 12px;")
            error_text.text = f"Camera projection failed: {e}"

    # Write SVG
    svg_path = f"{output_dir}/!clusters.svg"
    tree = ET.ElementTree(svg)
    ET.indent(tree, space="  ")
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)

    return svg_path


def write_render_metadata(cosmos, output_dir, **kwargs):
    """
    Write all metadata files for a render.

    Args:
        cosmos: Cosmos data dict
        output_dir: Output directory path
        **kwargs: Additional parameters for README (command_args, duration, fps, etc.)

    Returns:
        List of generated file paths
    """
    generated = []

    # Generate !README.md
    readme_path = generate_readme(cosmos, output_dir, **kwargs)
    generated.append(readme_path)
    print(f"Generated metadata: {readme_path}")

    # Generate !filaments.svg
    filaments_path = generate_filaments_svg(cosmos, output_dir)
    generated.append(filaments_path)
    print(f"Generated visualization: {filaments_path}")

    # Generate !clusters.svg
    clusters_path = generate_clusters_svg(cosmos, output_dir)
    generated.append(clusters_path)
    print(f"Generated visualization: {clusters_path}")

    return generated
