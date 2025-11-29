"""
Render cosmos from JSON to SVG.

Loads a cosmos JSON file and renders it to SVG using the
stored star properties for deterministic rendering.
"""

import argparse
import xml.etree.ElementTree as ET
import numpy as np
from cosmos_io import load_cosmos, validate_cosmos


# Solarized dark background
SOLARIZED_BG = "#002b36"


def render_cosmos_to_svg(
    cosmos,
    filename="cosmic_web.svg",
    width=1920,
    height=1080,
    padding=0.1,
    show_filaments=True,
    show_clusters=False,
):
    """
    Render cosmos from JSON data to SVG file.

    This function uses STORED star properties from the JSON,
    ensuring deterministic rendering (same JSON → same SVG).

    Args:
        cosmos: Cosmos data dict from JSON
        filename: Output SVG filename
        width: SVG width in pixels
        height: SVG height in pixels
        padding: Padding as fraction of total size
        show_filaments: Whether to draw filament lines (invisible by default)
        show_clusters: Whether to mark cluster nodes (invisible by default)
    """
    # Extract data from cosmos
    structure = cosmos["structure"]
    galaxies = cosmos["galaxies"]
    color_palette = cosmos["color_palette"]
    field_size = structure["field_size"]

    # Calculate bounds from field size
    x_min, x_max = -field_size, field_size
    y_min, y_max = -field_size, field_size
    scale_factor = 2 * field_size

    # Create SVG root
    root = ET.Element(
        "svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        xmlns="http://www.w3.org/2000/svg",
    )

    # Background
    ET.SubElement(
        root,
        "rect",
        width=str(width),
        height=str(height),
        fill=SOLARIZED_BG,
    )

    def to_svg_coords(pos):
        """Convert physics coordinates to SVG coordinates."""
        nx = (pos[0] - x_min) / scale_factor
        ny = (pos[1] - y_min) / scale_factor

        # Apply padding
        nx = padding + nx * (1 - 2 * padding)
        ny = padding + ny * (1 - 2 * padding)

        # Convert to screen coordinates (flip Y)
        cx = nx * width
        cy = (1 - ny) * height

        return cx, cy

    # Create main structure group
    structure_group = ET.SubElement(root, "g", id="cosmic-web-structure")

    # === STRUCTURE LAYER: Filaments and Clusters ===

    # Draw filaments (invisible by default)
    if show_filaments:
        filaments_group = ET.SubElement(
            structure_group,
            "g",
            id="filaments",
            **{"class": "filaments", "opacity": "0"},
        )

        for filament in structure["filaments"]:
            filament_id = filament["id"]
            cluster_a = structure["cluster_nodes"][filament["cluster_a"]]
            cluster_b = structure["cluster_nodes"][filament["cluster_b"]]

            x1, y1 = to_svg_coords(cluster_a["position"])
            x2, y2 = to_svg_coords(cluster_b["position"])

            ET.SubElement(
                filaments_group,
                "line",
                id=f"filament-{filament_id}",
                x1=str(x1),
                y1=str(y1),
                x2=str(x2),
                y2=str(y2),
                stroke="#586e75",  # Solarized gray
                **{
                    "stroke-width": "0.5",
                    "stroke-opacity": "0.3",
                    "data-filament": str(filament_id),
                },
            )

    # Draw cluster nodes (invisible by default)
    if show_clusters:
        clusters_group = ET.SubElement(
            structure_group,
            "g",
            id="clusters",
            **{"class": "clusters", "opacity": "0"},
        )

        for cluster in structure["cluster_nodes"]:
            cluster_id = cluster["id"]
            cx, cy = to_svg_coords(cluster["position"])

            ET.SubElement(
                clusters_group,
                "circle",
                id=f"cluster-{cluster_id}",
                cx=str(cx),
                cy=str(cy),
                r="5",
                fill="none",
                stroke="#dc322f",  # Solarized red
                **{
                    "stroke-width": "2",
                    "data-cluster": str(cluster_id),
                },
            )

    # === GALAXIES LAYER: Grouped by filament, then by galaxy ===

    galaxies_group = ET.SubElement(
        structure_group,
        "g",
        id="galaxies",
        **{"class": "galaxies"},
    )

    # Group galaxies by filament
    filament_groups = {}
    for filament in structure["filaments"]:
        filament_id = filament["id"]
        filament_group = ET.SubElement(
            galaxies_group,
            "g",
            id=f"filament-{filament_id}-galaxies",
            **{
                "class": "filament-group",
                "data-filament": str(filament_id),
            },
        )
        filament_groups[filament_id] = filament_group

    # Draw each galaxy using STORED properties from JSON
    for galaxy in galaxies:
        galaxy_id = galaxy["id"]
        filament_id = galaxy["filament_id"]
        center = np.array(galaxy["initial_state"]["center"])

        # Assign color per galaxy (cycle through palette)
        color = color_palette[galaxy_id % len(color_palette)]

        # Create galaxy group
        galaxy_group = ET.SubElement(
            filament_groups[filament_id],
            "g",
            id=f"galaxy-{galaxy_id}",
            **{
                "class": "galaxy",
                "data-galaxy": str(galaxy_id),
                "data-filament": str(filament_id),
            },
        )

        # Add all stars using STORED properties (DETERMINISTIC!)
        for star in galaxy["stars"]:
            star_id = star["id"]

            # Calculate absolute position
            star_pos = center + np.array(star["offset"])
            cx, cy = to_svg_coords(star_pos)

            # Use STORED luminosity and size from JSON
            opacity = star["luminosity"]  # Already in range 0.3-1.0
            radius = star["size"]  # Already in range 1.0-2.0

            ET.SubElement(
                galaxy_group,
                "circle",
                id=f"galaxy-{galaxy_id}-star-{star_id}",
                cx=str(cx),
                cy=str(cy),
                r=str(radius),
                fill=color,
                opacity=str(opacity),
                **{"class": "star"},
            )

    # Write to file
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(filename, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(
        description="Render cosmos from JSON to SVG"
    )
    parser.add_argument(
        "cosmos_json",
        type=str,
        help="Path to cosmos JSON file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output SVG filename (default: {cosmos_name}.svg)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1920,
        help="SVG width in pixels (default: 1920)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1080,
        help="SVG height in pixels (default: 1080)",
    )
    parser.add_argument(
        "--show-filaments",
        action="store_true",
        help="Show filament lines (default: hidden)",
    )
    parser.add_argument(
        "--show-clusters",
        action="store_true",
        help="Show cluster nodes (default: hidden)",
    )

    args = parser.parse_args()

    # Load cosmos
    print(f"Loading cosmos from: {args.cosmos_json}")
    cosmos = load_cosmos(args.cosmos_json)

    # Validate
    is_valid, error_msg = validate_cosmos(cosmos)
    if not is_valid:
        print(f"ERROR: Cosmos validation failed: {error_msg}")
        return 1

    # Determine output path
    if args.output is None:
        cosmos_name = cosmos["metadata"]["name"]
        output_path = f"{cosmos_name}.svg"
    else:
        output_path = args.output

    # Render
    print(f"Rendering cosmos: {cosmos['metadata']['name']}")
    print(f"  Seed: {cosmos['metadata']['seed']}")
    print(f"  Galaxies: {len(cosmos['galaxies'])}")
    total_stars = sum(len(g["stars"]) for g in cosmos["galaxies"])
    print(f"  Total stars: {total_stars}")
    print()

    render_cosmos_to_svg(
        cosmos,
        filename=output_path,
        width=args.width,
        height=args.height,
        show_filaments=args.show_filaments,
        show_clusters=args.show_clusters,
    )

    print(f"Exported: {output_path}")

    return 0


if __name__ == "__main__":
    exit(main())
