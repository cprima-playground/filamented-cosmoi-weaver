"""
SVG rendering for cosmic web visualization.

Exports galaxies and stars to SVG with solarized color scheme.
"""

import xml.etree.ElementTree as ET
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

# Solarized dark background
SOLARIZED_BG = "#002b36"


def export_svg(
    cosmic_web,
    filename="cosmic_web.svg",
    width=1920,
    height=1080,
    padding=0.1,
    show_filaments=True,
    show_clusters=False,
):
    """
    Export cosmic web to SVG file.

    Args:
        cosmic_web: CosmicWeb instance
        filename: Output SVG filename
        width: SVG width in pixels
        height: SVG height in pixels
        padding: Padding as fraction of total size
        show_filaments: Whether to draw filament lines
        show_clusters: Whether to mark cluster nodes
    """
    # Get all star positions
    all_stars, filament_ids = cosmic_web.get_all_star_positions()

    if len(all_stars) == 0:
        print("No stars to export")
        return

    # Calculate bounds
    x_min, x_max = all_stars[:, 0].min(), all_stars[:, 0].max()
    y_min, y_max = all_stars[:, 1].min(), all_stars[:, 1].max()
    dx = x_max - x_min
    dy = y_max - y_min
    scale_factor = max(dx, dy) + 1e-9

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

    # Draw filaments (always present but invisible for structure/scripting)
    if show_filaments:
        filaments_group = ET.SubElement(
            structure_group,
            "g",
            id="filaments",
            **{"class": "filaments", "opacity": "0"},  # Always invisible
        )

        for i, (start, end) in enumerate(cosmic_web.filaments):
            x1, y1 = to_svg_coords(start)
            x2, y2 = to_svg_coords(end)

            ET.SubElement(
                filaments_group,
                "line",
                id=f"filament-{i}",
                x1=str(x1),
                y1=str(y1),
                x2=str(x2),
                y2=str(y2),
                stroke="#586e75",  # Solarized gray
                **{
                    "stroke-width": "0.5",
                    "stroke-opacity": "0.3",
                    "data-filament": str(i),
                },
            )

    # Draw cluster nodes (always present but invisible for structure/scripting)
    if show_clusters:
        clusters_group = ET.SubElement(
            structure_group,
            "g",
            id="clusters",
            **{"class": "clusters", "opacity": "0"},  # Always invisible
        )

        for i, cluster in enumerate(cosmic_web.cluster_nodes):
            cx, cy = to_svg_coords(cluster)

            ET.SubElement(
                clusters_group,
                "circle",
                id=f"cluster-{i}",
                cx=str(cx),
                cy=str(cy),
                r="5",
                fill="none",
                stroke="#dc322f",  # Solarized red
                **{
                    "stroke-width": "2",
                    "data-cluster": str(i),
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
    for filament_id in range(cosmic_web.n_clusters):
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

    # Draw each galaxy as a grouped set of stars
    for galaxy_idx, galaxy in enumerate(cosmic_web.galaxies):
        filament_id = galaxy.filament_id
        # Assign color per galaxy (not per filament) for more variety
        color = SOLARIZED_PALETTE[galaxy_idx % len(SOLARIZED_PALETTE)]

        # Create galaxy group
        galaxy_group = ET.SubElement(
            filament_groups[filament_id],
            "g",
            id=f"galaxy-{galaxy_idx}",
            **{
                "class": "galaxy",
                "data-galaxy": str(galaxy_idx),
                "data-filament": str(filament_id),
            },
        )

        # Add all stars using STORED properties (deterministic!)
        for star_idx, star in enumerate(galaxy.stars):
            # Calculate absolute position
            star_pos = galaxy.center + np.array(star["offset"])
            cx, cy = to_svg_coords(star_pos)

            # Use STORED luminosity and size (not random!)
            opacity = star["luminosity"]  # Already in range 0.3-1.0
            radius = star["size"]  # Already in range 1.0-2.0

            ET.SubElement(
                galaxy_group,
                "circle",
                id=f"galaxy-{galaxy_idx}-star-{star_idx}",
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
    print(f"Exported: {filename}")
