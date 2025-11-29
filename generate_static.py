"""
Generate static cosmic web visualization.

Creates a beautiful SVG image of 12 galaxies arranged along
cosmic filaments connecting 3 cluster nodes.
"""

import argparse
from cosmic_web import CosmicWeb
from svg_renderer import export_svg


def main():
    parser = argparse.ArgumentParser(
        description="Generate static cosmic web visualization"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="cosmic_web.svg",
        help="Output SVG filename (default: cosmic_web.svg)",
    )
    parser.add_argument(
        "-g",
        "--galaxies",
        type=int,
        default=12,
        help="Number of galaxies (default: 12)",
    )
    parser.add_argument(
        "-s",
        "--stars",
        type=int,
        default=300,
        help="Stars per galaxy (default: 300)",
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
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--show-filaments",
        action="store_true",
        help="Draw filament lines (default: True)",
    )
    parser.add_argument(
        "--show-clusters",
        action="store_true",
        help="Mark cluster nodes",
    )

    args = parser.parse_args()

    print("Generating cosmic web...")
    print(f"  Galaxies: {args.galaxies}")
    print(f"  Stars per galaxy: {args.stars}")
    print(f"  Total stars: {args.galaxies * args.stars}")
    print(f"  Seed: {args.seed}")

    # Create cosmic web
    cosmic_web = CosmicWeb(
        n_clusters=3,
        n_galaxies=args.galaxies,
        stars_per_galaxy=args.stars,
        field_size=10.0,
        seed=args.seed,
    )

    print(f"\n{cosmic_web}")
    print(f"\nCluster nodes:")
    for i, cluster in enumerate(cosmic_web.cluster_nodes):
        print(f"  Cluster {i}: ({cluster[0]:.2f}, {cluster[1]:.2f})")

    print(f"\nFilaments:")
    for i, (start, end) in enumerate(cosmic_web.filaments):
        print(f"  Filament {i}: connects clusters {i} and {(i+1) % 3}")

    print(f"\nGalaxies:")
    for i, galaxy in enumerate(cosmic_web.galaxies):
        print(f"  Galaxy {i}: filament {galaxy.filament_id}, {len(galaxy.stars)} stars")

    # Export to SVG
    print(f"\nExporting to {args.output}...")
    export_svg(
        cosmic_web,
        filename=args.output,
        width=args.width,
        height=args.height,
        show_filaments=args.show_filaments or True,  # Default to showing filaments
        show_clusters=args.show_clusters,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
