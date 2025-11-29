"""
Generate cosmic web data and persist to JSON.

Creates a complete cosmos structure with all persistent properties
and saves it to a JSON file for later consumption.
"""

import argparse
import os
from cosmos_generator import generate_cosmos, cosmos_to_summary
from cosmos_io import save_cosmos, validate_cosmos


def main():
    parser = argparse.ArgumentParser(
        description="Generate cosmic web data and save to JSON"
    )
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="Name for this cosmos (e.g., 'nebula-42')",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: cosmos/{name}.json)",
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
        "--clusters",
        type=int,
        default=3,
        help="Number of cluster nodes (default: 3)",
    )
    parser.add_argument(
        "--field-size",
        type=float,
        default=10.0,
        help="Size of the cosmic field (default: 10.0)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress output (only show errors)",
    )

    args = parser.parse_args()

    # Determine output path
    if args.output is None:
        # Create cosmos directory if it doesn't exist
        os.makedirs("cosmos", exist_ok=True)
        output_path = os.path.join("cosmos", f"{args.name}.json")
    else:
        output_path = args.output
        # Create parent directory if needed
        parent_dir = os.path.dirname(output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)

    if not args.quiet:
        print(f"Generating cosmos: {args.name}")
        print(f"  Seed: {args.seed}")
        print(f"  Clusters: {args.clusters}")
        print(f"  Galaxies: {args.galaxies}")
        print(f"  Stars per galaxy: {args.stars}")
        print(f"  Total stars: {args.galaxies * args.stars}")
        print(f"  Field size: {args.field_size}")
        print()

    # Generate cosmos
    cosmos = generate_cosmos(
        name=args.name,
        seed=args.seed,
        n_clusters=args.clusters,
        n_galaxies=args.galaxies,
        stars_per_galaxy=args.stars,
        field_size=args.field_size,
    )

    # Validate
    is_valid, error_msg = validate_cosmos(cosmos)
    if not is_valid:
        print(f"ERROR: Generated cosmos failed validation: {error_msg}")
        return 1

    # Save to JSON
    save_cosmos(cosmos, output_path)

    if not args.quiet:
        print(f"Saved to: {output_path}")
        print()
        print(cosmos_to_summary(cosmos))

    return 0


if __name__ == "__main__":
    exit(main())
