"""
Main entry point for universe map visualization.

Supports both interactive (Pygame) and headless (SVG export only) modes.
"""

import argparse
import sys


def run_interactive(n_universes=6, dots_per_uni=100, seed=1):
    """Run interactive simulation with Pygame GUI."""
    try:
        from interactive_sim import InteractiveSimulation

        print("Starting interactive mode...")
        sim = InteractiveSimulation(
            n_universes=n_universes,
            dots_per_uni=dots_per_uni,
            width=800,
            height=800,
            seed=seed,
        )
        sim.run()
    except Exception as e:
        print(f"Error running interactive mode: {e}")
        print("\nNote: Interactive mode requires a display.")
        print("Use --headless mode if running without a display.")
        sys.exit(1)


def run_headless(n_universes=6, dots_per_uni=100, steps=600, seed=1, output="output.svg"):
    """Run headless simulation and export SVG."""
    import pymunk
    from universe_pymunk import create_universes
    from forces import ForceParams, apply_all_forces
    from renderer import export_svg

    print(f"Running headless simulation...")
    print(f"  Universes: {n_universes}, Particles/universe: {dots_per_uni}")
    print(f"  Steps: {steps}, Output: {output}")

    # Setup
    space = pymunk.Space()
    space.gravity = (0, 0)
    space.damping = 0.9

    universes = create_universes(
        space,
        n_universes=n_universes,
        dots_per_uni=dots_per_uni,
        center_radius=100.0,
        seed=seed,
    )

    force_params = ForceParams(
        coulomb_strength=0.4,
        cohesion_strength=1.2,
        boundary_strength=0.3,
        boundary_radius=200.0,
    )

    # Simulate
    for step in range(steps):
        apply_all_forces(universes, force_params)
        space.step(1.0 / 60.0)

        if (step + 1) % 100 == 0:
            print(f"  Progress: {step + 1}/{steps}")

    # Export
    export_svg(universes, output)
    print(f"\nDone! Saved to: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="Interactive universe map with Pymunk physics engine"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless mode (no GUI, SVG export only)",
    )
    parser.add_argument(
        "-n",
        "--universes",
        type=int,
        default=6,
        help="Number of universes (default: 6)",
    )
    parser.add_argument(
        "-p",
        "--particles",
        type=int,
        default=100,
        help="Particles per universe (default: 100)",
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=600,
        help="Simulation steps for headless mode (default: 600)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="output.svg",
        help="Output filename for headless mode (default: output.svg)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducibility (default: 1)",
    )

    args = parser.parse_args()

    if args.headless:
        run_headless(
            n_universes=args.universes,
            dots_per_uni=args.particles,
            steps=args.steps,
            seed=args.seed,
            output=args.output,
        )
    else:
        run_interactive(
            n_universes=args.universes,
            dots_per_uni=args.particles,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
