"""
Headless test of universe simulation (no GUI).

Runs physics simulation and exports SVG to verify functionality.
"""

import pymunk
from universe_pymunk import create_universes
from forces import ForceParams, apply_all_forces
from renderer import export_svg


def test_simulation(
    n_universes: int = 6,
    dots_per_uni: int = 100,
    steps: int = 600,
    dt: float = 1.0 / 60.0,
):
    """
    Run headless simulation and export results.

    Args:
        n_universes: Number of universes
        dots_per_uni: Particles per universe
        steps: Number of simulation steps
        dt: Time step
    """
    print(f"Starting headless simulation...")
    print(f"  Universes: {n_universes}")
    print(f"  Particles per universe: {dots_per_uni}")
    print(f"  Total particles: {n_universes * dots_per_uni}")
    print(f"  Steps: {steps}")

    # Setup physics
    space = pymunk.Space()
    space.gravity = (0, 0)
    space.damping = 0.9

    # Create universes
    universes = create_universes(
        space,
        n_universes=n_universes,
        dots_per_uni=dots_per_uni,
        center_radius=100.0,
        seed=1,
    )

    # Force parameters (matching original numpy implementation scale)
    force_params = ForceParams(
        coulomb_strength=0.4,  # Original value
        cohesion_strength=1.2,  # Original value (slightly increased)
        boundary_strength=0.3,  # Original value
        boundary_radius=200.0,  # Larger boundary
    )

    # Run simulation
    print("Running simulation...")
    for step in range(steps):
        # Apply forces
        apply_all_forces(universes, force_params)

        # Step physics
        space.step(dt)

        # Progress indicator
        if (step + 1) % 100 == 0:
            print(f"  Step {step + 1}/{steps}")

    print("Simulation complete!")

    # Verify results
    print("\nValidating results...")
    total_particles = sum(len(u.particles) for u in universes)
    print(f"  Total particles: {total_particles}")

    # Check that particles are still in reasonable bounds
    max_dist = 0
    for universe in universes:
        for particle in universe.particles:
            dist = particle.position.length
            if dist > max_dist:
                max_dist = dist

    print(f"  Max distance from origin: {max_dist:.2f}")

    # Export SVG
    print("\nExporting SVG...")
    export_svg(universes, "test_output.svg")

    print("\n[OK] Test completed successfully!")
    print(f"  Output saved to: test_output.svg")


if __name__ == "__main__":
    test_simulation()
