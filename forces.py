"""
Force implementations for universe simulation.

Provides force calculation functions compatible with Pymunk.
"""

import pymunk
from typing import List
from universe_pymunk import UniverseCluster


class ForceParams:
    """Container for force parameters."""

    def __init__(
        self,
        coulomb_strength: float = 500.0,
        cohesion_strength: float = 100.0,
        boundary_strength: float = 300.0,
        boundary_radius: float = 150.0,
    ):
        self.coulomb_strength = coulomb_strength
        self.cohesion_strength = cohesion_strength
        self.boundary_strength = boundary_strength
        self.boundary_radius = boundary_radius


def apply_coulomb_repulsion(
    universes: List[UniverseCluster],
    strength: float = 0.4,
) -> None:
    """
    Apply Coulomb-like repulsion between universe centers.

    More efficient than per-particle repulsion - applies repulsion at universe level
    and distributes the force to all particles in each universe.

    Args:
        universes: List of universe clusters
        strength: Force strength multiplier
    """
    # Inter-universe repulsion: universe centers repel each other
    for i, u1 in enumerate(universes):
        for u2 in universes[i + 1:]:
            # Calculate repulsion between universe centers
            diff = u1.center_body.position - u2.center_body.position
            dist_sq = diff.length_squared + 1e-6
            dist = (dist_sq ** 0.5)

            # Inverse cube law for smoother repulsion
            inv_r3 = 1.0 / (dist_sq * dist)
            force_magnitude = strength * inv_r3 * 1000  # Scale factor
            force_dir = diff.normalized()
            base_force = force_dir * force_magnitude

            # Distribute force to all particles in each universe
            for p1 in u1.particles:
                p1.apply_force_at_world_point(base_force, p1.position)

            for p2 in u2.particles:
                p2.apply_force_at_world_point(-base_force, p2.position)


def apply_cohesion_forces(
    universes: List[UniverseCluster],
    strength: float = 100.0,
) -> None:
    """
    Apply cohesion forces pulling particles toward their universe centers.

    Args:
        universes: List of universe clusters
        strength: Force strength multiplier
    """
    for universe in universes:
        universe.apply_cohesion_force(strength)


def apply_soft_boundary(
    universes: List[UniverseCluster],
    strength: float = 300.0,
    radius: float = 150.0,
) -> None:
    """
    Apply soft boundary force pushing particles toward origin.

    Particles beyond the radius are pushed back toward center.

    Args:
        universes: List of universe clusters
        strength: Force strength multiplier
        radius: Boundary radius
    """
    for universe in universes:
        for particle in universe.particles:
            # Distance from origin
            pos = particle.position
            dist = pos.length + 1e-6

            if dist > radius:
                # Push toward origin
                dir_to_center = -pos.normalized()
                force = dir_to_center * strength
                particle.apply_force_at_world_point(force, particle.position)


def apply_all_forces(
    universes: List[UniverseCluster],
    params: ForceParams,
) -> None:
    """
    Apply all forces to the simulation.

    Args:
        universes: List of universe clusters
        params: Force parameters
    """
    apply_coulomb_repulsion(universes, params.coulomb_strength)
    apply_cohesion_forces(universes, params.cohesion_strength)
    apply_soft_boundary(universes, params.boundary_strength, params.boundary_radius)
