"""
UniverseCluster class for Pymunk-based physics simulation.

Represents a cluster of particles (universe) with physics bodies.
"""

import pymunk
import random
import math
from typing import List, Tuple


class UniverseCluster:
    """Represents a universe cluster with particles managed by Pymunk."""

    def __init__(
        self,
        space: pymunk.Space,
        center: Tuple[float, float],
        universe_id: int,
        num_particles: int,
        particle_radius: float = 2.0,
        particle_mass: float = 1.0,
    ):
        """
        Initialize a universe cluster.

        Args:
            space: Pymunk space to add bodies to
            center: (x, y) position of universe center
            universe_id: Unique identifier for this universe
            num_particles: Number of particles in this universe
            particle_radius: Radius of each particle
            particle_mass: Mass of each particle
        """
        self.universe_id = universe_id
        self.center = pymunk.Vec2d(*center)
        self.particle_radius = particle_radius
        self.particle_mass = particle_mass

        # Kinematic center body for dragging (doesn't respond to forces)
        self.center_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.center_body.position = center
        space.add(self.center_body)

        # Create particles
        self.particles: List[pymunk.Body] = []
        self.shapes: List[pymunk.Shape] = []

        for _ in range(num_particles):
            body, shape = self._create_particle(space)
            self.particles.append(body)
            self.shapes.append(shape)

    def _create_particle(self, space: pymunk.Space) -> Tuple[pymunk.Body, pymunk.Shape]:
        """Create a single particle with random position near center."""
        # Create dynamic body
        moment = pymunk.moment_for_circle(
            self.particle_mass, 0, self.particle_radius
        )
        body = pymunk.Body(self.particle_mass, moment)

        # Random position near center
        offset_x = (random.random() - 0.5) * 20
        offset_y = (random.random() - 0.5) * 20
        body.position = (
            self.center.x + offset_x,
            self.center.y + offset_y
        )

        # Create circular shape
        shape = pymunk.Circle(body, self.particle_radius)
        shape.friction = 0.5
        shape.elasticity = 0.3

        # Collision filtering: particles in same universe don't collide
        shape.filter = pymunk.ShapeFilter(group=self.universe_id)

        # Store universe_id on shape for identification
        shape.universe_id = self.universe_id

        space.add(body, shape)
        return body, shape

    def apply_cohesion_force(self, strength: float = 100.0):
        """
        Apply attraction force pulling particles toward universe center.

        Args:
            strength: Force strength multiplier
        """
        for particle in self.particles:
            direction = self.center_body.position - particle.position
            force = direction * strength
            particle.apply_force_at_world_point(force, particle.position)

    def add_particle(self, space: pymunk.Space) -> None:
        """Add a new particle to this universe."""
        body, shape = self._create_particle(space)
        self.particles.append(body)
        self.shapes.append(shape)

    def remove_particle(self, space: pymunk.Space) -> bool:
        """
        Remove a particle from this universe.

        Returns:
            True if particle was removed, False if universe is empty
        """
        if not self.particles:
            return False

        body = self.particles.pop()
        shape = self.shapes.pop()
        space.remove(body, shape)
        return True

    def get_positions(self) -> List[Tuple[float, float]]:
        """Get all particle positions as list of (x, y) tuples."""
        return [(p.position.x, p.position.y) for p in self.particles]

    def update_center(self, new_position: Tuple[float, float]) -> None:
        """Update the universe center position (for dragging)."""
        self.center_body.position = new_position
        self.center = pymunk.Vec2d(*new_position)


def create_universes(
    space: pymunk.Space,
    n_universes: int,
    dots_per_uni: int,
    center_radius: float = 100.0,
    seed: int = None,
) -> List[UniverseCluster]:
    """
    Create multiple universes arranged in a circle.

    Args:
        space: Pymunk space
        n_universes: Number of universes to create
        dots_per_uni: Particles per universe
        center_radius: Radius of circle on which universe centers are placed
        seed: Random seed for reproducibility

    Returns:
        List of UniverseCluster objects
    """
    if seed is not None:
        random.seed(seed)

    universes = []
    angles = [i * 2 * math.pi / n_universes for i in range(n_universes)]

    for i, angle in enumerate(angles):
        center_x = center_radius * math.cos(angle)
        center_y = center_radius * math.sin(angle)

        universe = UniverseCluster(
            space=space,
            center=(center_x, center_y),
            universe_id=i,
            num_particles=dots_per_uni,
        )
        universes.append(universe)

    return universes
