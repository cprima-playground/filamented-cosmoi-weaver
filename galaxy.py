"""
Galaxy class representing a galaxy with elliptical star cloud.

Each galaxy has a center position, belongs to a filament (for coloring),
and contains a cloud of stars distributed elliptically.

Each star now has persistent properties: position offset, luminosity, and size.
"""

import numpy as np
from star_factory import generate_star_cloud


class Galaxy:
    """Represents a galaxy with elliptical star distribution."""

    def __init__(
        self,
        center,
        filament_id,
        num_stars=300,
        mass=1.0,
        seed=None,
        rng=None,
    ):
        """
        Initialize a galaxy in 3D space.

        Args:
            center: [x, y, z] position of galaxy center in 3D space
            filament_id: Which filament this galaxy belongs to
            num_stars: Number of stars to generate
            mass: Mass for physics calculations
            seed: Random seed for reproducibility (deprecated, use rng instead)
            rng: numpy random generator (preferred over seed)
        """
        # Handle RNG initialization
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            # Backward compatibility: convert seed to RNG
            self.rng = np.random.default_rng(seed)
        else:
            # Create fresh RNG with random entropy
            self.rng = np.random.default_rng()

        self.center = np.array(center, dtype=float)
        self.velocity = np.zeros(3, dtype=float)  # 3D velocity [vx, vy, vz]
        self.filament_id = filament_id
        self.mass = mass
        self.force_accumulator = np.zeros(3, dtype=float)  # 3D force accumulator

        # Random ellipse parameters
        self.semi_major = self.rng.uniform(0.3, 0.6)
        self.semi_minor = self.rng.uniform(0.1, 0.3)
        # Rotation is now Euler angles [pitch, yaw, roll] in radians
        self.rotation = np.array([
            self.rng.uniform(0, 2 * np.pi),  # pitch
            self.rng.uniform(0, 2 * np.pi),  # yaw
            self.rng.uniform(0, 2 * np.pi),  # roll
        ])

        # Generate star cloud with PERSISTENT properties (offset, luminosity, size)
        self.stars = self._generate_stars(num_stars)

    def _generate_stars(self, num_stars):
        """
        Generate 3D elliptical star distribution with persistent properties.

        Each star has:
        - offset: [x, y, z] position relative to galaxy center in 3D space
        - luminosity: brightness (0.3-1.0)
        - size: radius (1.0-2.0)

        Args:
            num_stars: Number of stars to generate

        Returns:
            List of dicts with star properties
        """
        # Use star_factory for deterministic generation
        # Note: rotation[0] (pitch) is used for in-plane rotation
        # Full 3D rotation will be applied during rendering
        return generate_star_cloud(
            self.rng, num_stars, self.semi_major, self.semi_minor, self.rotation[0]
        )

    def get_star_positions(self):
        """
        Get absolute 3D positions of all stars.

        Returns:
            Array of shape (num_stars, 3) with absolute star positions [x, y, z]
        """
        # Extract offsets from star dicts and convert to array
        offsets = np.array([star["offset"] for star in self.stars])
        return self.center + offsets

    def apply_force(self, force):
        """
        Accumulate force for physics integration in 3D space.

        Args:
            force: [fx, fy, fz] force vector in 3D
        """
        self.force_accumulator += np.array(force)

    def update(self, dt, damping=0.98):
        """
        Integrate physics in 3D - update velocity and position.

        Args:
            dt: Time step
            damping: Velocity damping factor (0-1)
        """
        # Apply accumulated forces
        acceleration = self.force_accumulator / self.mass
        self.velocity += acceleration * dt
        self.velocity *= damping
        self.center += self.velocity * dt

        # Reset force accumulator (3D)
        self.force_accumulator = np.zeros(3)

    def __repr__(self):
        return (
            f"Galaxy(center={self.center}, filament={self.filament_id}, "
            f"stars={len(self.stars)})"
        )
