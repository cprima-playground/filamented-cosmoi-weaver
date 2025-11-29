"""3D helix filament generation for cosmic web visualization.

This module generates 3D parametric helix curves that connect cluster nodes,
replacing the straight-line filaments of the 2D system with visually rich
spiral structures.
"""

import numpy as np
from typing import Tuple, Optional


class HelixFilament:
    """A 3D helix filament connecting two cluster nodes.

    The helix is parameterized by t ∈ [0, 1], with t=0 at cluster_a and t=1 at cluster_b.
    The helix radius tapers from the center (t=0.5) to the endpoints using sin(πt).
    """

    def __init__(self,
                 cluster_a: np.ndarray,
                 cluster_b: np.ndarray,
                 n_turns: float = 2.0,
                 max_radius: float = 0.5,
                 taper_strength: float = 1.0):
        """Initialize a helix filament.

        Args:
            cluster_a: Starting cluster position [x, y, z]
            cluster_b: Ending cluster position [x, y, z]
            n_turns: Number of complete helix rotations along the path
            max_radius: Maximum helix radius (at midpoint) as fraction of filament length
            taper_strength: Controls how aggressively radius tapers to endpoints (0-1)
        """
        self.cluster_a = np.array(cluster_a, dtype=float)
        self.cluster_b = np.array(cluster_b, dtype=float)
        self.n_turns = n_turns
        self.max_radius = max_radius
        self.taper_strength = taper_strength

        # Compute filament axis and length
        self.axis = self.cluster_b - self.cluster_a
        self.length = np.linalg.norm(self.axis)

        if self.length < 1e-6:
            raise ValueError("Cluster positions are too close to form a helix")

        # Normalize axis direction
        self.axis_dir = self.axis / self.length

        # Build local coordinate system (Frenet-Serret-like frame)
        # We need two perpendicular vectors to the axis
        self.u_vec, self.v_vec = self._build_perpendicular_basis()

    def _build_perpendicular_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """Build two orthonormal vectors perpendicular to the helix axis.

        Returns:
            (u_vec, v_vec): Two perpendicular unit vectors forming a basis
                            in the plane perpendicular to axis_dir
        """
        # Find a vector not parallel to axis_dir
        if abs(self.axis_dir[0]) < 0.9:
            arbitrary = np.array([1.0, 0.0, 0.0])
        else:
            arbitrary = np.array([0.0, 1.0, 0.0])

        # Gram-Schmidt orthogonalization
        u_vec = arbitrary - np.dot(arbitrary, self.axis_dir) * self.axis_dir
        u_vec = u_vec / np.linalg.norm(u_vec)

        # Cross product gives third orthogonal vector
        v_vec = np.cross(self.axis_dir, u_vec)

        return u_vec, v_vec

    def sample(self, t: float) -> np.ndarray:
        """Sample the helix curve at parameter t ∈ [0, 1].

        Args:
            t: Parameter along helix (0 = cluster_a, 1 = cluster_b)

        Returns:
            3D position [x, y, z] on the helix curve
        """
        # Linear interpolation along axis
        spine_point = self.cluster_a + t * self.axis

        # Helix radius with sin(πt) taper (max at t=0.5, zero at endpoints)
        taper = np.sin(np.pi * t) ** self.taper_strength
        radius = self.max_radius * self.length * taper

        # Helix angle (2π * n_turns complete rotations from t=0 to t=1)
        theta = 2.0 * np.pi * self.n_turns * t

        # Radial offset in the perpendicular plane
        radial_offset = radius * (np.cos(theta) * self.u_vec + np.sin(theta) * self.v_vec)

        return spine_point + radial_offset

    def sample_points(self, n_samples: int = 100) -> np.ndarray:
        """Generate n_samples points along the helix curve.

        Args:
            n_samples: Number of points to sample

        Returns:
            Array of shape (n_samples, 3) with [x, y, z] positions
        """
        t_values = np.linspace(0, 1, n_samples)
        points = np.array([self.sample(t) for t in t_values])
        return points

    def perpendicular_offset(self, t: float, offset_angle: float, offset_distance: float) -> np.ndarray:
        """Get a point offset perpendicular to the helix at parameter t.

        Useful for positioning galaxies slightly off the helix centerline.

        Args:
            t: Parameter along helix (0 to 1)
            offset_angle: Angle around the helix axis (radians)
            offset_distance: Distance from helix centerline

        Returns:
            3D position [x, y, z] offset from helix centerline
        """
        helix_point = self.sample(t)

        # Offset in the perpendicular plane
        offset_vec = offset_distance * (
            np.cos(offset_angle) * self.u_vec +
            np.sin(offset_angle) * self.v_vec
        )

        return helix_point + offset_vec


def generate_helix_filaments(cluster_nodes: list,
                             filament_connections: list,
                             n_turns: float = 2.0,
                             max_radius: float = 0.3,
                             taper_strength: float = 1.0) -> list:
    """Generate helix filament objects for all connections.

    Args:
        cluster_nodes: List of cluster node dicts with 'id' and 'position' [x,y,z]
        filament_connections: List of filament dicts with 'cluster_a' and 'cluster_b' IDs
        n_turns: Number of helix turns per filament
        max_radius: Maximum helix radius as fraction of length
        taper_strength: Taper curve strength (0-1)

    Returns:
        List of HelixFilament objects
    """
    # Build cluster lookup
    cluster_lookup = {node['id']: np.array(node['position']) for node in cluster_nodes}

    helices = []
    for filament in filament_connections:
        cluster_a_pos = cluster_lookup[filament['cluster_a']]
        cluster_b_pos = cluster_lookup[filament['cluster_b']]

        helix = HelixFilament(
            cluster_a_pos,
            cluster_b_pos,
            n_turns=n_turns,
            max_radius=max_radius,
            taper_strength=taper_strength
        )
        helices.append(helix)

    return helices


def visualize_helix_samples(helix: HelixFilament, n_samples: int = 50) -> dict:
    """Generate visualization data for a helix (for debugging/testing).

    Args:
        helix: HelixFilament instance
        n_samples: Number of points to sample

    Returns:
        Dict with 'points' (n_samples x 3 array) and metadata
    """
    points = helix.sample_points(n_samples)

    return {
        'points': points,
        'cluster_a': helix.cluster_a,
        'cluster_b': helix.cluster_b,
        'length': helix.length,
        'n_turns': helix.n_turns,
        'max_radius': helix.max_radius
    }
