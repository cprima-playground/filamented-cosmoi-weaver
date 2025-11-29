"""
Physics force calculations for cosmic web animation.

Implements three forces that act on galaxy centers:
1. Filament attraction - pulls galaxies toward their filament line
2. Cluster gravity - attracts galaxies to cluster nodes
3. Inter-galaxy repulsion - prevents galaxies from overlapping
"""

import numpy as np


def compute_filament_attraction(galaxy_pos, filament_start, filament_end, strength):
    """
    Pull galaxy toward nearest point on filament line (2D or 3D).

    Like a train being pulled toward a rail - galaxies stay close
    to their assigned filament.

    Args:
        galaxy_pos: [x, y, z] position of galaxy center (or [x, y] for 2D)
        filament_start: [x, y, z] position of first cluster node
        filament_end: [x, y, z] position of second cluster node
        strength: force magnitude

    Returns:
        [fx, fy, fz] force vector (or [fx, fy] for 2D)
    """
    # Project galaxy position onto filament line
    filament_vec = filament_end - filament_start
    filament_length = np.linalg.norm(filament_vec)

    if filament_length < 1e-6:
        return np.zeros_like(galaxy_pos)

    filament_dir = filament_vec / filament_length

    # Vector from filament start to galaxy
    to_galaxy = galaxy_pos - filament_start

    # Project onto filament direction
    proj_length = np.dot(to_galaxy, filament_dir)

    # Clamp to filament endpoints
    proj_length = np.clip(proj_length, 0, filament_length)

    # Nearest point on filament line
    nearest_point = filament_start + proj_length * filament_dir

    # Force toward nearest point
    to_filament = nearest_point - galaxy_pos
    distance = np.linalg.norm(to_filament)

    if distance > 0.01:
        # Linear force (proportional to distance)
        return (to_filament / distance) * strength

    return np.zeros_like(galaxy_pos)


def compute_cluster_gravity(galaxy_pos, cluster_pos, strength):
    """
    Weak long-range attraction toward cluster node (2D or 3D).

    Like magnets at the ends of filaments - pulls galaxies
    toward junction points.

    Args:
        galaxy_pos: [x, y, z] position of galaxy center (or [x, y] for 2D)
        cluster_pos: [x, y, z] position of cluster node
        strength: force magnitude

    Returns:
        [fx, fy, fz] force vector (or [fx, fy] for 2D)
    """
    to_cluster = cluster_pos - galaxy_pos
    distance = np.linalg.norm(to_cluster)

    if distance > 0.1:
        # Linear force (not inverse-square, to keep gentle)
        return (to_cluster / distance) * strength

    return np.zeros_like(galaxy_pos)


def compute_galaxy_repulsion(pos1, pos2, strength, max_range=2.0):
    """
    Short-range repulsion to prevent galaxy overlap (2D or 3D).

    Like bumpers - pushes galaxies apart when they get too close.
    Only active within max_range distance.

    Args:
        pos1: [x, y, z] position of first galaxy (or [x, y] for 2D)
        pos2: [x, y, z] position of second galaxy
        strength: force magnitude
        max_range: maximum distance for repulsion to act

    Returns:
        [fx, fy, fz] force vector on galaxy 1 (negate for galaxy 2)
    """
    diff = pos1 - pos2
    dist_sq = np.sum(diff * diff)
    dist = np.sqrt(dist_sq + 1e-6)  # Add epsilon to avoid division by zero

    if dist > max_range:
        # Too far apart - no repulsion
        return np.zeros_like(pos1)

    # Inverse square law (gets very strong when close)
    force_mag = strength / (dist_sq + 0.1)

    return (diff / dist) * force_mag
