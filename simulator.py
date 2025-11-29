"""
Simulation state management and physics integration.

Manages mutable simulation state (positions, velocities, rotations)
separate from immutable cosmos data (star properties, structure).
"""

import numpy as np
from physics import (
    compute_filament_attraction,
    compute_cluster_gravity,
    compute_galaxy_repulsion,
)


def initialize_simulation(cosmos):
    """
    Create mutable simulation state from cosmos initial_state.

    Args:
        cosmos: Cosmos data dict from JSON

    Returns:
        dict: Simulation state with galaxy positions, velocities, rotations
    """
    sim_state = {"galaxies": []}

    for galaxy in cosmos["galaxies"]:
        initial = galaxy["initial_state"]

        sim_state["galaxies"].append(
            {
                "position": np.array(initial["center"], dtype=float),
                "velocity": np.array(initial["velocity"], dtype=float),
                "rotation": np.array(initial["rotation"], dtype=float),  # Euler angles [pitch, yaw, roll]
                "angular_velocity": float(initial["angular_velocity"]),
                "force_accumulator": np.zeros(3, dtype=float),  # 3D force
            }
        )

    return sim_state


def apply_forces(sim_state, cosmos, params):
    """
    Calculate and accumulate forces on all galaxy centers.

    Computes three forces:
    1. Filament attraction - keeps galaxies on their filaments
    2. Cluster gravity - pulls galaxies toward cluster nodes
    3. Inter-galaxy repulsion - prevents overlap

    Args:
        sim_state: Mutable simulation state
        cosmos: Immutable cosmos data
        params: Force parameters dict with keys:
            - filament_attraction: float
            - cluster_gravity: float
            - galaxy_repulsion: float
    """
    # Clear force accumulators
    for galaxy_state in sim_state["galaxies"]:
        galaxy_state["force_accumulator"] = np.zeros(3, dtype=float)

    structure = cosmos["structure"]

    # 1. Filament attraction - pull toward filament line
    for i, galaxy_data in enumerate(cosmos["galaxies"]):
        filament_id = galaxy_data["filament_id"]
        filament = structure["filaments"][filament_id]

        # Get filament endpoints
        cluster_a = structure["cluster_nodes"][filament["cluster_a"]]
        cluster_b = structure["cluster_nodes"][filament["cluster_b"]]

        force = compute_filament_attraction(
            sim_state["galaxies"][i]["position"],
            np.array(cluster_a["position"]),
            np.array(cluster_b["position"]),
            params["filament_attraction"],
        )

        sim_state["galaxies"][i]["force_accumulator"] += force

    # 2. Cluster gravity - attract toward nearest cluster on filament
    for i, galaxy_data in enumerate(cosmos["galaxies"]):
        filament_id = galaxy_data["filament_id"]
        filament = structure["filaments"][filament_id]

        # Attract toward first cluster (could be enhanced to choose nearest)
        cluster = structure["cluster_nodes"][filament["cluster_a"]]

        force = compute_cluster_gravity(
            sim_state["galaxies"][i]["position"],
            np.array(cluster["position"]),
            params["cluster_gravity"],
        )

        sim_state["galaxies"][i]["force_accumulator"] += force

    # 3. Inter-galaxy repulsion - prevent overlap
    n_galaxies = len(sim_state["galaxies"])
    for i in range(n_galaxies):
        for j in range(i + 1, n_galaxies):
            force = compute_galaxy_repulsion(
                sim_state["galaxies"][i]["position"],
                sim_state["galaxies"][j]["position"],
                params["galaxy_repulsion"],
            )

            # Newton's third law: equal and opposite
            sim_state["galaxies"][i]["force_accumulator"] += force
            sim_state["galaxies"][j]["force_accumulator"] -= force


def integrate_positions(sim_state, dt, damping, field_size=None):
    """
    Integrate galaxy positions using accumulated forces.

    Uses simple Euler integration:
    - velocity += (force / mass) * dt
    - velocity *= damping
    - position += velocity * dt

    Args:
        sim_state: Mutable simulation state
        dt: Time step (seconds)
        damping: Velocity damping factor (0-1), typically 0.98
        field_size: Optional field bounds for position clamping (prevents galaxies from drifting off-screen)
    """
    for galaxy_state in sim_state["galaxies"]:
        # F = ma, assume mass = 1.0
        acceleration = galaxy_state["force_accumulator"]

        # Update velocity
        galaxy_state["velocity"] += acceleration * dt

        # Apply damping (energy dissipation)
        galaxy_state["velocity"] *= damping

        # Update position
        galaxy_state["position"] += galaxy_state["velocity"] * dt

        # Clamp position to field bounds if specified
        if field_size is not None:
            # Define bounds with small margin to ensure visibility
            margin = 0.5
            min_bound = -field_size + margin
            max_bound = field_size - margin

            # Clamp and detect collisions
            clamped = np.clip(galaxy_state["position"], min_bound, max_bound)

            # If position was clamped, zero out velocity in that direction
            if not np.array_equal(clamped, galaxy_state["position"]):
                # Hit a boundary - stop velocity in that direction
                for axis in range(len(clamped)):  # x, y, z (handles both 2D and 3D)
                    if clamped[axis] != galaxy_state["position"][axis]:
                        galaxy_state["velocity"][axis] = 0.0

            galaxy_state["position"] = clamped


def integrate_rotations(sim_state, dt, angular_damping, rng=None):
    """
    Integrate galaxy rotations using Euler angles.

    For now, only rotates around pitch (rotation[0]).
    Full 3D rotation (yaw/roll) can be added later.

    Args:
        sim_state: Mutable simulation state
        dt: Time step (seconds)
        angular_damping: Rotation damping factor (0-1), typically 0.99
        rng: Optional numpy random generator for initialization
    """
    if rng is None:
        rng = np.random.default_rng()

    for galaxy_state in sim_state["galaxies"]:
        # Initialize angular velocity if zero (first frame)
        if galaxy_state["angular_velocity"] == 0.0:
            # Small random rotation rate
            galaxy_state["angular_velocity"] = rng.uniform(-0.01, 0.01)

        # Apply damping (very slow decay)
        galaxy_state["angular_velocity"] *= angular_damping

        # Update rotation angle (pitch only for now)
        galaxy_state["rotation"][0] += galaxy_state["angular_velocity"] * dt

        # Wrap to [0, 2π]
        galaxy_state["rotation"][0] %= 2 * np.pi
