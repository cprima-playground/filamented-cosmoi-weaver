"""
Universe clustering SVG with simple physics + "solarized" color palette.

Run:
    pip install numpy
    python universes_solarized.py
"""

from dataclasses import dataclass
from typing import Dict, Callable, Tuple
import math
import numpy as np
import xml.etree.ElementTree as ET

# =========================
# 1. CONFIG & VALIDATION
# =========================


@dataclass
class ForceParamSpec:
    low: float
    high: float


@dataclass
class ForceSpec:
    params: Dict[str, ForceParamSpec]


# force registry: which forces exist + allowed parameter ranges
FORCE_REGISTRY: Dict[str, ForceSpec] = {
    "coulomb_repulsion": ForceSpec(params={"k": ForceParamSpec(low=0.0, high=10.0)}),
    "cluster_attraction": ForceSpec(params={"k": ForceParamSpec(low=0.0, high=10.0)}),
    "soft_boundary": ForceSpec(
        params={
            "k": ForceParamSpec(low=0.0, high=10.0),
            "radius": ForceParamSpec(low=0.1, high=100.0),
        }
    ),
}


def validate_force_config(force_config: Dict[str, Dict[str, float]]) -> None:
    for name, params in force_config.items():
        if name not in FORCE_REGISTRY:
            raise ValueError(f"Unknown force '{name}'")

        spec = FORCE_REGISTRY[name]
        for p_name, value in params.items():
            if p_name not in spec.params:
                raise ValueError(f"Unknown param '{p_name}' for force '{name}'")

            if not np.isfinite(value):
                raise ValueError(f"Non-finite value for {name}.{p_name}")

            bounds = spec.params[p_name]
            if not (bounds.low <= value <= bounds.high):
                raise ValueError(
                    f"Param {name}.{p_name}={value} outside [{bounds.low}, {bounds.high}]"
                )


# example force config
FORCE_CONFIG = {
    "coulomb_repulsion": {"k": 0.4},
    "cluster_attraction": {"k": 1.2},
    "soft_boundary": {"k": 0.3, "radius": 15.0},
}

validate_force_config(FORCE_CONFIG)

# =========================
# 2. FORCES
# =========================


def coulomb_repulsion(pos: np.ndarray, k: float) -> np.ndarray:
    diff = pos[:, None, :] - pos[None, :, :]  # (N,N,2)
    dist2 = np.sum(diff * diff, axis=-1) + 1e-6  # (N,N)
    np.fill_diagonal(dist2, 1e9)
    inv_r3 = 1.0 / (dist2 * np.sqrt(dist2))
    a = (diff * inv_r3[..., None]).sum(axis=1)
    return k * a


def cluster_attraction(
    pos: np.ndarray,
    universe_ids: np.ndarray,
    centers: np.ndarray,
    k: float,
) -> np.ndarray:
    target = centers[universe_ids]
    return (target - pos) * k


def soft_boundary(pos: np.ndarray, k: float, radius: float) -> np.ndarray:
    r = np.linalg.norm(pos, axis=1, keepdims=True) + 1e-6
    outside = (r > radius).astype(float)
    dir_to_center = -pos / r
    return k * outside * dir_to_center


ForceFn = Callable[..., np.ndarray]

FORCE_FUNCS: Dict[str, ForceFn] = {
    "coulomb_repulsion": lambda pos, **kw: coulomb_repulsion(pos, kw["k"]),
    "cluster_attraction": lambda pos, **kw: cluster_attraction(
        pos, kw["universe_ids"], kw["centers"], kw["k"]
    ),
    "soft_boundary": lambda pos, **kw: soft_boundary(pos, kw["k"], kw["radius"]),
}

# =========================
# 3. SIMULATION
# =========================


def simulate(
    n_universes: int = 5,
    dots_per_uni: int = 80,
    steps: int = 500,
    dt: float = 0.02,
    damping: float = 0.9,
    force_config: Dict[str, Dict[str, float]] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if force_config is None:
        force_config = FORCE_CONFIG

    validate_force_config(force_config)

    np.random.seed(seed)
    N = n_universes * dots_per_uni

    pos = np.random.uniform(-1, 1, size=(N, 2))
    vel = np.zeros_like(pos)

    angles = np.linspace(0, 2 * math.pi, n_universes, endpoint=False)
    radius = 10.0
    centers = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    universe_ids = np.repeat(np.arange(n_universes), dots_per_uni)

    for _ in range(steps):
        acc = np.zeros_like(pos)
        for name, params in force_config.items():
            if name not in FORCE_FUNCS:
                raise RuntimeError(f"No implementation for force '{name}'")
            fn = FORCE_FUNCS[name]
            term = fn(
                pos,
                universe_ids=universe_ids,
                centers=centers,
                **params,
            )
            acc += term

        vel = (vel + acc * dt) * damping
        pos = pos + vel * dt

    return pos, universe_ids, centers


# =========================
# 4. RESULT VALIDATION
# =========================


def validate_result(
    pos: np.ndarray,
    universe_ids: np.ndarray,
    centers: np.ndarray,
    min_pair_dist: float = 1e-3,
    max_cluster_radius: float = 2.0,
) -> Dict[str, float]:
    if not np.isfinite(pos).all():
        raise RuntimeError("NaN or inf in positions")

    diff = pos[:, None, :] - pos[None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    min_dist = float(np.sqrt(dist2.min()))
    if min_dist < min_pair_dist:
        raise RuntimeError(f"Too close: min_dist={min_dist}")

    cluster_radii = []
    for u in np.unique(universe_ids):
        mask = universe_ids == u
        if mask.sum() == 0:
            continue
        d = np.linalg.norm(pos[mask] - centers[u], axis=1)
        cluster_radii.append(float(d.mean()))

    mean_cluster_radius = float(np.mean(cluster_radii))
    if mean_cluster_radius > max_cluster_radius:
        raise RuntimeError(f"Clusters too spread: mean_radius={mean_cluster_radius}")

    return {
        "min_pair_dist": min_dist,
        "mean_cluster_radius": mean_cluster_radius,
    }


# =========================
# 5. SVG EXPORT (SOLARIZED)
# =========================

# Solarized accent colors (by Ethan Schoonover)
SOLARIZED_PALETTE = [
    "#268BD2",  # blue
    "#2AA198",  # cyan
    "#859900",  # green
    "#B58900",  # yellow
    "#CB4B16",  # orange
    "#DC322F",  # red
    "#6C71C4",  # violet
    "#D33682",  # magenta
]


def export_svg(
    pos: np.ndarray,
    universe_ids: np.ndarray,
    filename: str = "universes_solarized.svg",
    width: int = 800,
    height: int = 800,
    padding: float = 0.1,
):
    x = pos[:, 0]
    y = pos[:, 1]
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    dx = xmax - xmin
    dy = ymax - ymin
    scale = max(dx, dy) + 1e-9

    root = ET.Element(
        "svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        xmlns="http://www.w3.org/2000/svg",
    )

    radius_px = 3

    for (px, py), u in zip(pos, universe_ids):
        nx = (px - xmin) / scale
        ny = (py - ymin) / scale
        nx = padding + nx * (1 - 2 * padding)
        ny = padding + ny * (1 - 2 * padding)

        cx = nx * width
        cy = (1 - ny) * height

        color = SOLARIZED_PALETTE[int(u) % len(SOLARIZED_PALETTE)]
        ET.SubElement(
            root,
            "circle",
            cx=str(cx),
            cy=str(cy),
            r=str(radius_px),
            fill=color,
        )

    tree = ET.ElementTree(root)
    tree.write(filename, encoding="utf-8", xml_declaration=True)
    print(f"Saved SVG to {filename}")


# =========================
# 6. MAIN
# =========================

if __name__ == "__main__":
    pos, universe_ids, centers = simulate(
        n_universes=6,
        dots_per_uni=100,
        steps=600,
        dt=0.02,
        damping=0.9,
        force_config=FORCE_CONFIG,
        seed=1,
    )
    metrics = validate_result(pos, universe_ids, centers, max_cluster_radius=5.0)
    print("Metrics:", metrics)
    export_svg(pos, universe_ids)
