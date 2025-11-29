"""Background space-filling elements for 3D cosmic web visualization.

This module generates background stars and nebula clouds to fill empty space
and provide depth cues in the 3D visualization.
"""

import numpy as np
from typing import Optional, List, Dict, Any


def generate_background_stars(n_stars: int,
                              volume_size: float,
                              depth_range: Optional[tuple] = None,
                              luminosity_range: tuple = (0.2, 0.8),
                              size_range: tuple = (0.5, 1.5),
                              seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """Generate background stars distributed in 3D volume.

    Args:
        n_stars: Number of background stars to generate
        volume_size: Size of cubic volume to fill (centered at origin)
        depth_range: Optional (z_min, z_max) to constrain depth. If None, uses full volume.
        luminosity_range: (min, max) star brightness (opacity)
        size_range: (min, max) star radius
        seed: Random seed for reproducibility

    Returns:
        List of star dicts with 'position' [x,y,z], 'luminosity', 'size'
    """
    if seed is not None:
        np.random.seed(seed)

    # Generate positions uniformly in volume
    half_size = volume_size / 2.0
    positions = np.random.uniform(-half_size, half_size, size=(n_stars, 3))

    # Constrain depth if specified
    if depth_range is not None:
        z_min, z_max = depth_range
        positions[:, 2] = np.random.uniform(z_min, z_max, size=n_stars)

    # Generate luminosity with bias toward dimmer stars (more realistic)
    # Use power distribution: P(x) = 2(1-x) for x in [0,1]
    # This gives more dim stars than bright stars
    u = np.random.uniform(0, 1, size=n_stars)
    luminosity_normalized = 1.0 - np.sqrt(u)  # Inverse CDF of 2(1-x)
    luminosity_min, luminosity_max = luminosity_range
    luminosities = luminosity_min + luminosity_normalized * (luminosity_max - luminosity_min)

    # Generate sizes (smaller stars for background)
    sizes = np.random.uniform(size_range[0], size_range[1], size=n_stars)

    # Build star list
    stars = []
    for i in range(n_stars):
        stars.append({
            'id': i,
            'position': positions[i].tolist(),
            'luminosity': float(luminosities[i]),
            'size': float(sizes[i])
        })

    return stars


def generate_nebula_clouds(n_clouds: int,
                           volume_size: float,
                           cloud_size_range: tuple = (2.0, 8.0),
                           opacity_range: tuple = (0.1, 0.3),
                           seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """Generate nebula cloud elements for atmospheric depth.

    Each cloud is a translucent sphere that will be rendered with
    radial gradient opacity (dense at center, fading at edges).

    Args:
        n_clouds: Number of nebula clouds
        volume_size: Size of volume to fill
        cloud_size_range: (min, max) cloud radius
        opacity_range: (min, max) cloud center opacity
        seed: Random seed

    Returns:
        List of cloud dicts with 'position' [x,y,z], 'radius', 'opacity'
    """
    if seed is not None:
        np.random.seed(seed + 1000)  # Different seed from stars

    # Generate positions
    half_size = volume_size / 2.0
    positions = np.random.uniform(-half_size, half_size, size=(n_clouds, 3))

    # Generate cloud sizes (power distribution for variety)
    u = np.random.uniform(0, 1, size=n_clouds)
    size_normalized = np.sqrt(u)  # Bias toward smaller clouds
    size_min, size_max = cloud_size_range
    radii = size_min + size_normalized * (size_max - size_min)

    # Generate opacities (uniform distribution)
    opacities = np.random.uniform(opacity_range[0], opacity_range[1], size=n_clouds)

    # Build cloud list
    clouds = []
    for i in range(n_clouds):
        clouds.append({
            'id': i,
            'position': positions[i].tolist(),
            'radius': float(radii[i]),
            'opacity': float(opacities[i])
        })

    return clouds


def generate_layered_background(volume_size: float,
                                n_star_layers: int = 3,
                                stars_per_layer: int = 100,
                                n_clouds: int = 8,
                                seed: Optional[int] = None) -> Dict[str, Any]:
    """Generate multi-layered background with depth.

    Creates multiple layers of background stars at different depths
    to enhance perspective and depth perception.

    Args:
        volume_size: Size of volume
        n_star_layers: Number of depth layers for stars
        stars_per_layer: Stars per depth layer
        n_clouds: Number of nebula clouds
        seed: Random seed

    Returns:
        Dict with 'stars' and 'nebula_clouds' arrays
    """
    all_stars = []
    half_size = volume_size / 2.0

    # Generate stars in depth layers
    for layer_idx in range(n_star_layers):
        # Each layer occupies a depth slice
        z_min = -half_size + (layer_idx / n_star_layers) * volume_size
        z_max = -half_size + ((layer_idx + 1) / n_star_layers) * volume_size

        # Deeper layers have dimmer, smaller stars
        depth_factor = layer_idx / max(1, n_star_layers - 1)
        luminosity_range = (0.2 * (1 - depth_factor * 0.5), 0.6 * (1 - depth_factor * 0.5))
        size_range = (0.4 * (1 - depth_factor * 0.3), 1.2 * (1 - depth_factor * 0.3))

        layer_seed = (seed + layer_idx * 100) if seed is not None else None

        layer_stars = generate_background_stars(
            n_stars=stars_per_layer,
            volume_size=volume_size,
            depth_range=(z_min, z_max),
            luminosity_range=luminosity_range,
            size_range=size_range,
            seed=layer_seed
        )

        # Renumber IDs to be unique across layers
        for star in layer_stars:
            star['id'] = len(all_stars)
            all_stars.append(star)

    # Generate nebula clouds throughout volume
    clouds = generate_nebula_clouds(
        n_clouds=n_clouds,
        volume_size=volume_size,
        seed=seed
    )

    return {
        'background_stars': all_stars,
        'nebula_clouds': clouds
    }


def fibonacci_sphere(n_points: int, radius: float = 1.0) -> np.ndarray:
    """Generate evenly distributed points on a sphere using Fibonacci spiral.

    This is used for 3D cluster placement to avoid clustering artifacts.

    Args:
        n_points: Number of points to generate
        radius: Sphere radius

    Returns:
        Array of shape (n_points, 3) with [x, y, z] positions
    """
    points = []
    phi = np.pi * (3.0 - np.sqrt(5.0))  # Golden angle in radians

    for i in range(n_points):
        y = 1 - (i / float(n_points - 1)) * 2  # y from 1 to -1
        r = np.sqrt(1 - y * y)  # Radius at y

        theta = phi * i

        x = np.cos(theta) * r
        z = np.sin(theta) * r

        points.append([x * radius, y * radius, z * radius])

    return np.array(points)
