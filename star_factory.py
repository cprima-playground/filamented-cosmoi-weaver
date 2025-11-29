"""
Star factory for deterministic star property generation.

Generates star positions, luminosity, and size using provided RNG
for reproducible results. Separates data generation from presentation.
"""

import numpy as np


def generate_star_position(rng, semi_major, semi_minor, orientation):
    """
    Generate single star position offset in 3D elliptical distribution.

    Stars are distributed in an elliptical disk with thickness perpendicular
    to the disk plane, creating a 3D galaxy volume.

    Args:
        rng: numpy random generator
        semi_major: ellipse semi-major axis length
        semi_minor: ellipse semi-minor axis length
        orientation: ellipse rotation angle (radians, currently used for in-plane rotation)

    Returns:
        [x, y, z] offset from galaxy center in 3D space
    """
    # Radial distance (exponential for realistic density gradient)
    r = rng.exponential(scale=1.0)
    r = min(r, 3.0)  # Limit max distance

    # Angular distribution (uniform)
    theta = rng.uniform(0, 2 * np.pi)

    # Elliptical coordinates (before rotation)
    x_local = r * np.cos(theta) * semi_major
    y_local = r * np.sin(theta) * semi_minor

    # Apply in-plane rotation
    cos_rot = np.cos(orientation)
    sin_rot = np.sin(orientation)

    x_rotated = cos_rot * x_local - sin_rot * y_local
    y_rotated = sin_rot * x_local + cos_rot * y_local

    # Add perpendicular thickness (z-axis, using Gaussian for disk profile)
    # Thickness is proportional to distance from center
    thickness_scale = min(semi_major, semi_minor) * 0.15  # 15% of smaller axis
    z_offset = rng.normal(0.0, thickness_scale * (r / 3.0))

    return np.array([x_rotated, y_rotated, z_offset])


def generate_star_properties(rng):
    """
    Generate persistent star properties (luminosity and size).

    Uses beta distribution skewed toward dimmer stars for realism.

    Args:
        rng: numpy random generator

    Returns:
        dict with 'luminosity' (0.3-1.0) and 'size' (1.0-2.0)
    """
    # Beta distribution (2, 5) skewed toward dimmer stars
    luminosity_raw = rng.beta(2, 5)

    # Map to range [0.3, 1.0] for opacity
    luminosity = 0.3 + luminosity_raw * 0.7

    # Correlate size with luminosity (brighter = bigger)
    size = 1.0 + luminosity_raw * 1.0

    return {
        "luminosity": float(luminosity),
        "size": float(size),
    }


def generate_star_cloud(rng, num_stars, semi_major, semi_minor, orientation):
    """
    Generate complete 3D star cloud for a galaxy.

    Creates array of stars with 3D positions, luminosity, and size.

    Args:
        rng: numpy random generator
        num_stars: number of stars to generate
        semi_major: ellipse semi-major axis
        semi_minor: ellipse semi-minor axis
        orientation: ellipse rotation (radians)

    Returns:
        List of dicts, each containing:
        - 'offset': [x, y, z] position offset from galaxy center in 3D space
        - 'luminosity': brightness (0.3-1.0)
        - 'size': radius (1.0-2.0)
    """
    stars = []

    for _ in range(num_stars):
        # Generate position
        offset = generate_star_position(rng, semi_major, semi_minor, orientation)

        # Generate properties
        props = generate_star_properties(rng)

        # Combine
        star = {
            "offset": offset.tolist(),
            "luminosity": props["luminosity"],
            "size": props["size"],
        }

        stars.append(star)

    return stars
