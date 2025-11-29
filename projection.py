"""3D perspective projection for cosmic web visualization.

Implements camera transformations and perspective projection to convert
3D world coordinates to 2D screen coordinates.
"""

import numpy as np
from typing import Tuple, Optional


class Camera3D:
    """3D camera with perspective projection.

    Implements view matrix (world → camera space) and projection matrix
    (camera space → normalized device coordinates → screen space).
    """

    def __init__(self,
                 position: np.ndarray,
                 look_at: np.ndarray,
                 up: np.ndarray,
                 fov_degrees: float,
                 aspect_ratio: float,
                 near: float,
                 far: float):
        """Initialize 3D camera.

        Args:
            position: Camera eye position [x, y, z]
            look_at: Point camera is looking at [x, y, z]
            up: Up direction vector [x, y, z]
            fov_degrees: Vertical field of view in degrees
            aspect_ratio: Width/height ratio of viewport
            near: Near clipping plane distance
            far: Far clipping plane distance
        """
        self.position = np.array(position, dtype=float)
        self.look_at = np.array(look_at, dtype=float)
        self.up = np.array(up, dtype=float)
        self.fov_degrees = fov_degrees
        self.aspect_ratio = aspect_ratio
        self.near = near
        self.far = far

        # Compute and cache matrices
        self.view_matrix = self._compute_view_matrix()
        self.projection_matrix = self._compute_projection_matrix()
        self.view_projection_matrix = self.projection_matrix @ self.view_matrix

    def _compute_view_matrix(self) -> np.ndarray:
        """Compute view matrix (look-at transform).

        Transforms world coordinates to camera space where camera is at origin
        looking down -Z axis.

        Returns:
            4x4 view matrix
        """
        # Build camera coordinate system
        forward = self.look_at - self.position
        forward = forward / np.linalg.norm(forward)  # Camera looks down -Z

        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)

        up = np.cross(right, forward)

        # View matrix: rotation + translation
        # [right.x    up.x    -forward.x    0] [1 0 0 -pos.x]
        # [right.y    up.y    -forward.y    0] [0 1 0 -pos.y]
        # [right.z    up.z    -forward.z    0] [0 0 1 -pos.z]
        # [0          0       0             1] [0 0 0  1    ]

        view_matrix = np.eye(4, dtype=float)
        view_matrix[0, :3] = right
        view_matrix[1, :3] = up
        view_matrix[2, :3] = -forward
        view_matrix[:3, 3] = -np.array([
            np.dot(right, self.position),
            np.dot(up, self.position),
            -np.dot(forward, self.position)
        ])

        return view_matrix

    def _compute_projection_matrix(self) -> np.ndarray:
        """Compute perspective projection matrix.

        Transforms camera space to normalized device coordinates (NDC).
        After projection and perspective divide, visible points are in [-1, 1]³.

        Returns:
            4x4 projection matrix
        """
        fov_rad = np.radians(self.fov_degrees)
        f = 1.0 / np.tan(fov_rad / 2.0)

        # Standard OpenGL-style perspective projection
        projection_matrix = np.zeros((4, 4), dtype=float)
        projection_matrix[0, 0] = f / self.aspect_ratio
        projection_matrix[1, 1] = f
        projection_matrix[2, 2] = (self.far + self.near) / (self.near - self.far)
        projection_matrix[2, 3] = (2.0 * self.far * self.near) / (self.near - self.far)
        projection_matrix[3, 2] = -1.0

        return projection_matrix

    def project_point(self, point_3d: np.ndarray) -> Tuple[float, float, float]:
        """Project a 3D point to 2D normalized device coordinates.

        Args:
            point_3d: 3D point in world space [x, y, z]

        Returns:
            (x_ndc, y_ndc, depth) where:
            - x_ndc, y_ndc are in [-1, 1] (visible region)
            - depth is the z-coordinate in camera space (distance from camera)
        """
        # Convert to homogeneous coordinates
        point_homo = np.append(point_3d, 1.0)

        # Apply view-projection matrix
        clip_coords = self.view_projection_matrix @ point_homo

        # Perspective divide
        if abs(clip_coords[3]) < 1e-6:
            # Point at infinity or behind camera
            return (0.0, 0.0, float('inf'))

        ndc_x = clip_coords[0] / clip_coords[3]
        ndc_y = clip_coords[1] / clip_coords[3]
        ndc_z = clip_coords[2] / clip_coords[3]

        # Compute depth in camera space (for depth sorting and fog)
        camera_space = self.view_matrix @ point_homo
        depth = -camera_space[2]  # Negative Z is forward in camera space

        return (ndc_x, ndc_y, depth)

    def project_points(self, points_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Project multiple 3D points to NDC.

        Args:
            points_3d: Array of shape (N, 3) with 3D points

        Returns:
            Tuple of (ndc_coords, depths) where:
            - ndc_coords: array of shape (N, 2) with [x_ndc, y_ndc]
            - depths: array of shape (N,) with depth values
        """
        N = len(points_3d)
        ndc_coords = np.zeros((N, 2), dtype=float)
        depths = np.zeros(N, dtype=float)

        for i, point in enumerate(points_3d):
            x, y, d = self.project_point(point)
            ndc_coords[i] = [x, y]
            depths[i] = d

        return ndc_coords, depths

    def ndc_to_screen(self, ndc_coords: np.ndarray, width: int, height: int) -> np.ndarray:
        """Convert NDC coordinates to screen pixel coordinates.

        Args:
            ndc_coords: Array of shape (N, 2) with NDC coords in [-1, 1]
            width: Screen width in pixels
            height: Screen height in pixels

        Returns:
            Array of shape (N, 2) with screen coordinates [x_px, y_px]
        """
        # NDC [-1, 1] → [0, 1] → [0, width/height]
        # Note: Y-axis is flipped (NDC +Y is up, screen +Y is down)
        screen_coords = ndc_coords.copy()
        screen_coords[:, 0] = (ndc_coords[:, 0] + 1.0) * 0.5 * width
        screen_coords[:, 1] = (1.0 - ndc_coords[:, 1]) * 0.5 * height  # Y-flip

        return screen_coords

    def is_visible(self, ndc_x: float, ndc_y: float, depth: float) -> bool:
        """Check if a point is visible (within view frustum).

        Args:
            ndc_x: X coordinate in NDC
            ndc_y: Y coordinate in NDC
            depth: Depth in camera space

        Returns:
            True if point is visible
        """
        return (-1.0 <= ndc_x <= 1.0 and
                -1.0 <= ndc_y <= 1.0 and
                self.near <= depth <= self.far)

    def update_position(self, new_position: np.ndarray):
        """Update camera position and recompute matrices.

        Args:
            new_position: New camera position [x, y, z]
        """
        self.position = np.array(new_position, dtype=float)
        self.view_matrix = self._compute_view_matrix()
        self.view_projection_matrix = self.projection_matrix @ self.view_matrix

    def update_look_at(self, new_look_at: np.ndarray):
        """Update camera look-at point and recompute matrices.

        Args:
            new_look_at: New look-at point [x, y, z]
        """
        self.look_at = np.array(new_look_at, dtype=float)
        self.view_matrix = self._compute_view_matrix()
        self.view_projection_matrix = self.projection_matrix @ self.view_matrix

    @classmethod
    def from_cosmos_json(cls, camera_json: dict) -> 'Camera3D':
        """Construct Camera3D from cosmos JSON camera data.

        Args:
            camera_json: Camera dict from cosmos JSON

        Returns:
            Camera3D instance
        """
        return cls(
            position=camera_json['position'],
            look_at=camera_json['look_at'],
            up=camera_json['up'],
            fov_degrees=camera_json['fov_degrees'],
            aspect_ratio=camera_json['aspect_ratio'],
            near=camera_json['near'],
            far=camera_json['far']
        )


def depth_sort_objects(objects_with_depth: list) -> list:
    """Sort objects by depth for painter's algorithm (back-to-front rendering).

    Args:
        objects_with_depth: List of (obj, depth) tuples

    Returns:
        List of objects sorted back-to-front (largest depth first)
    """
    sorted_objects = sorted(objects_with_depth, key=lambda x: x[1], reverse=True)
    return [obj for obj, _ in sorted_objects]


def compute_perspective_size(base_size: float, depth: float, reference_depth: float = 10.0) -> float:
    """Compute perspective-scaled size based on depth.

    Objects farther away appear smaller.

    Args:
        base_size: Base object size
        depth: Distance from camera
        reference_depth: Depth at which size = base_size

    Returns:
        Perspective-scaled size
    """
    if depth <= 0:
        return base_size

    scale_factor = reference_depth / depth
    return base_size * scale_factor


def compute_depth_fog(depth: float, fog_start: float, fog_end: float) -> float:
    """Compute fog factor based on depth (linear fog).

    Args:
        depth: Distance from camera
        fog_start: Depth where fog begins
        fog_end: Depth where fog is fully opaque

    Returns:
        Fog factor in [0, 1] where 0 = no fog, 1 = full fog
    """
    if depth <= fog_start:
        return 0.0
    if depth >= fog_end:
        return 1.0

    return (depth - fog_start) / (fog_end - fog_start)


def compute_viewport_coverage(galaxy_positions: list, camera: Camera3D,
                               width: int = 1920, height: int = 1080,
                               grid_size: int = 8) -> dict:
    """Measure uniformity of galaxy distribution in viewport.

    Divides viewport into a grid and computes variance of galaxy counts
    per cell. Lower variance = more uniform distribution.

    Args:
        galaxy_positions: List of 3D galaxy center positions [x, y, z]
        camera: Camera3D instance for projection
        width: Viewport width in pixels
        height: Viewport height in pixels
        grid_size: Grid divisions per side (default 8x8 = 64 cells)

    Returns:
        dict with:
        - 'score': Grid Coverage Score in [0, 1] (higher = better)
        - 'grid_counts': 2D array of galaxy counts per cell
        - 'variance': Normalized variance of counts
        - 'mean_count': Mean galaxies per cell
    """
    # Initialize grid
    grid = np.zeros((grid_size, grid_size), dtype=int)
    visible_count = 0

    # Project galaxies and bin into grid
    for pos in galaxy_positions:
        ndc_x, ndc_y, depth = camera.project_point(np.array(pos))

        if not camera.is_visible(ndc_x, ndc_y, depth):
            continue

        visible_count += 1

        # Convert NDC to grid coordinates
        grid_x = int((ndc_x + 1.0) * 0.5 * grid_size)
        grid_y = int((ndc_y + 1.0) * 0.5 * grid_size)

        # Clamp to grid bounds
        grid_x = np.clip(grid_x, 0, grid_size - 1)
        grid_y = np.clip(grid_y, 0, grid_size - 1)

        grid[grid_y, grid_x] += 1

    # Compute statistics
    mean_count = visible_count / (grid_size * grid_size)

    if mean_count == 0:
        # No visible galaxies
        return {
            'score': 0.0,
            'grid_counts': grid,
            'variance': 0.0,
            'mean_count': 0.0
        }

    # Normalized variance: σ² / μ²
    variance = np.var(grid) / (mean_count ** 2 + 1e-6)

    # Score: 1 / (1 + variance) so perfect uniformity → 1.0
    score = 1.0 / (1.0 + variance)

    return {
        'score': score,
        'grid_counts': grid,
        'variance': variance,
        'mean_count': mean_count
    }


def detect_empty_regions(galaxy_positions: list, camera: Camera3D,
                         width: int = 1920, height: int = 1080,
                         grid_size: int = 8) -> dict:
    """Find contiguous empty areas in viewport using flood fill.

    Uses connected component analysis to identify empty regions.
    Large empty regions indicate poor distribution.

    Args:
        galaxy_positions: List of 3D galaxy center positions [x, y, z]
        camera: Camera3D instance for projection
        width: Viewport width in pixels
        height: Viewport height in pixels
        grid_size: Grid divisions per side

    Returns:
        dict with:
        - 'largest_empty_pct': Percentage of viewport occupied by largest empty region
        - 'num_empty_regions': Number of contiguous empty regions
        - 'empty_cells': Total number of empty cells
    """
    # Create binary grid (1 = has galaxy, 0 = empty)
    binary_grid = np.zeros((grid_size, grid_size), dtype=bool)

    for pos in galaxy_positions:
        ndc_x, ndc_y, depth = camera.project_point(np.array(pos))

        if not camera.is_visible(ndc_x, ndc_y, depth):
            continue

        grid_x = int((ndc_x + 1.0) * 0.5 * grid_size)
        grid_y = int((ndc_y + 1.0) * 0.5 * grid_size)

        grid_x = np.clip(grid_x, 0, grid_size - 1)
        grid_y = np.clip(grid_y, 0, grid_size - 1)

        binary_grid[grid_y, grid_x] = True

    # Flood fill to find connected components (empty regions)
    visited = np.zeros_like(binary_grid, dtype=bool)
    empty_regions = []

    def flood_fill(start_y, start_x):
        """4-connected flood fill to measure region size."""
        stack = [(start_y, start_x)]
        size = 0

        while stack:
            y, x = stack.pop()

            if y < 0 or y >= grid_size or x < 0 or x >= grid_size:
                continue
            if visited[y, x] or binary_grid[y, x]:
                continue

            visited[y, x] = True
            size += 1

            # Add 4-connected neighbors
            stack.extend([(y-1, x), (y+1, x), (y, x-1), (y, x+1)])

        return size

    # Find all empty regions
    for y in range(grid_size):
        for x in range(grid_size):
            if not binary_grid[y, x] and not visited[y, x]:
                region_size = flood_fill(y, x)
                if region_size > 0:
                    empty_regions.append(region_size)

    total_cells = grid_size * grid_size
    empty_cells = int(np.sum(~binary_grid))

    if len(empty_regions) == 0:
        largest_empty_pct = 0.0
    else:
        largest_empty_pct = (max(empty_regions) / total_cells) * 100.0

    return {
        'largest_empty_pct': largest_empty_pct,
        'num_empty_regions': len(empty_regions),
        'empty_cells': empty_cells
    }


def compute_clustering_metric(galaxy_positions: list, camera: Camera3D,
                               width: int = 1920, height: int = 1080) -> dict:
    """Detect visual clustering in screen space using Nearest Neighbor Index.

    The NNI compares observed nearest neighbor distances to expected
    distances for a random distribution. Values < 1 indicate clustering,
    values > 1 indicate dispersion.

    Args:
        galaxy_positions: List of 3D galaxy center positions [x, y, z]
        camera: Camera3D instance for projection
        width: Viewport width in pixels
        height: Viewport height in pixels

    Returns:
        dict with:
        - 'nni': Nearest Neighbor Index (0.9-1.3 is good)
        - 'mean_nn_distance': Mean nearest neighbor distance in pixels
        - 'expected_distance': Expected distance for random distribution
    """
    # Project to screen space
    screen_positions = []

    for pos in galaxy_positions:
        ndc_x, ndc_y, depth = camera.project_point(np.array(pos))

        if not camera.is_visible(ndc_x, ndc_y, depth):
            continue

        # Convert to pixel coordinates
        screen_x = (ndc_x + 1.0) * 0.5 * width
        screen_y = (1.0 - ndc_y) * 0.5 * height

        screen_positions.append([screen_x, screen_y])

    if len(screen_positions) < 2:
        # Not enough galaxies for clustering analysis
        return {
            'nni': 1.0,
            'mean_nn_distance': 0.0,
            'expected_distance': 0.0
        }

    screen_positions = np.array(screen_positions)
    n = len(screen_positions)

    # Compute nearest neighbor distances
    nn_distances = []

    for i in range(n):
        min_dist = float('inf')
        for j in range(n):
            if i != j:
                dist = np.linalg.norm(screen_positions[i] - screen_positions[j])
                min_dist = min(min_dist, dist)
        nn_distances.append(min_dist)

    mean_nn_distance = np.mean(nn_distances)

    # Expected distance for random distribution
    # E[d] = 0.5 / sqrt(density)
    viewport_area = width * height
    density = n / viewport_area
    expected_distance = 0.5 / np.sqrt(density + 1e-6)

    # Nearest Neighbor Index
    nni = mean_nn_distance / (expected_distance + 1e-6)

    return {
        'nni': nni,
        'mean_nn_distance': mean_nn_distance,
        'expected_distance': expected_distance
    }


def compute_depth_distribution(galaxy_positions: list, camera: Camera3D) -> dict:
    """Ensure full 3D depth range is used for visual richness.

    Args:
        galaxy_positions: List of 3D galaxy center positions [x, y, z]
        camera: Camera3D instance for projection

    Returns:
        dict with:
        - 'utilization': Fraction of depth range used (0-1)
        - 'variance': Normalized variance of depth distribution
        - 'mean_depth': Mean depth of visible galaxies
    """
    depths = []

    for pos in galaxy_positions:
        ndc_x, ndc_y, depth = camera.project_point(np.array(pos))

        if camera.is_visible(ndc_x, ndc_y, depth):
            depths.append(depth)

    if len(depths) == 0:
        return {
            'utilization': 0.0,
            'variance': 0.0,
            'mean_depth': 0.0
        }

    depths = np.array(depths)

    # Depth range utilization
    depth_range = camera.far - camera.near
    used_range = np.max(depths) - np.min(depths)
    utilization = used_range / (depth_range + 1e-6)

    # Normalized variance
    mean_depth = np.mean(depths)
    variance = np.std(depths) / (used_range + 1e-6)

    return {
        'utilization': utilization,
        'variance': variance,
        'mean_depth': mean_depth
    }
