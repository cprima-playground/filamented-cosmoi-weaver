"""
CosmicWeb class for generating cosmic web structure.

Creates cluster nodes distributed in 3D space using Fibonacci sphere,
filaments connecting them, and places galaxies along the filaments.
"""

import numpy as np
from galaxy import Galaxy
from space_filling import fibonacci_sphere


class CosmicWeb:
    """Cosmic web structure with clusters, filaments, and galaxies."""

    def __init__(
        self,
        n_clusters=3,
        n_galaxies=12,
        stars_per_galaxy=300,
        field_size=10.0,
        seed=42,
        # New parameters for improved distribution (backward compatible)
        filament_mode='knn',  # 'loop' for old behavior, 'knn' for k-nearest neighbors
        filament_k=2,  # Number of nearest neighbors for knn mode
        along_filament_mode='stratified',  # 'uniform' for old behavior, 'stratified' for improved
        perpendicular_mode='uniform_radial',  # 'gaussian' for old behavior, 'uniform_radial' for improved
        filament_thickness=0.5,  # Perpendicular offset range
    ):
        """
        Initialize cosmic web structure.

        Args:
            n_clusters: Number of cluster nodes (default: 3)
            n_galaxies: Total number of galaxies (default: 12)
            stars_per_galaxy: Stars per galaxy
            field_size: Size of the cosmic field
            seed: Random seed for reproducibility
            filament_mode: 'loop' for closed loop, 'knn' for k-nearest neighbors
            filament_k: Number of nearest neighbors per cluster (for knn mode)
            along_filament_mode: 'uniform' or 'stratified' sampling
            perpendicular_mode: 'gaussian' or 'uniform_radial' distribution
            filament_thickness: Maximum perpendicular offset from filament
        """
        self.rng = np.random.default_rng(seed)
        self.field_size = field_size
        self.n_clusters = n_clusters
        self.n_galaxies = n_galaxies
        self.stars_per_galaxy = stars_per_galaxy
        self.filament_mode = filament_mode
        self.filament_k = filament_k
        self.along_filament_mode = along_filament_mode
        self.perpendicular_mode = perpendicular_mode
        self.filament_thickness = filament_thickness

        # Generate structure
        self.cluster_nodes = self._generate_clusters()
        self.filaments = self._generate_filaments()
        self.galaxies = self._place_galaxies()

    def _generate_clusters(self):
        """
        Generate cluster node positions in 3D space.

        Uses Fibonacci sphere distribution for even spacing without clustering,
        then adds organic variation in radius.

        Returns:
            Array of shape (n_clusters, 3) with cluster positions [x, y, z]
        """
        # Use Fibonacci sphere for even distribution on sphere
        base_radius = self.field_size * 0.7
        cluster_positions = fibonacci_sphere(self.n_clusters, radius=base_radius)

        # Add radial variation for organic feel (push some clusters in/out)
        for i in range(self.n_clusters):
            direction = cluster_positions[i] / np.linalg.norm(cluster_positions[i])
            radius_variation = self.rng.uniform(0.7, 1.3)
            cluster_positions[i] = direction * (base_radius * radius_variation)

        return cluster_positions

    def _generate_filaments(self):
        """
        Generate filament edges connecting cluster nodes.

        Supports two modes:
        - 'loop': Simple closed loop through all clusters (old behavior)
        - 'knn': k-nearest neighbor connections for better spatial coverage

        Returns:
            List of (start, end) tuples for each filament
        """
        if self.filament_mode == 'loop':
            return self._generate_filaments_loop()
        elif self.filament_mode == 'knn':
            return self._generate_filaments_knn()
        else:
            raise ValueError(f"Unknown filament_mode: {self.filament_mode}")

    def _generate_filaments_loop(self):
        """Generate filaments as a closed loop (original algorithm)."""
        filaments = []
        for i in range(self.n_clusters):
            j = (i + 1) % self.n_clusters
            start = self.cluster_nodes[i]
            end = self.cluster_nodes[j]
            filaments.append((start, end))
        return filaments

    def _generate_filaments_knn(self):
        """
        Generate filaments using k-nearest neighbor connections.

        Each cluster connects to its k nearest neighbors, creating a
        web-like structure with better spatial coverage than a simple loop.

        Returns:
            List of (start, end) tuples for each filament
        """
        edges = set()

        for i in range(self.n_clusters):
            # Compute distances to all other clusters
            distances = []
            for j in range(self.n_clusters):
                if i != j:
                    dist = np.linalg.norm(self.cluster_nodes[i] - self.cluster_nodes[j])
                    distances.append((dist, j))

            # Sort by distance and connect to k nearest
            distances.sort()
            for _, j in distances[:self.filament_k]:
                # Store edges as sorted tuples to avoid duplicates
                edge = tuple(sorted([i, j]))
                edges.add(edge)

        # Convert edge indices to position tuples
        filaments = []
        for i, j in edges:
            filaments.append((self.cluster_nodes[i], self.cluster_nodes[j]))

        return filaments

    def _place_galaxies(self):
        """
        Place galaxies along filaments in 3D space.

        Distributes galaxies evenly across filaments with:
        - Position along filament (stratified or uniform)
        - Perpendicular offset (uniform radial or Gaussian)
        - Proper handling of remainder galaxies

        Returns:
            List of Galaxy objects
        """
        galaxies = []

        # Distribute galaxies across filaments (handle remainder properly)
        base_per_filament = self.n_galaxies // len(self.filaments)
        remainder = self.n_galaxies % len(self.filaments)

        for filament_id, (start, end) in enumerate(self.filaments):
            # First 'remainder' filaments get +1 galaxy
            n_on_filament = base_per_filament + (1 if filament_id < remainder else 0)

            # Place galaxies on this filament
            for i in range(n_on_filament):
                # Position along filament
                if self.along_filament_mode == 'stratified':
                    t = self._stratified_sample_t(i, n_on_filament)
                else:  # 'uniform'
                    t = self.rng.uniform(0.1, 0.9)

                base = (1 - t) * start + t * end

                # Perpendicular offset for filament thickness
                offset_vec = self._compute_perpendicular_offset(start, end)
                center = base + offset_vec

                # Create galaxy
                galaxy = Galaxy(
                    center=center,
                    filament_id=filament_id,
                    num_stars=self.stars_per_galaxy,
                    rng=self.rng,
                )
                galaxies.append(galaxy)

        return galaxies

    def _stratified_sample_t(self, index, total_on_filament):
        """
        Stratified sampling along filament parameter t.

        Divides [0.1, 0.9] into equal segments and samples within each.
        Prevents clustering by ensuring even spacing.

        Args:
            index: Galaxy index on this filament (0 to total_on_filament-1)
            total_on_filament: Total number of galaxies on this filament

        Returns:
            t value in [0.1, 0.9]
        """
        if total_on_filament == 1:
            # Single galaxy: place at midpoint
            return 0.5

        # Segment size
        segment_size = 0.8 / total_on_filament

        # Base position for this segment
        t_base = 0.1 + index * segment_size

        # Add jitter within segment (0.2 to 0.8 of segment size)
        jitter_factor = self.rng.uniform(0.2, 0.8)
        t_jitter = jitter_factor * segment_size

        # Clamp to valid range
        t = np.clip(t_base + t_jitter, 0.1, 0.9)

        return t

    def _compute_perpendicular_offset(self, start, end):
        """
        Compute perpendicular offset from filament centerline.

        Supports two modes:
        - 'gaussian': Gaussian distribution (old behavior, clusters at center)
        - 'uniform_radial': Uniform distribution in circular disk (even thickness)

        Args:
            start: Filament start position [x, y, z]
            end: Filament end position [x, y, z]

        Returns:
            Offset vector perpendicular to filament direction
        """
        # Get filament direction
        direction = end - start
        direction_norm = np.linalg.norm(direction)
        if direction_norm > 0:
            direction /= direction_norm
        else:
            return np.zeros(3)

        # Build perpendicular basis
        if abs(direction[0]) < 0.9:
            arbitrary = np.array([1.0, 0.0, 0.0])
        else:
            arbitrary = np.array([0.0, 1.0, 0.0])

        perp1 = arbitrary - np.dot(arbitrary, direction) * direction
        perp1 /= np.linalg.norm(perp1)
        perp2 = np.cross(direction, perp1)

        # Sample offset based on mode
        if self.perpendicular_mode == 'gaussian':
            # Gaussian distribution (clusters near center)
            offset_dist = self.rng.normal(0.0, self.filament_thickness)
            offset_angle = self.rng.uniform(0, 2 * np.pi)
        else:  # 'uniform_radial'
            # Uniform distribution in circular disk
            # Use sqrt for uniform area sampling
            r = np.sqrt(self.rng.uniform(0, self.filament_thickness ** 2))
            offset_angle = self.rng.uniform(0, 2 * np.pi)
            offset_dist = r

        # Construct offset vector
        offset_vec = offset_dist * (np.cos(offset_angle) * perp1 + np.sin(offset_angle) * perp2)

        return offset_vec

    def get_all_star_positions(self):
        """
        Get positions of all stars from all galaxies in 3D space.

        Returns:
            Tuple of (positions, filament_ids) where:
            - positions: array of shape (total_stars, 3) with [x, y, z]
            - filament_ids: array of filament IDs for coloring
        """
        all_positions = []
        all_filament_ids = []

        for galaxy in self.galaxies:
            positions = galaxy.get_star_positions()
            all_positions.append(positions)
            all_filament_ids.extend([galaxy.filament_id] * len(positions))

        return np.vstack(all_positions), np.array(all_filament_ids)

    def __repr__(self):
        return (
            f"CosmicWeb(clusters={self.n_clusters}, galaxies={len(self.galaxies)}, "
            f"total_stars={len(self.galaxies) * self.stars_per_galaxy})"
        )
