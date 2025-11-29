"""
Animation adapters for different types of cosmic web animations.

Uses adapter pattern to support multiple animation types that can be composed:
- Physics-based (forces, velocities, damping)
- Orbital mechanics (circular orbits)
- Keyframe interpolation
- Procedural patterns (sine waves, spirals)
- Camera/viewport (zoom, pan, follow)
- Star properties (pulsing, twinkling)
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Dict, Any, Optional, List
import math


class AnimationAdapter(ABC):
    """
    Abstract base class for animation adapters.

    Animation adapters modify sim_state over time, updating positions,
    rotations, star properties, or camera/viewport settings.
    """

    def __init__(self):
        """Initialize adapter with default state."""
        self._time = 0.0
        self._duration = None
        self._enabled = True

    @abstractmethod
    def initialize(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any],
                   duration: float, fps: int, **kwargs) -> None:
        """
        Initialize adapter with cosmos data and simulation state.

        Called once before animation starts.

        Args:
            cosmos: Immutable cosmos data dict
            sim_state: Mutable simulation state dict
            duration: Total animation duration in seconds
            fps: Frames per second
            **kwargs: Adapter-specific parameters
        """
        pass

    @abstractmethod
    def update(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any],
               dt: float, frame_idx: int, total_frames: int) -> None:
        """
        Update simulation state for current frame.

        Called once per frame. Modifies sim_state in-place.

        Args:
            cosmos: Immutable cosmos data dict
            sim_state: Mutable simulation state dict
            dt: Time step (1/fps)
            frame_idx: Current frame index (0-based)
            total_frames: Total number of frames
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """
        Get human-readable name of this adapter.

        Returns:
            str: Adapter name (e.g., "Physics Simulation", "Orbital Motion")
        """
        pass

    @abstractmethod
    def get_description(self) -> str:
        """
        Get description of what this adapter does.

        Returns:
            str: Human-readable description
        """
        pass

    def reset(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any]) -> None:
        """
        Reset adapter to initial state for looping.

        Called when animation loops. Default implementation does nothing.
        Override if adapter needs custom reset logic.

        Args:
            cosmos: Immutable cosmos data dict
            sim_state: Mutable simulation state dict
        """
        self._time = 0.0

    def get_loop_params(self) -> Optional[Dict[str, Any]]:
        """
        Get parameters needed for perfect looping.

        Returns:
            dict or None: Loop parameters (e.g., period, phase)
                         None if adapter doesn't support perfect loops
        """
        return None

    def enable(self):
        """Enable this adapter."""
        self._enabled = True

    def disable(self):
        """Disable this adapter (it won't update sim_state)."""
        self._enabled = False

    def is_enabled(self) -> bool:
        """Check if adapter is enabled."""
        return self._enabled


class AdapterConfig:
    """Configuration for a single adapter instance."""

    def __init__(self, name: str, params: Optional[Dict[str, Any]] = None):
        self.name = name
        self.params = params or {}

    @classmethod
    def from_string(cls, spec: str):
        """
        Parse adapter specification string.

        Format: "adapter_name" or "adapter_name:param1=value1,param2=value2"

        Examples:
            "orbital" -> AdapterConfig("orbital", {})
            "orbital:frequency=2.0" -> AdapterConfig("orbital", {"frequency": 2.0})
            "camera:frequency=3.0,mode=zoom" -> AdapterConfig("camera", {"frequency": 3.0, "mode": "zoom"})
        """
        if ":" not in spec:
            return cls(spec, {})

        name, params_str = spec.split(":", 1)
        params = {}

        for param_pair in params_str.split(","):
            if "=" not in param_pair:
                continue
            key, value = param_pair.split("=", 1)
            key = key.strip()
            value = value.strip()

            # Try to parse as number
            try:
                if "." in value:
                    params[key] = float(value)
                else:
                    params[key] = int(value)
            except ValueError:
                # Keep as string
                params[key] = value

        return cls(name, params)


class AnimationPipeline:
    """
    Manages multiple animation adapters working together.

    Applies adapters in sequence, allowing composition of effects.
    """

    def __init__(self):
        self.adapters: List[AnimationAdapter] = []
        self.adapter_configs: List[Dict[str, Any]] = []

    def add_adapter(self, adapter: AnimationAdapter, config: Optional[Dict[str, Any]] = None):
        """Add adapter to pipeline with optional configuration."""
        self.adapters.append(adapter)
        self.adapter_configs.append(config or {})

    def initialize_all(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any],
                       duration: float, fps: int, **kwargs):
        """Initialize all adapters with optional parameters."""
        for i, adapter in enumerate(self.adapters):
            # Merge global kwargs with adapter-specific config
            # Adapter-specific params override global params
            adapter_params = {**kwargs, **self.adapter_configs[i]}
            adapter.initialize(cosmos, sim_state, duration, fps, **adapter_params)

    def update_all(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any],
                   dt: float, frame_idx: int, total_frames: int):
        """Update all enabled adapters in sequence."""
        for adapter in self.adapters:
            if adapter.is_enabled():
                adapter.update(cosmos, sim_state, dt, frame_idx, total_frames)

    def reset_all(self, cosmos: Dict[str, Any], sim_state: Dict[str, Any]):
        """Reset all adapters for looping."""
        for adapter in self.adapters:
            adapter.reset(cosmos, sim_state)

    def get_adapters(self) -> List[AnimationAdapter]:
        """Get list of all adapters."""
        return self.adapters

    def enable_adapter(self, name: str):
        """Enable adapter by name."""
        for adapter in self.adapters:
            if adapter.get_name() == name:
                adapter.enable()

    def disable_adapter(self, name: str):
        """Disable adapter by name."""
        for adapter in self.adapters:
            if adapter.get_name() == name:
                adapter.disable()

    def check_perfect_loop(self) -> bool:
        """Check if all enabled adapters support perfect looping."""
        for adapter in self.adapters:
            if not adapter.is_enabled():
                continue

            loop_params = adapter.get_loop_params()
            if loop_params is None:
                return False
            if not loop_params.get("loops_perfectly", False):
                return False

        return True

    def get_harmonic_info(self) -> Optional[Dict[str, Any]]:
        """
        Get information about harmonic loop composition.

        Returns dict with:
        - periods: List of individual adapter periods
        - frequencies: List of adapter frequencies
        - lcm_period: Least common multiple period (when all adapters align)
        - cycles_per_adapter: Number of cycles each adapter completes in LCM period
        """
        periods = []
        frequencies = []

        for adapter in self.adapters:
            if not adapter.is_enabled():
                continue

            loop_params = adapter.get_loop_params()
            if loop_params is None or not loop_params.get("loops_perfectly", False):
                return None

            period = loop_params.get("period", 1.0)
            freq = loop_params.get("frequency", 1.0)
            periods.append(period)
            frequencies.append(freq)

        if not periods:
            return None

        # Calculate LCM of all periods (as fractions of duration)
        # For harmonic motion, we need to find when all sine waves align
        # This happens at LCM of their periods
        lcm_period = self._calculate_lcm_periods(periods)

        cycles = [lcm_period / period for period in periods]

        return {
            "periods": periods,
            "frequencies": frequencies,
            "lcm_period": lcm_period,
            "cycles_per_adapter": cycles,
        }

    def _calculate_lcm_periods(self, periods: List[float]) -> float:
        """
        Calculate LCM of periods (in seconds).

        For rational periods, finds exact LCM.
        For irrational, approximates using fraction conversion.
        """
        if len(periods) == 0:
            return 0.0
        if len(periods) == 1:
            return periods[0]

        # Convert to fractions and find LCM
        # Approximate floats as fractions with denominator 1000
        from fractions import Fraction

        fractions = [Fraction(p).limit_denominator(1000) for p in periods]

        # LCM of fractions: lcm(numerators) / gcd(denominators)
        numerators = [f.numerator for f in fractions]
        denominators = [f.denominator for f in fractions]

        lcm_num = numerators[0]
        for num in numerators[1:]:
            lcm_num = (lcm_num * num) // math.gcd(lcm_num, num)

        gcd_den = denominators[0]
        for den in denominators[1:]:
            gcd_den = math.gcd(gcd_den, den)

        return float(Fraction(lcm_num, gcd_den))


class OrbitalAdapter(AnimationAdapter):
    """
    Orbital motion adapter - galaxies orbit around filament centers.

    Creates circular orbital paths with perfect loop support.
    """

    def __init__(self):
        super().__init__()
        self.orbital_speed = 1.0
        self.orbital_radius_scale = 1.0
        self.initial_states = []
        self.filament_centers = {}

    def initialize(self, cosmos, sim_state, duration, fps,
                   orbital_speed=1.0, orbital_radius_scale=1.0, frequency=None, **kwargs):
        """Initialize orbital parameters."""
        self._duration = duration
        # Support both 'frequency' and 'orbital_speed' (frequency takes precedence)
        self.orbital_speed = frequency if frequency is not None else orbital_speed
        self.orbital_radius_scale = orbital_radius_scale

        # Calculate filament centers (midpoint between cluster nodes)
        structure = cosmos["structure"]
        for filament in structure["filaments"]:
            cluster_a_id = filament["cluster_a"]
            cluster_b_id = filament["cluster_b"]

            # Find cluster node positions
            cluster_a = next(n for n in structure["cluster_nodes"] if n["id"] == cluster_a_id)
            cluster_b = next(n for n in structure["cluster_nodes"] if n["id"] == cluster_b_id)

            pos_a = np.array(cluster_a["position"])
            pos_b = np.array(cluster_b["position"])

            center = (pos_a + pos_b) / 2.0
            self.filament_centers[filament["id"]] = center

        # Store initial galaxy states (position and angle relative to filament center)
        # Build perpendicular basis for each filament for 3D orbits
        self.filament_bases = {}
        for filament in structure["filaments"]:
            filament_id = filament["id"]
            cluster_a_id = filament["cluster_a"]
            cluster_b_id = filament["cluster_b"]

            cluster_a = next(n for n in structure["cluster_nodes"] if n["id"] == cluster_a_id)
            cluster_b = next(n for n in structure["cluster_nodes"] if n["id"] == cluster_b_id)

            pos_a = np.array(cluster_a["position"])
            pos_b = np.array(cluster_b["position"])

            # Filament axis
            axis = pos_b - pos_a
            axis_len = np.linalg.norm(axis)
            if axis_len > 1e-6:
                axis = axis / axis_len
            else:
                axis = np.array([0.0, 0.0, 1.0])

            # Build perpendicular basis (for orbital plane)
            if abs(axis[0]) < 0.9:
                arbitrary = np.array([1.0, 0.0, 0.0])
            else:
                arbitrary = np.array([0.0, 1.0, 0.0])

            u_vec = arbitrary - np.dot(arbitrary, axis) * axis
            u_vec = u_vec / np.linalg.norm(u_vec)
            v_vec = np.cross(axis, u_vec)

            self.filament_bases[filament_id] = (u_vec, v_vec)

        self.initial_states = []
        for i, galaxy_data in enumerate(cosmos["galaxies"]):
            filament_id = galaxy_data["filament_id"]
            center = self.filament_centers[filament_id]
            u_vec, v_vec = self.filament_bases[filament_id]

            # Current position relative to center
            current_pos = sim_state["galaxies"][i]["position"]
            offset = current_pos - center

            # Project offset onto orbital plane (u, v basis)
            u_component = np.dot(offset, u_vec)
            v_component = np.dot(offset, v_vec)

            # Calculate initial angle and radius in orbital plane
            radius = np.sqrt(u_component**2 + v_component**2)
            if radius > 1e-6:
                angle = np.arctan2(v_component, u_component)
            else:
                angle = 0.0
                radius = 1.0  # Default radius if at center

            self.initial_states.append({
                "filament_id": filament_id,
                "center": center,
                "radius": radius * self.orbital_radius_scale,
                "initial_angle": angle,
            })

    def update(self, cosmos, sim_state, dt, frame_idx, total_frames):
        """Update galaxy positions along 3D orbital paths."""
        if not self._enabled:
            return

        # Calculate current time as fraction of duration
        t = self._time

        # Update each galaxy
        for i, initial in enumerate(self.initial_states):
            # Angular velocity: complete one orbit per duration
            angular_velocity = (2.0 * np.pi / self._duration) * self.orbital_speed

            # Current angle
            angle = initial["initial_angle"] + angular_velocity * t

            # Calculate new position in orbital plane
            radius = initial["radius"]
            center = initial["center"]
            filament_id = initial["filament_id"]
            u_vec, v_vec = self.filament_bases[filament_id]

            # Position in orbital plane (perpendicular to filament axis)
            offset = radius * (np.cos(angle) * u_vec + np.sin(angle) * v_vec)
            new_pos = center + offset

            # Update sim_state
            sim_state["galaxies"][i]["position"] = new_pos

            # Align rotation with orbit angle (pitch only for now)
            sim_state["galaxies"][i]["rotation"][0] = angle

        self._time += dt

    def get_name(self):
        return "Orbital Motion"

    def get_description(self):
        return f"Circular orbital motion around filament centers (speed={self.orbital_speed}x)"

    def get_loop_params(self):
        """Orbital motion supports perfect loops."""
        return {
            "loops_perfectly": True,
            "period": self._duration / self.orbital_speed,
            "type": "periodic",
            "frequency": self.orbital_speed,
        }

    def reset(self, cosmos, sim_state):
        """Reset time for perfect looping."""
        self._time = 0.0


class ProceduralAdapter(AnimationAdapter):
    """
    Procedural animation using mathematical patterns.

    Applies periodic wave functions to galaxy positions for perfect loops.
    Patterns: sine-wave, spiral, figure-eight, lissajous
    """

    def __init__(self):
        super().__init__()
        self.pattern = "sine-wave"
        self.amplitude = 1.0
        self.frequency = 1.0
        self.initial_positions = []

    def initialize(self, cosmos, sim_state, duration, fps,
                   pattern="sine-wave", amplitude=1.0, frequency=1.0, **kwargs):
        """Initialize procedural parameters."""
        self._duration = duration
        self.pattern = pattern
        self.amplitude = amplitude
        self.frequency = frequency

        # Store initial positions
        self.initial_positions = []
        for galaxy_state in sim_state["galaxies"]:
            self.initial_positions.append(galaxy_state["position"].copy())

    def _sine_wave(self, t_norm, galaxy_idx):
        """Sine wave pattern: oscillate along X and Y axes."""
        theta = 2.0 * np.pi * t_norm * self.frequency
        offset = self.amplitude * np.array([
            np.sin(theta),
            np.sin(theta + np.pi / 4)  # Phase offset for Y
        ])
        return offset

    def _spiral(self, t_norm, galaxy_idx):
        """Spiral pattern: circular motion with varying radius."""
        theta = 2.0 * np.pi * t_norm * self.frequency
        # Radius pulsates (but ends at same value for loop)
        radius_scale = 1.0 + 0.3 * np.sin(2.0 * np.pi * t_norm)
        offset = self.amplitude * radius_scale * np.array([
            np.cos(theta),
            np.sin(theta)
        ])
        return offset

    def _figure_eight(self, t_norm, galaxy_idx):
        """Figure-eight / lemniscate pattern."""
        theta = 2.0 * np.pi * t_norm * self.frequency
        # Lemniscate formula
        offset = self.amplitude * np.array([
            np.sin(theta),
            np.sin(theta) * np.cos(theta)
        ])
        return offset

    def _lissajous(self, t_norm, galaxy_idx):
        """Lissajous curve pattern with frequency ratios."""
        theta = 2.0 * np.pi * t_norm * self.frequency
        # Use different frequency ratios for X and Y
        a = 3  # X frequency ratio
        b = 2  # Y frequency ratio
        offset = self.amplitude * np.array([
            np.sin(a * theta),
            np.sin(b * theta)
        ])
        return offset

    def update(self, cosmos, sim_state, dt, frame_idx, total_frames):
        """Update galaxy positions using procedural patterns."""
        if not self._enabled:
            return

        # Normalized time [0, 1]
        t_norm = self._time / self._duration

        # Select pattern function
        pattern_funcs = {
            "sine-wave": self._sine_wave,
            "spiral": self._spiral,
            "figure-eight": self._figure_eight,
            "lissajous": self._lissajous,
        }

        pattern_func = pattern_funcs.get(self.pattern, self._sine_wave)

        # Update each galaxy
        for i, initial_pos in enumerate(self.initial_positions):
            offset = pattern_func(t_norm, i)
            new_pos = initial_pos + offset
            sim_state["galaxies"][i]["position"] = new_pos

            # Rotate based on pattern direction
            if np.linalg.norm(offset) > 0:
                angle = np.arctan2(offset[1], offset[0])
                sim_state["galaxies"][i]["rotation"] = angle

        self._time += dt

    def get_name(self):
        return "Procedural Animation"

    def get_description(self):
        return f"Procedural {self.pattern} pattern (amplitude={self.amplitude}, freq={self.frequency}x)"

    def get_loop_params(self):
        """Procedural patterns support perfect loops (periodic functions)."""
        return {
            "loops_perfectly": True,
            "period": self._duration / self.frequency,
            "type": "periodic",
            "pattern": self.pattern,
            "frequency": self.frequency,
        }

    def reset(self, cosmos, sim_state):
        """Reset time for perfect looping."""
        self._time = 0.0


class CameraAdapter(AnimationAdapter):
    """
    Camera/viewport animation adapter.

    Animates camera position (pan), zoom level, or follows galaxies.
    Modifies viewport transform for perfect loops.
    """

    def __init__(self):
        super().__init__()
        self.mode = "orbit"  # "orbit", "zoom", "pan", "follow"
        self.orbit_radius = 5.0
        self.orbit_center = np.array([0.0, 0.0])
        self.zoom_range = (1.0, 1.5)
        self.pan_path = None
        self.follow_galaxy_id = None
        self.frequency = 1.0

    def initialize(self, cosmos, sim_state, duration, fps,
                   camera_mode="orbit", orbit_radius=5.0, orbit_center=None,
                   zoom_range=(1.0, 1.5), follow_galaxy=None, frequency=1.0, mode=None, **kwargs):
        """Initialize camera parameters for 3D camera animation."""
        self._duration = duration
        # Support both 'camera_mode' and 'mode' parameters
        self.mode = mode if mode is not None else camera_mode
        self.orbit_radius = orbit_radius
        self.zoom_range = zoom_range
        self.follow_galaxy_id = follow_galaxy
        self.frequency = frequency

        # Default orbit center is origin in 3D
        if orbit_center is None:
            self.orbit_center = np.array([0.0, 0.0, 0.0])
        else:
            self.orbit_center = np.array(orbit_center)

        # Get initial camera position from cosmos
        self.initial_camera_pos = np.array(cosmos["camera"]["position"])
        self.initial_look_at = np.array(cosmos["camera"]["look_at"])

        # Initialize camera state in sim_state if not present
        if "camera" not in sim_state:
            sim_state["camera"] = {
                "position": self.initial_camera_pos.copy(),
                "look_at": self.initial_look_at.copy(),
            }

    def update(self, cosmos, sim_state, dt, frame_idx, total_frames):
        """Update 3D camera state."""
        if not self._enabled:
            return

        # Normalized time [0, 1] with frequency multiplier
        t_norm = (self._time / self._duration) * self.frequency

        if self.mode == "orbit":
            # Camera orbits around center point in 3D using spherical coordinates
            # Azimuthal angle (around Y-axis)
            theta = 2.0 * np.pi * t_norm

            # Keep elevation constant (or add variation for more complex motion)
            phi = np.pi / 3.0  # 60 degrees elevation from XZ plane

            # Spherical to Cartesian conversion
            camera_pos = self.orbit_center + self.orbit_radius * np.array([
                np.sin(phi) * np.cos(theta),  # X
                np.cos(phi),                   # Y (up)
                np.sin(phi) * np.sin(theta)    # Z
            ])

            sim_state["camera"]["position"] = camera_pos
            sim_state["camera"]["look_at"] = self.orbit_center.copy()

        elif self.mode == "zoom":
            # Zoom in and out smoothly along view direction
            zoom_min, zoom_max = self.zoom_range
            # Sine wave for smooth zoom (returns to start)
            zoom_factor = 0.5 + 0.5 * np.sin(2.0 * np.pi * t_norm - np.pi / 2)
            zoom_distance = zoom_min + (zoom_max - zoom_min) * zoom_factor

            # Move camera along direction from look_at to camera
            direction = self.initial_camera_pos - self.initial_look_at
            direction_norm = np.linalg.norm(direction)
            if direction_norm > 0:
                direction = direction / direction_norm
                sim_state["camera"]["position"] = self.initial_look_at + direction * zoom_distance

        elif self.mode == "pan":
            # Circular pan in XZ plane
            pan_radius = 3.0
            theta = 2.0 * np.pi * t_norm
            camera_pos = self.orbit_center + pan_radius * np.array([
                np.cos(theta),  # X
                self.initial_camera_pos[1],  # Keep Y constant
                np.sin(theta)   # Z
            ])
            sim_state["camera"]["position"] = camera_pos
            sim_state["camera"]["look_at"] = self.orbit_center.copy()

        elif self.mode == "follow":
            # Follow a specific galaxy
            if self.follow_galaxy_id is not None and self.follow_galaxy_id < len(sim_state["galaxies"]):
                galaxy_pos = sim_state["galaxies"][self.follow_galaxy_id]["position"]
                # Maintain offset from galaxy
                offset = self.initial_camera_pos - self.initial_look_at
                sim_state["camera"]["position"] = galaxy_pos + offset
                sim_state["camera"]["look_at"] = galaxy_pos.copy()

        self._time += dt

    def get_name(self):
        return "Camera Animation"

    def get_description(self):
        return f"Camera {self.mode} animation"

    def get_loop_params(self):
        """Camera animations support perfect loops (periodic motion)."""
        if self.mode == "follow":
            # Follow mode depends on what the galaxy does
            return None
        return {
            "loops_perfectly": True,
            "period": self._duration / self.frequency,
            "type": "periodic",
            "mode": self.mode,
            "frequency": self.frequency,
        }

    def reset(self, cosmos, sim_state):
        """Reset time for perfect looping."""
        self._time = 0.0


class PhysicsAdapter(AnimationAdapter):
    """
    Physics-based animation using forces, velocities, and damping.

    This adapter replicates the current hardcoded physics from animate_cosmos.py.
    """

    def __init__(self):
        super().__init__()
        self.force_params = {}
        self.damping = 0.98
        self.angular_damping = 0.99
        self.enable_drift = True
        self.enable_rotation = True
        self.rng = None
        self.field_size = None

    def initialize(self, cosmos, sim_state, duration, fps,
                   filament_attraction=10.0, cluster_gravity=5.0,
                   galaxy_repulsion=50.0, damping=0.98,
                   angular_damping=0.99, mode="drift+rotation",
                   seed=None, **kwargs):
        """Initialize physics parameters."""
        self._duration = duration
        self.force_params = {
            "filament_attraction": filament_attraction,
            "cluster_gravity": cluster_gravity,
            "galaxy_repulsion": galaxy_repulsion,
        }
        self.damping = damping
        self.angular_damping = angular_damping
        self.enable_drift = "drift" in mode
        self.enable_rotation = "rotation" in mode
        self.rng = np.random.default_rng(seed)
        self.field_size = cosmos["structure"]["field_size"]

    def update(self, cosmos, sim_state, dt, frame_idx, total_frames):
        """Update physics simulation."""
        if not self._enabled:
            return

        if self.enable_drift:
            from simulator import apply_forces, integrate_positions
            apply_forces(sim_state, cosmos, self.force_params)
            integrate_positions(sim_state, dt, self.damping,
                              field_size=self.field_size)

        if self.enable_rotation:
            from simulator import integrate_rotations
            integrate_rotations(sim_state, dt, self.angular_damping, self.rng)

        self._time += dt

    def get_name(self):
        return "Physics Simulation"

    def get_description(self):
        parts = []
        if self.enable_drift:
            parts.append("force-based drift")
        if self.enable_rotation:
            parts.append("rotation")
        return f"Physics-based animation with {' + '.join(parts)}"

    def get_loop_params(self):
        # Physics doesn't naturally loop - would need special handling
        return None


# Adapter registry
ANIMATION_ADAPTERS = {
    "physics": PhysicsAdapter,
    "orbital": OrbitalAdapter,
    "procedural": ProceduralAdapter,
    "camera": CameraAdapter,
}


def get_animation_adapter(name: str) -> AnimationAdapter:
    """
    Get animation adapter instance by name.

    Args:
        name: Adapter name ("physics", "orbital", etc.)

    Returns:
        AnimationAdapter instance

    Raises:
        ValueError: If adapter not found
    """
    if name not in ANIMATION_ADAPTERS:
        available = ", ".join(ANIMATION_ADAPTERS.keys())
        raise ValueError(
            f"Unknown adapter: {name}. Available: {available}"
        )

    adapter_class = ANIMATION_ADAPTERS[name]
    return adapter_class()


def list_animation_adapters() -> List[str]:
    """Get list of available adapter names."""
    return list(ANIMATION_ADAPTERS.keys())


def describe_animation_adapters() -> Dict[str, str]:
    """Get descriptions of all adapters."""
    descriptions = {}
    for name, adapter_class in ANIMATION_ADAPTERS.items():
        adapter = adapter_class()
        descriptions[name] = adapter.get_description()
    return descriptions
