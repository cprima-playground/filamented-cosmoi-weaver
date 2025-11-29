"""
Interactive universe map simulation using Pymunk physics.

Real-time interactive visualization with mouse and keyboard controls.
"""

import pygame
import pymunk
import sys
from typing import Optional
from universe_pymunk import UniverseCluster, create_universes
from forces import ForceParams, apply_all_forces
from renderer import PygameRenderer, export_svg


class InteractiveSimulation:
    """Main interactive simulation controller."""

    def __init__(
        self,
        n_universes: int = 6,
        dots_per_uni: int = 100,
        width: int = 800,
        height: int = 800,
        seed: int = 1,
    ):
        """
        Initialize interactive simulation.

        Args:
            n_universes: Number of universes to create
            dots_per_uni: Particles per universe
            width: Window width
            height: Window height
            seed: Random seed for reproducibility
        """
        # Physics setup
        self.space = pymunk.Space()
        self.space.gravity = (0, 0)
        self.space.damping = 0.9

        # Create universes
        self.universes = create_universes(
            self.space,
            n_universes=n_universes,
            dots_per_uni=dots_per_uni,
            center_radius=100.0,
            seed=seed,
        )

        # Force parameters (balanced for stable simulation)
        self.force_params = ForceParams(
            coulomb_strength=0.4,
            cohesion_strength=1.2,
            boundary_strength=0.3,
            boundary_radius=200.0,
        )

        # Renderer
        self.renderer = PygameRenderer(width, height, scale=2.0)

        # Interaction state
        self.selected_universe: Optional[UniverseCluster] = None
        self.mouse_joint: Optional[pymunk.Constraint] = None
        self.mouse_body = self.space.static_body

        # Simulation state
        self.paused = False
        self.running = True
        self.dt = 1.0 / 60.0

    def handle_events(self) -> None:
        """Process user input events."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                self._handle_keypress(event.key)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                self._handle_mouse_down(event.pos)

            elif event.type == pygame.MOUSEBUTTONUP:
                self._handle_mouse_up()

            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event.pos)

    def _handle_keypress(self, key: int) -> None:
        """Handle keyboard input."""
        if key == pygame.K_ESCAPE:
            self.running = False

        elif key == pygame.K_SPACE:
            self.paused = not self.paused
            print(f"Simulation {'paused' if self.paused else 'resumed'}")

        elif key == pygame.K_s:
            # Export SVG
            export_svg(self.universes, "snapshot.svg")

        elif key == pygame.K_a:
            # Add particle to selected universe
            if self.selected_universe:
                self.selected_universe.add_particle(self.space)
                print(f"Added particle to universe {self.selected_universe.universe_id}")

        elif key == pygame.K_d:
            # Remove particle from selected universe
            if self.selected_universe:
                if self.selected_universe.remove_particle(self.space):
                    print(f"Removed particle from universe {self.selected_universe.universe_id}")
                else:
                    print(f"Universe {self.selected_universe.universe_id} is empty")

        elif key == pygame.K_EQUALS or key == pygame.K_PLUS:
            # Increase cohesion force
            self.force_params.cohesion_strength *= 1.1
            print(f"Cohesion strength: {self.force_params.cohesion_strength:.1f}")

        elif key == pygame.K_MINUS:
            # Decrease cohesion force
            self.force_params.cohesion_strength *= 0.9
            print(f"Cohesion strength: {self.force_params.cohesion_strength:.1f}")

        elif key == pygame.K_LEFTBRACKET:
            # Decrease repulsion
            self.force_params.coulomb_strength *= 0.9
            print(f"Repulsion strength: {self.force_params.coulomb_strength:.1f}")

        elif key == pygame.K_RIGHTBRACKET:
            # Increase repulsion
            self.force_params.coulomb_strength *= 1.1
            print(f"Repulsion strength: {self.force_params.coulomb_strength:.1f}")

    def _handle_mouse_down(self, screen_pos: tuple) -> None:
        """Handle mouse button down."""
        # Convert screen to physics coordinates
        physics_pos = self._screen_to_physics(screen_pos)

        # Find clicked universe
        for universe in self.universes:
            distance = (universe.center_body.position - physics_pos).length
            if distance < 30:  # Click radius
                self.selected_universe = universe
                print(f"Selected universe {universe.universe_id}")

                # Create joint for dragging
                self.mouse_joint = pymunk.PivotJoint(
                    self.mouse_body,
                    universe.center_body,
                    physics_pos,
                    (0, 0),
                )
                self.mouse_joint.max_force = 10000
                self.space.add(self.mouse_joint)
                break

    def _handle_mouse_up(self) -> None:
        """Handle mouse button up."""
        if self.mouse_joint:
            self.space.remove(self.mouse_joint)
            self.mouse_joint = None

    def _handle_mouse_motion(self, screen_pos: tuple) -> None:
        """Handle mouse motion (dragging)."""
        if self.mouse_joint:
            physics_pos = self._screen_to_physics(screen_pos)
            self.mouse_joint.anchor_a = physics_pos

    def _screen_to_physics(self, screen_pos: tuple) -> pymunk.Vec2d:
        """Convert screen coordinates to physics coordinates."""
        x, y = screen_pos
        physics_x = (x - self.renderer.width / 2) / self.renderer.scale
        physics_y = -(y - self.renderer.height / 2) / self.renderer.scale
        return pymunk.Vec2d(physics_x, physics_y)

    def update_physics(self) -> None:
        """Update physics simulation one step."""
        if not self.paused:
            # Apply forces
            apply_all_forces(self.universes, self.force_params)

            # Step simulation
            self.space.step(self.dt)

    def render(self) -> float:
        """Render current state and return FPS."""
        fps = self.renderer.tick(60)
        self.renderer.render(self.universes, fps, show_info=True)
        return fps

    def run(self) -> None:
        """Main simulation loop."""
        print("Interactive Universe Map - Pymunk Physics")
        print("\nControls:")
        print("  Mouse: Click and drag universe centers")
        print("  [a/d]: Add/Remove particles from selected universe")
        print("  [+/-]: Increase/Decrease cohesion strength")
        print("  [[ / ]]: Decrease/Increase repulsion strength")
        print("  [Space]: Pause/Resume")
        print("  [s]: Export SVG snapshot")
        print("  [ESC]: Quit")
        print("\nStarting simulation...")

        while self.running:
            self.handle_events()
            self.update_physics()
            self.render()

        self.renderer.quit()
        print("Simulation ended.")


def main():
    """Entry point for interactive simulation."""
    sim = InteractiveSimulation(
        n_universes=6,
        dots_per_uni=100,
        width=800,
        height=800,
        seed=1,
    )
    sim.run()


if __name__ == "__main__":
    main()
