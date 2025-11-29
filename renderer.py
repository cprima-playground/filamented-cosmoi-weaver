"""
Rendering functionality for universe visualization.

Supports both real-time Pygame rendering and SVG export.
"""

import pygame
import xml.etree.ElementTree as ET
import numpy as np
from typing import List, Tuple
from universe_pymunk import UniverseCluster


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

# Convert hex to RGB tuples for Pygame
SOLARIZED_RGB = [
    tuple(int(color[i:i+2], 16) for i in (1, 3, 5))
    for color in SOLARIZED_PALETTE
]


class PygameRenderer:
    """Real-time renderer using Pygame."""

    def __init__(self, width: int = 800, height: int = 800, scale: float = 2.0):
        """
        Initialize Pygame renderer.

        Args:
            width: Window width in pixels
            height: Window height in pixels
            scale: Scaling factor (physics units to pixels)
        """
        pygame.init()
        self.width = width
        self.height = height
        self.scale = scale
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Universe Map - Pymunk Physics")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)

    def to_screen(self, physics_pos: Tuple[float, float]) -> Tuple[int, int]:
        """Convert physics coordinates to screen coordinates."""
        x, y = physics_pos
        screen_x = int(self.width / 2 + x * self.scale)
        screen_y = int(self.height / 2 - y * self.scale)  # Flip Y axis
        return (screen_x, screen_y)

    def render(
        self,
        universes: List[UniverseCluster],
        fps: float = 60.0,
        show_info: bool = True,
    ) -> None:
        """
        Render one frame.

        Args:
            universes: List of universe clusters to render
            fps: Current FPS for display
            show_info: Whether to show info overlay
        """
        # Black background
        self.screen.fill((0, 0, 0))

        # Draw particles
        for universe in universes:
            color = SOLARIZED_RGB[universe.universe_id % len(SOLARIZED_RGB)]

            for particle in universe.particles:
                screen_pos = self.to_screen(particle.position)
                pygame.draw.circle(self.screen, color, screen_pos, 3)

            # Draw universe center (optional, for debugging)
            # center_pos = self.to_screen(universe.center_body.position)
            # pygame.draw.circle(self.screen, (100, 100, 100), center_pos, 5, 1)

        # Draw info overlay
        if show_info:
            total_particles = sum(len(u.particles) for u in universes)
            info_text = f"FPS: {fps:.1f} | Particles: {total_particles} | Universes: {len(universes)}"
            text_surface = self.font.render(info_text, True, (200, 200, 200))
            self.screen.blit(text_surface, (10, 10))

            # Controls hint
            controls = "Controls: [+/-] Forces | [a/d] Add/Remove | [s] Save SVG | [Space] Pause | [ESC] Quit"
            controls_surface = self.font.render(controls, True, (150, 150, 150))
            self.screen.blit(controls_surface, (10, self.height - 30))

        pygame.display.flip()

    def tick(self, target_fps: int = 60) -> float:
        """
        Tick the clock and return actual FPS.

        Args:
            target_fps: Target frames per second

        Returns:
            Actual FPS
        """
        self.clock.tick(target_fps)
        return self.clock.get_fps()

    def quit(self) -> None:
        """Clean up Pygame."""
        pygame.quit()


def export_svg(
    universes: List[UniverseCluster],
    filename: str = "universes_pymunk.svg",
    width: int = 800,
    height: int = 800,
    padding: float = 0.1,
) -> None:
    """
    Export current universe state to SVG.

    Args:
        universes: List of universe clusters
        filename: Output filename
        width: SVG width in pixels
        height: SVG height in pixels
        padding: Padding as fraction of total size
    """
    # Collect all positions
    all_positions = []
    universe_ids = []

    for universe in universes:
        for particle in universe.particles:
            all_positions.append([particle.position.x, particle.position.y])
            universe_ids.append(universe.universe_id)

    if not all_positions:
        print("No particles to export")
        return

    pos = np.array(all_positions)
    ids = np.array(universe_ids)

    # Calculate bounds
    x = pos[:, 0]
    y = pos[:, 1]
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    dx = xmax - xmin
    dy = ymax - ymin
    scale = max(dx, dy) + 1e-9

    # Create SVG root
    root = ET.Element(
        "svg",
        width=str(width),
        height=str(height),
        viewBox=f"0 0 {width} {height}",
        xmlns="http://www.w3.org/2000/svg",
    )

    radius_px = 3

    # Add circles
    for (px, py), u in zip(pos, ids):
        # Normalize to [0, 1]
        nx = (px - xmin) / scale
        ny = (py - ymin) / scale

        # Apply padding
        nx = padding + nx * (1 - 2 * padding)
        ny = padding + ny * (1 - 2 * padding)

        # Convert to screen coordinates
        cx = nx * width
        cy = (1 - ny) * height  # Flip Y axis

        color = SOLARIZED_PALETTE[int(u) % len(SOLARIZED_PALETTE)]
        ET.SubElement(
            root,
            "circle",
            cx=str(cx),
            cy=str(cy),
            r=str(radius_px),
            fill=color,
        )

    # Write to file
    tree = ET.ElementTree(root)
    tree.write(filename, encoding="utf-8", xml_declaration=True)
    print(f"Saved SVG to {filename}")
