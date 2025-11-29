"""
Output adapters for different frame formats.

Uses adapter pattern to support multiple output formats (SVG, PNG, etc.)
and allow multiple formats to be rendered simultaneously.
"""

from abc import ABC, abstractmethod
import xml.etree.ElementTree as ET


class OutputAdapter(ABC):
    """Abstract base class for output format adapters."""

    @abstractmethod
    def render_frame(self, root, output_path, width, height):
        """
        Render frame to output file.

        Args:
            root: ET.Element - SVG root element
            output_path: str - Path to output file
            width: int - Frame width in pixels
            height: int - Frame height in pixels
        """
        pass

    @abstractmethod
    def get_extension(self):
        """
        Get file extension for this format.

        Returns:
            str: File extension (without dot), e.g., "svg", "png"
        """
        pass

    @abstractmethod
    def get_description(self):
        """
        Get human-readable description of this format.

        Returns:
            str: Format description
        """
        pass

    def finalize(self, output_dir, fps):
        """
        Optional post-processing step after all frames are rendered.

        Args:
            output_dir: str - Directory containing frames
            fps: int - Frames per second
        """
        pass


class SVGAdapter(OutputAdapter):
    """Adapter for SVG output format."""

    def render_frame(self, root, output_path, width, height):
        """Render frame as SVG file."""
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(output_path, encoding="utf-8", xml_declaration=True)

    def get_extension(self):
        return "svg"

    def get_description(self):
        return "SVG (Scalable Vector Graphics)"


class PNGAdapter(OutputAdapter):
    """
    Adapter for PNG output format.

    Tries cairosvg first (better quality), falls back to Pillow if unavailable.
    """

    def __init__(self):
        # Try cairosvg first (better SVG rendering)
        self.backend = None
        try:
            import cairosvg

            self.cairosvg = cairosvg
            self.backend = "cairosvg"
        except (ImportError, OSError):
            # Fall back to Pillow
            try:
                from PIL import Image, ImageDraw

                self.Image = Image
                self.ImageDraw = ImageDraw
                self.backend = "pillow"
            except ImportError:
                raise ImportError(
                    "PNG output requires either cairosvg or Pillow. Install with: uv add pillow"
                )

    def render_frame(self, root, output_path, width, height):
        """Render frame as PNG file."""
        if self.backend == "cairosvg":
            self._render_with_cairo(root, output_path, width, height)
        elif self.backend == "pillow":
            self._render_with_pillow(root, output_path, width, height)

    def _render_with_cairo(self, root, output_path, width, height):
        """Render using cairosvg (high quality)."""
        # Convert ET.Element to SVG string
        tree = ET.ElementTree(root)

        # Write to temporary string
        import io
        svg_buffer = io.BytesIO()
        tree.write(svg_buffer, encoding="utf-8", xml_declaration=True)
        svg_string = svg_buffer.getvalue().decode("utf-8")

        # Convert SVG to PNG
        self.cairosvg.svg2png(
            bytestring=svg_string.encode("utf-8"),
            write_to=output_path,
            output_width=width,
            output_height=height,
        )

    def _render_with_pillow(self, root, output_path, width, height):
        """Render using Pillow (basic rasterization)."""
        # Create blank image with solarized background
        SOLARIZED_BG = (0, 43, 54)  # #002b36
        img = self.Image.new("RGB", (width, height), color=SOLARIZED_BG)
        draw = self.ImageDraw.Draw(img)

        # Extract circle elements (stars) from SVG
        for circle in root.findall(".//circle"):
            cx = float(circle.get("cx", 0))
            cy = float(circle.get("cy", 0))
            r = float(circle.get("r", 1))
            fill = circle.get("fill", "#FFFFFF")
            opacity = float(circle.get("opacity", 1.0))

            # Convert hex color to RGB
            if fill.startswith("#"):
                fill_rgb = tuple(int(fill[i : i + 2], 16) for i in (1, 3, 5))
            else:
                fill_rgb = (255, 255, 255)

            # Apply opacity by blending with background
            if opacity < 1.0:
                fill_rgb = tuple(
                    int(bg + (fg - bg) * opacity)
                    for bg, fg in zip(SOLARIZED_BG, fill_rgb)
                )

            # Draw circle
            bbox = [cx - r, cy - r, cx + r, cy + r]
            draw.ellipse(bbox, fill=fill_rgb)

        # Save PNG
        img.save(output_path)

    def get_extension(self):
        return "png"

    def get_description(self):
        if self.backend == "cairosvg":
            return "PNG via cairosvg (high quality)"
        elif self.backend == "pillow":
            return "PNG via Pillow (basic rasterization)"
        return "PNG (Portable Network Graphics)"


class VideoAdapter(OutputAdapter):
    """
    Adapter for video output format (MP4).

    Generates video from PNG frames using ffmpeg.
    This is a post-processing adapter - it doesn't write individual frames,
    but instead generates video after all PNG frames are complete.
    """

    def __init__(self):
        import shutil

        # Check if ffmpeg is available
        self.ffmpeg_path = shutil.which("ffmpeg")
        if self.ffmpeg_path is None:
            raise ImportError(
                "ffmpeg is required for video output. Please install ffmpeg and ensure it's in your PATH."
            )

        self.frame_count = 0

    def render_frame(self, root, output_path, width, height):
        """
        No-op for video adapter - frames are handled by PNG adapter.

        Video generation happens in finalize() after all PNG frames exist.
        """
        self.frame_count += 1

    def get_extension(self):
        return "mp4"

    def get_description(self):
        return "MP4 video (requires ffmpeg and PNG frames)"

    def finalize(self, output_dir, fps):
        """
        Generate MP4 video from PNG frames using ffmpeg.

        Args:
            output_dir: str - Directory containing PNG frames
            fps: int - Frames per second
        """
        import subprocess
        import os
        import glob

        if self.frame_count == 0:
            print("WARNING: No frames rendered, skipping video generation")
            return

        # Check if PNG frames exist
        png_pattern = os.path.join(output_dir, "frame_*.png")
        png_files = glob.glob(png_pattern)

        if not png_files:
            print("WARNING: No PNG frames found, skipping video generation")
            print("  Video output requires PNG frames to be generated")
            return

        # Input pattern for PNG frames
        input_pattern = os.path.join(output_dir, "frame_%04d.png")

        # Output video path
        output_video = os.path.join(output_dir, "animation.mp4")

        # ffmpeg command
        # -framerate: input framerate
        # -i: input file pattern
        # -c:v libx264: H.264 codec
        # -pix_fmt yuv420p: pixel format for compatibility
        # -y: overwrite output file
        cmd = [
            self.ffmpeg_path,
            "-framerate",
            str(fps),
            "-i",
            input_pattern,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-y",
            output_video,
        ]

        try:
            print(f"\nGenerating video from {self.frame_count} PNG frames...")
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            print(f"Video generated: {output_video}")
        except subprocess.CalledProcessError as e:
            print(f"ERROR: ffmpeg failed to generate video")
            print(f"Command: {' '.join(cmd)}")
            print(f"Error output: {e.stderr}")
        except Exception as e:
            print(f"ERROR: Failed to generate video: {e}")


# Adapter registry
ADAPTERS = {
    "svg": SVGAdapter,
    "png": PNGAdapter,
    "video": VideoAdapter,
}


def get_adapter(format_name):
    """
    Get adapter instance for specified format.

    Args:
        format_name: str - Format name ("svg", "png", etc.)

    Returns:
        OutputAdapter instance

    Raises:
        ValueError: If format is not supported
    """
    if format_name not in ADAPTERS:
        available = ", ".join(ADAPTERS.keys())
        raise ValueError(
            f"Unsupported format: {format_name}. Available formats: {available}"
        )

    adapter_class = ADAPTERS[format_name]
    return adapter_class()


def get_available_formats():
    """
    Get list of available output formats.

    Returns:
        list of str: Available format names
    """
    return list(ADAPTERS.keys())


def describe_formats():
    """
    Get descriptions of all available formats.

    Returns:
        dict: Mapping of format name to description
    """
    descriptions = {}
    for name, adapter_class in ADAPTERS.items():
        try:
            adapter = adapter_class()
            descriptions[name] = adapter.get_description()
        except (ImportError, OSError) as e:
            descriptions[name] = f"{adapter_class.__name__} (unavailable: {str(e)})"

    return descriptions
