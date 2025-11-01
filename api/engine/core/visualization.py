"""
Modern visualization utilities for squat analysis.
Features a clean, modern design with better layout and visual elements.
"""

import cv2
import math
import numpy as np
from typing import Dict, Any
from collections import deque
from PIL import Image, ImageDraw, ImageFont
import os


class SquatVisualizer:
    """Modern visualizer for squat exercise analysis with clean UI design."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the modern squat visualizer.

        Args:
            config: Configuration dictionary
        """
        self.config = config

        # Modern color palette
        self.colors = {
            "primary": (66, 133, 244),  # Google Blue
            "success": (52, 168, 83),  # Google Green
            "warning": (251, 188, 5),  # Google Yellow
            "danger": (234, 67, 53),  # Google Red
            "info": (103, 148, 54),  # Google Light Green
            "dark": (30, 30, 30),  # Dark gray
            "light": (240, 240, 240),  # Light gray
            "keypoints": (255, 100, 100),  # Soft red
            "knee_line": (66, 133, 244),  # Google Blue
            "hip_line": (251, 188, 5),  # Google Yellow
            "angle_arc": (156, 39, 176),  # Purple
            "progress_full": (52, 168, 83),  # Green for full progress
            "progress_partial": (251, 188, 5),  # Yellow for partial progress
            "progress_low": (234, 67, 53),  # Red for low progress
        }

        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.7
        self.font_thickness = 2
        self.small_font_scale = 0.5

        # For smooth angle visualization
        self.angle_history = deque(maxlen=10)

        # Try to load a better font for degree symbol rendering
        self.pil_font = None
        try:
            # Try to use a system font that renders degree symbols correctly
            # You might need to adjust this path based on your system
            font_paths = [
                "C:/Windows/Fonts/arial.ttf",  # Windows
                "/System/Library/Fonts/Arial.ttf",  # macOS
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",  # Linux
                "/usr/share/fonts/TTF/arial.ttf",  # Arch Linux
            ]

            for font_path in font_paths:
                if os.path.exists(font_path):
                    self.pil_font = ImageFont.truetype(font_path, 24)
                    break

            # If no system font found, use default PIL font
            if self.pil_font is None:
                self.pil_font = ImageFont.load_default()
        except:
            # Fallback to default font
            self.pil_font = ImageFont.load_default()

    def _draw_metric_badge(
        self, frame: np.ndarray, text: str, top_left: tuple, color: tuple
    ) -> None:
        x, y = top_left
        padding_x, padding_y = 10, 8
        (tw, th), _ = cv2.getTextSize(text, self.font, 0.6, 2)
        w = tw + padding_x * 2
        h = th + padding_y * 2
        self.draw_rounded_rectangle(
            frame, (x, y), (x + w, y + h), self.colors["dark"], radius=10
        )
        self.draw_rounded_rectangle(
            frame, (x, y), (x + w, y + h), color, radius=10, thickness=2
        )
        self.draw_text(
            frame,
            text,
            (x + padding_x, y + padding_y + th),
            self.colors["light"],
            scale=0.6,
        )

    def draw_front_view_metrics(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        metrics: dict,
        kpt: dict,
    ) -> np.ndarray:
        """
        Overlay front-view metrics (hip alignment and knees distance).
        """
        try:
            # Draw hips line
            li = kpt.get("left_hip")
            ri = kpt.get("right_hip")
            lk = kpt.get("left_knee")
            rk = kpt.get("right_knee")
            if None in (li, ri, lk, rk):
                return frame

            lh = (int(keypoints[li][0]), int(keypoints[li][1]))
            rh = (int(keypoints[ri][0]), int(keypoints[ri][1]))
            lkpt = (int(keypoints[lk][0]), int(keypoints[lk][1]))
            rkpt = (int(keypoints[rk][0]), int(keypoints[rk][1]))

            # Hips line and horizontal reference
            cv2.line(frame, lh, rh, self.colors["primary"], 3)
            midx = (lh[0] + rh[0]) // 2
            midy = (lh[1] + rh[1]) // 2

            # Knee distance line
            cv2.line(frame, lkpt, rkpt, self.colors["warning"], 2)

            # Badges (top-left stack)
            y = 20
            self._draw_metric_badge(
                frame,
                f"Hip tilt: {metrics.get('hip_alignment_angle', 0):.1f}°",
                (20, y),
                self.colors["primary"],
            )
            y += 40
            self._draw_metric_badge(
                frame,
                f"Hip y-Δ: {metrics.get('hip_vertical_misalignment', 0):.0f}px",
                (20, y),
                self.colors["primary"],
            )
            y += 40
            knees_px = metrics.get("knees_distance_px")
            knees_norm = metrics.get("knees_distance_norm")
            if knees_norm is not None:
                text = f"Knee dist: {knees_px:.0f}px ({knees_norm:.2f}× hip)"
            else:
                text = f"Knee dist: {knees_px:.0f}px"
            self._draw_metric_badge(frame, text, (20, y), self.colors["warning"])

        except:
            pass
        return frame

    def draw_rounded_rectangle(
        self,
        frame: np.ndarray,
        top_left: tuple,
        bottom_right: tuple,
        color: tuple,
        radius: int = 10,
        thickness: int = -1,
    ) -> None:
        """
        Draw a rounded rectangle.

        Args:
            frame: Video frame to draw on
            top_left: Top left corner (x, y)
            bottom_right: Bottom right corner (x, y)
            color: Rectangle color
            radius: Corner radius
            thickness: Line thickness (-1 for filled)
        """
        x1, y1 = top_left
        x2, y2 = bottom_right

        # Draw filled rectangles
        if thickness == -1:
            # Main rectangle
            cv2.rectangle(frame, (x1 + radius, y1), (x2 - radius, y2), color, -1)
            # Top rectangle
            cv2.rectangle(frame, (x1, y1 + radius), (x2, y2 - radius), color, -1)

            # Draw circles at corners
            cv2.circle(frame, (x1 + radius, y1 + radius), radius, color, -1)
            cv2.circle(frame, (x2 - radius, y1 + radius), radius, color, -1)
            cv2.circle(frame, (x1 + radius, y2 - radius), radius, color, -1)
            cv2.circle(frame, (x2 - radius, y2 - radius), radius, color, -1)
        else:
            # Outline with rounded corners
            cv2.line(frame, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
            cv2.line(frame, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
            cv2.line(frame, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
            cv2.line(frame, (x2, y1 + radius), (x2, y2 - radius), color, thickness)

            # Draw arcs at corners
            cv2.ellipse(
                frame,
                (x1 + radius, y1 + radius),
                (radius, radius),
                180,
                0,
                90,
                color,
                thickness,
            )
            cv2.ellipse(
                frame,
                (x2 - radius, y1 + radius),
                (radius, radius),
                270,
                0,
                90,
                color,
                thickness,
            )
            cv2.ellipse(
                frame,
                (x1 + radius, y2 - radius),
                (radius, radius),
                90,
                0,
                90,
                color,
                thickness,
            )
            cv2.ellipse(
                frame,
                (x2 - radius, y2 - radius),
                (radius, radius),
                0,
                0,
                90,
                color,
                thickness,
            )

    def draw_keypoints(
        self, frame: np.ndarray, keypoints: np.ndarray, facing_side: str = "right"
    ) -> np.ndarray:
        """
        Draw keypoints with modern styling.

        Args:
            frame: Video frame to draw on
            keypoints: YOLO keypoints array
            facing_side: Which side is facing the camera

        Returns:
            Frame with keypoints drawn
        """
        # Get keypoint indices based on facing side
        if facing_side == "left":
            shoulder_idx = self.config["keypoints"]["left_shoulder"]
            hip_idx = self.config["keypoints"]["left_hip"]
            knee_idx = self.config["keypoints"]["left_knee"]
            ankle_idx = self.config["keypoints"]["left_ankle"]
        else:  # Default to right
            shoulder_idx = self.config["keypoints"]["right_shoulder"]
            hip_idx = self.config["keypoints"]["right_hip"]
            knee_idx = self.config["keypoints"]["right_knee"]
            ankle_idx = self.config["keypoints"]["right_ankle"]

        # Draw keypoints with modern styling
        for idx in [shoulder_idx, hip_idx, knee_idx, ankle_idx]:
            x, y = int(keypoints[idx][0]), int(keypoints[idx][1])
            # Outer glow
            cv2.circle(frame, (x, y), 12, self.colors["keypoints"], 1)
            # Inner circle
            cv2.circle(frame, (x, y), 8, (255, 255, 255), -1)
            # Center dot
            cv2.circle(frame, (x, y), 4, self.colors["keypoints"], -1)

        return frame

    def draw_lines(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        knee_angle: float,
        hip_angle: float,
        facing_side: str = "right",
    ) -> np.ndarray:
        """
        Draw modern angle lines with gradient effect.

        Args:
            frame: Video frame to draw on
            keypoints: YOLO keypoints array
            knee_angle: Current knee angle
            hip_angle: Current hip angle
            facing_side: Which side is facing the camera

        Returns:
            Frame with lines and angles drawn
        """
        # Get keypoint indices based on facing side
        if facing_side == "left":
            shoulder_idx = self.config["keypoints"]["left_shoulder"]
            hip_idx = self.config["keypoints"]["left_hip"]
            knee_idx = self.config["keypoints"]["left_knee"]
            ankle_idx = self.config["keypoints"]["left_ankle"]
        else:  # Default to right
            shoulder_idx = self.config["keypoints"]["right_shoulder"]
            hip_idx = self.config["keypoints"]["right_hip"]
            knee_idx = self.config["keypoints"]["right_knee"]
            ankle_idx = self.config["keypoints"]["right_ankle"]

        # Get points
        shoulder_point = (
            int(keypoints[shoulder_idx][0]),
            int(keypoints[shoulder_idx][1]),
        )
        hip_point = (int(keypoints[hip_idx][0]), int(keypoints[hip_idx][1]))
        knee_point = (int(keypoints[knee_idx][0]), int(keypoints[knee_idx][1]))
        ankle_point = (int(keypoints[ankle_idx][0]), int(keypoints[ankle_idx][1]))

        # Draw knee angle lines with gradient effect
        cv2.line(frame, hip_point, knee_point, self.colors["knee_line"], 6)
        cv2.line(frame, knee_point, ankle_point, self.colors["knee_line"], 6)

        # Draw hip angle lines with gradient effect
        cv2.line(frame, shoulder_point, hip_point, self.colors["hip_line"], 6)
        cv2.line(frame, hip_point, knee_point, self.colors["hip_line"], 6)

        # Draw angle arcs
        self.draw_angle_arc(
            frame, knee_point, hip_point, ankle_point, 45, self.colors["angle_arc"]
        )
        self.draw_angle_arc(
            frame, hip_point, shoulder_point, knee_point, 40, self.colors["angle_arc"]
        )

        # Draw angle text with modern styling
        # Knee angle text
        knee_text_pos = (knee_point[0] + 55, knee_point[1] - 15)
        self.draw_text(
            frame, f"{knee_angle:.0f}°", knee_text_pos, self.colors["knee_line"]
        )

        # Hip angle text
        hip_text_pos = (hip_point[0] + 55, hip_point[1] + 25)
        self.draw_text(
            frame, f"{hip_angle:.0f}°", hip_text_pos, self.colors["hip_line"]
        )

        return frame

    def draw_angle_arc(
        self,
        frame: np.ndarray,
        center: tuple,
        p1: tuple,
        p3: tuple,
        radius: int = 50,
        color: tuple = (156, 39, 176),
    ) -> None:
        """
        Draw an arc to visualize the angle.

        Args:
            frame: Video frame to draw on
            center: Center point of the angle
            p1: First point
            p3: Third point
            radius: Arc radius
            color: Arc color
        """
        try:
            # Calculate vectors
            v1 = np.array(p1) - np.array(center)
            v3 = np.array(p3) - np.array(center)

            # Calculate angles
            angle1 = math.atan2(v1[1], v1[0])
            angle3 = math.atan2(v3[1], v3[0])

            # Convert to degrees
            start_angle = int(math.degrees(angle1))
            end_angle = int(math.degrees(angle3))

            # Ensure we draw the smaller arc
            if abs(end_angle - start_angle) > 180:
                if end_angle > start_angle:
                    start_angle += 360
                else:
                    end_angle += 360

            # Draw the arc with multiple thicknesses for a gradient effect
            for i in range(3):
                cv2.ellipse(
                    frame,
                    center,
                    (radius - i, radius - i),
                    0,
                    start_angle,
                    end_angle,
                    color,
                    1,
                )

        except:
            pass  # Skip if calculation fails

    def draw_text(
        self,
        frame: np.ndarray,
        text: str,
        position: tuple,
        color: tuple,
        scale: float = None,
        thickness: int = None,
    ) -> None:
        """
        Draw modern text with better degree symbol rendering.

        Args:
            frame: Video frame to draw on
            text: Text to draw
            position: Text position (x, y)
            color: Text color
            scale: Font scale
            thickness: Font thickness
        """
        if scale is None:
            scale = self.font_scale
        if thickness is None:
            thickness = self.font_thickness

        x, y = position

        # For better degree symbol rendering, use PIL
        if "°" in text and self.pil_font is not None:
            try:
                # Convert BGR to RGB for PIL
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                draw = ImageDraw.Draw(pil_image)

                # Draw text with PIL
                # Convert color from BGR to RGB
                rgb_color = (color[2], color[1], color[0])  # BGR to RGB
                draw.text((x, y), text, font=self.pil_font, fill=rgb_color)

                # Convert back to BGR
                frame[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                return
            except:
                # If PIL fails, fall back to OpenCV
                pass

        # Fallback to OpenCV text rendering
        # Draw shadow
        cv2.putText(
            frame, text, (x + 2, y + 2), self.font, scale, (0, 0, 0), thickness + 1
        )

        # Draw main text
        cv2.putText(frame, text, (x, y), self.font, scale, color, thickness)

    def draw_stats(
        self,
        frame: np.ndarray,
        successful_reps: int,
        unsuccessful_reps: int,
        total_reps: int,
        knee_angle: float,
        hip_angle: float,
        state: str,
    ) -> np.ndarray:
        """
        Draw modern statistics panel with clean design.

        Args:
            frame: Video frame to draw on
            successful_reps: Number of successful reps
            unsuccessful_reps: Number of unsuccessful reps
            total_reps: Total reps
            knee_angle: Current knee angle
            hip_angle: Current hip angle
            state: Current exercise state

        Returns:
            Frame with statistics drawn
        """
        frame_height, frame_width = frame.shape[:2]

        # Modern stats panel - positioned above the progress bar
        panel_width = 380
        panel_height = 200
        panel_x = frame_width - panel_width - 20
        # Position above the progress bar (which is at frame_height - 80)
        # Leave 30px spacing between panel and progress bar
        panel_y = frame_height - 80 - panel_height - 40

        # Draw rounded panel background
        self.draw_rounded_rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.colors["dark"],
            radius=15,
        )

        # Draw panel border
        self.draw_rounded_rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + panel_width, panel_y + panel_height),
            self.colors["primary"],
            radius=15,
            thickness=2,
        )

        # Draw header
        header_text = "Exercise Analysis"
        header_x = panel_x + 20
        header_y = panel_y + 35
        self.draw_text(
            frame, header_text, (header_x, header_y), self.colors["light"], scale=0.8
        )

        # Draw separator line
        cv2.line(
            frame,
            (panel_x + 15, header_y + 10),
            (panel_x + panel_width - 15, header_y + 10),
            self.colors["light"],
            1,
        )

        # Stats positions
        y_pos = header_y + 45
        line_spacing = 30

        # Rep counts
        self.draw_text(
            frame,
            f"Successful: {successful_reps}",
            (header_x, y_pos),
            self.colors["success"],
        )
        y_pos += line_spacing

        self.draw_text(
            frame,
            f"Unsuccessful: {unsuccessful_reps}",
            (header_x, y_pos),
            self.colors["danger"],
        )
        y_pos += line_spacing

        self.draw_text(
            frame, f"Total Reps: {total_reps}", (header_x, y_pos), self.colors["info"]
        )
        y_pos += line_spacing

        # State indicator
        state_color = (
            self.colors["success"] if state == "up" else self.colors["warning"]
        )
        self.draw_text(frame, f"State: {state.upper()}", (header_x, y_pos), state_color)

        return frame

    def draw_progress_bar(self, frame: np.ndarray, knee_angle: float) -> np.ndarray:
        """
        Draw a modern progress bar showing squat depth.

        Args:
            frame: Video frame to draw on
            knee_angle: Current knee angle

        Returns:
            Frame with progress bar drawn
        """
        knee_min = self.config["angles"]["knee"]["min_threshold"]
        knee_max = self.config["angles"]["knee"]["max_threshold"]

        # Progress bar dimensions - positioned at bottom center
        frame_height, frame_width = frame.shape[:2]
        bar_width = 400
        bar_height = 30
        bar_x = (frame_width - bar_width) // 2
        bar_y = frame_height - 80

        # Draw background bar with rounded corners
        self.draw_rounded_rectangle(
            frame,
            (bar_x, bar_y),
            (bar_x + bar_width, bar_y + bar_height),
            self.colors["dark"],
            radius=10,
        )

        # Calculate progress (inverted because lower angle = deeper squat)
        if knee_angle <= knee_min:
            progress = 1.0
            color = self.colors["progress_full"]
        elif knee_angle >= knee_max:
            progress = 0.0
            color = self.colors["progress_low"]
        else:
            progress = (knee_max - knee_angle) / (knee_max - knee_min)
            color = self.colors["progress_partial"]

        # Draw progress fill with rounded corners
        fill_width = int(bar_width * progress)
        if fill_width > 0:
            self.draw_rounded_rectangle(
                frame,
                (bar_x + 2, bar_y + 2),
                (bar_x + fill_width - 2, bar_y + bar_height - 2),
                color,
                radius=8,
            )

        # Draw labels
        self.draw_text(
            frame, "Squat Depth", (bar_x, bar_y - 15), self.colors["light"], scale=0.6
        )

        # Percentage text
        percentage = int(progress * 100)
        percentage_text = f"{percentage}%"
        text_x = bar_x + bar_width - 50
        self.draw_text(frame, percentage_text, (text_x, bar_y - 15), color, scale=0.6)

        return frame

    def visualize(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray,
        knee_angle: float,
        hip_angle: float,
        successful_reps: int,
        unsuccessful_reps: int,
        total_reps: int,
        state: str,
        facing_side: str = "right",
    ) -> np.ndarray:
        """
        Main visualization function with modern design.

        Args:
            frame: Video frame to draw on
            keypoints: YOLO keypoints array
            knee_angle: Current knee angle
            hip_angle: Current hip angle
            successful_reps: Number of successful reps
            unsuccessful_reps: Number of unsuccessful reps
            total_reps: Total reps
            state: Current exercise state
            facing_side: Which side is facing the camera

        Returns:
            Frame with all visualizations applied
        """
        # Draw modern keypoints
        frame = self.draw_keypoints(frame, keypoints, facing_side)

        # Draw modern lines and angles
        frame = self.draw_lines(frame, keypoints, knee_angle, hip_angle, facing_side)

        # Draw modern statistics
        frame = self.draw_stats(
            frame,
            successful_reps,
            unsuccessful_reps,
            total_reps,
            knee_angle,
            hip_angle,
            state,
        )

        # Draw modern progress bar
        frame = self.draw_progress_bar(frame, knee_angle)

        return frame
