"""
General utilities for AI Trainer application.
"""

import os
import cv2
import time
import yaml
import numpy as np
from loguru import logger
from typing import Dict, Any, Optional, Callable


def countdown_visualizer(frame: np.ndarray, count: int) -> np.ndarray:
    """
    Draw countdown visualization on frame.

    Args:
        frame: Input video frame
        count: Current countdown number (5, 4, 3, 2, 1)

    Returns:
        Frame with countdown visualization
    """
    # Get frame dimensions
    height, width = frame.shape[:2]

    # Create a semi-transparent overlay
    overlay = frame.copy()

    # Draw semi-transparent background circle
    center = (width // 2, height // 2)
    radius = 150
    cv2.circle(overlay, center, radius, (0, 0, 0), -1)

    # Blend overlay with original frame
    alpha = 0.7
    frame = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)

    # Draw countdown number
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 8
    thickness = 15
    color = (0, 255, 0)

    # Get text size for centering
    text = str(count)
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = center[0] - text_size[0] // 2
    text_y = center[1] + text_size[1] // 2

    # Draw text shadow
    cv2.putText(
        frame,
        text,
        (text_x + 5, text_y + 5),
        font,
        font_scale,
        (0, 0, 0),
        thickness + 2,
    )

    # Draw main text
    cv2.putText(frame, text, (text_x, text_y), font, font_scale, color, thickness)

    # Draw "Starting in..." text above
    info_text = "Starting in..."
    info_font_scale = 1.5
    info_thickness = 3
    info_color = (255, 255, 255)  # White

    info_size = cv2.getTextSize(info_text, font, info_font_scale, info_thickness)[0]
    info_x = center[0] - info_size[0] // 2
    info_y = center[1] - 80

    cv2.putText(
        frame,
        info_text,
        (info_x, info_y),
        font,
        info_font_scale,
        info_color,
        info_thickness,
    )

    return frame


def start_countdown(
    cap,
    fps: float = 30.0,
    show_viz: bool = True,
    frame_processor=None,
    countdown_duration=5,
) -> None:
    """
    Perform 5-second countdown before starting the exercise analysis.

    Args:
        cap: Video capture object (cv2.VideoCapture)
        fps: Frames per second for timing
        show_viz: Whether to show visualization window
        frame_processor: Optional function to process frames (e.g., apply rotation)
    """
    logger.info(f"Starting {countdown_duration}-second countdown...")

    frames_per_second = int(fps)
    total_frames = countdown_duration * frames_per_second

    for i in range(total_frames):
        if frame_processor:
            ret, frame = frame_processor()
        else:
            ret, frame = cap.read()

        if not ret:
            logger.warning("Failed to read frame during countdown")
            break

        # Calculate current countdown number
        remaining_seconds = countdown_duration - (i // frames_per_second)
        if remaining_seconds <= 0:
            remaining_seconds = 1

        # Draw countdown visualization
        frame_with_countdown = countdown_visualizer(frame, remaining_seconds)

        if show_viz:
            cv2.imshow("AI Trainer - Squat Analysis", frame_with_countdown)
            if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
                break

        # Small delay to maintain proper timing
        time.sleep(1.0 / fps)

    logger.info("Countdown complete! Starting exercise analysis...")


def side_visibility_detector(
    cap,
    fps: float = 30.0,
    confidence_threshold: float = 0.25,
    show_viz: bool = True,
    frame_processor: Optional[Callable] = None,
    model=None,
    timeout_seconds: int = None,
) -> bool:
    """
    Wait until one side of the body is clearly more visible than the other.

    This function analyzes keypoint confidence scores to determine when the user
    is positioned optimally with one side facing the camera more clearly.

    Args:
        cap: Video capture object (cv2.VideoCapture)
        fps: Frames per second for timing
        confidence_threshold: Minimum difference between left/right confidence (default: 0.25)
        show_viz: Whether to show visualization window
        frame_processor: Optional function to process frames (e.g., apply rotation)
        model: YOLO model for pose detection
        timeout_seconds: Maximum time to wait for side positioning (None = wait indefinitely)

    Returns:
        True if optimal positioning achieved, False if failed/interrupted/timeout
    """
    if timeout_seconds is not None:
        logger.info(
            f"Waiting for optimal side positioning (confidence difference > {confidence_threshold}) with {timeout_seconds}s timeout..."
        )
    else:
        logger.info(
            f"Waiting for optimal side positioning (confidence difference > {confidence_threshold})..."
        )

    # Keypoint indices for left and right groups
    left_keypoints = [
        1,
        3,
        5,
        7,
        9,
    ]  # Left_Eye, Left_Ear, Left_Shoulder, Left_Elbow, Left_Wrist
    right_keypoints = [
        2,
        4,
        6,
        8,
        10,
    ]  # Right_Eye, Right_Ear, Right_Shoulder, Right_Elbow, Right_Wrist

    frames_per_second = int(fps)
    start_time = time.time()

    while True:
        # Check timeout if specified
        if timeout_seconds is not None:
            elapsed_time = time.time() - start_time
            if elapsed_time >= timeout_seconds:
                logger.warning(
                    f"Side positioning timeout after {timeout_seconds} seconds"
                )
                return False

        # Collect confidence scores for one second
        left_confidences = []
        right_confidences = []

        logger.info("Analyzing positioning for 1 second...")

        for frame_idx in range(frames_per_second):
            if frame_processor:
                ret, frame = frame_processor()
            else:
                ret, frame = cap.read()

            if not ret:
                logger.warning("Failed to read frame during side visibility detection")
                return False

            # Run pose estimation if model is provided
            if model is not None:
                try:
                    results = model(frame, verbose=False)

                    # Extract keypoints and confidences
                    if (
                        results[0].keypoints is not None
                        and len(results[0].keypoints.xy) > 0
                    ):
                        confidences = results[0].keypoints.conf[0].cpu().numpy()

                        # Calculate average confidence for left keypoints
                        left_conf_frame = []
                        for idx in left_keypoints:
                            if idx < len(confidences):
                                left_conf_frame.append(confidences[idx])

                        # Calculate average confidence for right keypoints
                        right_conf_frame = []
                        for idx in right_keypoints:
                            if idx < len(confidences):
                                right_conf_frame.append(confidences[idx])

                        # Store frame averages if we have valid data
                        if left_conf_frame:
                            left_confidences.append(np.mean(left_conf_frame))
                        else:
                            left_confidences.append(0.0)

                        if right_conf_frame:
                            right_confidences.append(np.mean(right_conf_frame))
                        else:
                            right_confidences.append(0.0)
                    else:
                        # No keypoints detected
                        left_confidences.append(0.0)
                        right_confidences.append(0.0)

                except Exception as e:
                    logger.debug(f"Error in pose estimation: {e}")
                    left_confidences.append(0.0)
                    right_confidences.append(0.0)
            else:
                # No model provided, just add dummy values
                left_confidences.append(0.0)
                right_confidences.append(0.0)

            # Draw waiting visualization with timeout info
            if show_viz:
                remaining_time = None
                if timeout_seconds is not None:
                    remaining_time = timeout_seconds - (time.time() - start_time)

                frame_with_info = _draw_positioning_info(
                    frame,
                    left_confidences[-1] if left_confidences else 0.0,
                    right_confidences[-1] if right_confidences else 0.0,
                    confidence_threshold,
                    frame_idx + 1,
                    frames_per_second,
                    remaining_time,
                )

                cv2.imshow("AI Trainer - Squat Analysis", frame_with_info)
                if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
                    return False

        # Calculate average confidence for the entire second
        if left_confidences and right_confidences:
            avg_left_confidence = np.mean(left_confidences)
            avg_right_confidence = np.mean(right_confidences)

            confidence_difference = abs(avg_left_confidence - avg_right_confidence)

            logger.info(f"Average left confidence: {avg_left_confidence:.3f}")
            logger.info(f"Average right confidence: {avg_right_confidence:.3f}")
            logger.info(f"Confidence difference: {confidence_difference:.3f}")

            if confidence_difference >= confidence_threshold:
                preferred_side = (
                    "left" if avg_left_confidence > avg_right_confidence else "right"
                )
                logger.success(
                    f"Optimal positioning achieved! Preferred side: {preferred_side}"
                )
                logger.success(f"Starting exercise analysis...")
                return True
            else:
                logger.info(
                    f"Confidence difference ({confidence_difference:.3f}) below threshold ({confidence_threshold})"
                )
                if timeout_seconds is not None:
                    remaining_time = timeout_seconds - (time.time() - start_time)
                    logger.info(
                        f"Please adjust your position to face more to one side... ({remaining_time:.1f}s remaining)"
                    )
                else:
                    logger.info(
                        "Please adjust your position to face more to one side..."
                    )
        else:
            logger.warning("No valid keypoint data collected")


def _draw_positioning_info(
    frame: np.ndarray,
    left_conf: float,
    right_conf: float,
    threshold: float,
    current_frame: int,
    total_frames: int,
    remaining_time: Optional[float] = None,
) -> np.ndarray:
    """
    Draw positioning information on the frame during side visibility detection.

    Args:
        frame: Input video frame
        left_conf: Current left side confidence
        right_conf: Current right side confidence
        threshold: Confidence difference threshold
        current_frame: Current frame number in the second
        total_frames: Total frames in the second
        remaining_time: Remaining time until timeout (None if no timeout)

    Returns:
        Frame with positioning information drawn
    """
    height, width = frame.shape[:2]

    # Create semi-transparent overlay
    overlay = frame.copy()

    # Draw background panel (make it taller if we have timeout info)
    panel_height = 240 if remaining_time is not None else 200
    panel_width = 400
    panel_x = (width - panel_width) // 2
    panel_y = (height - panel_height) // 2 - 50

    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (0, 0, 0),
        -1,
    )

    # Blend overlay with original frame
    alpha = 0.8
    frame = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)

    # Draw border
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (255, 255, 255),
        2,
    )

    font = cv2.FONT_HERSHEY_SIMPLEX

    # Title
    title_text = "Positioning Detection"
    cv2.putText(
        frame, title_text, (panel_x + 20, panel_y + 30), font, 0.8, (255, 255, 255), 2
    )

    # Progress bar for current second
    progress_width = panel_width - 40
    progress_height = 10
    progress_x = panel_x + 20
    progress_y = panel_y + 50

    # Background progress bar
    cv2.rectangle(
        frame,
        (progress_x, progress_y),
        (progress_x + progress_width, progress_y + progress_height),
        (100, 100, 100),
        -1,
    )

    # Progress fill
    progress_fill = int((current_frame / total_frames) * progress_width)
    cv2.rectangle(
        frame,
        (progress_x, progress_y),
        (progress_x + progress_fill, progress_y + progress_height),
        (0, 255, 0),
        -1,
    )

    # Confidence information
    y_offset = 80
    cv2.putText(
        frame,
        f"Left Confidence: {left_conf:.3f}",
        (panel_x + 20, panel_y + y_offset),
        font,
        0.6,
        (100, 200, 255),
        2,
    )

    y_offset += 25
    cv2.putText(
        frame,
        f"Right Confidence: {right_conf:.3f}",
        (panel_x + 20, panel_y + y_offset),
        font,
        0.6,
        (255, 200, 100),
        2,
    )

    y_offset += 25
    difference = abs(left_conf - right_conf)
    color = (0, 255, 0) if difference >= threshold else (0, 100, 255)
    cv2.putText(
        frame,
        f"Difference: {difference:.3f}",
        (panel_x + 20, panel_y + y_offset),
        font,
        0.6,
        color,
        2,
    )

    y_offset += 25
    cv2.putText(
        frame,
        f"Required: {threshold:.3f}",
        (panel_x + 20, panel_y + y_offset),
        font,
        0.6,
        (255, 255, 255),
        2,
    )

    # Timeout information if available
    if remaining_time is not None:
        y_offset += 25
        timeout_color = (0, 255, 255) if remaining_time > 2.0 else (0, 100, 255)
        cv2.putText(
            frame,
            f"Timeout: {remaining_time:.1f}s",
            (panel_x + 20, panel_y + y_offset),
            font,
            0.6,
            timeout_color,
            2,
        )

    # Instructions
    instruction_y = panel_y + panel_height + 40
    if difference < threshold:
        if remaining_time is not None and remaining_time <= 2.0:
            instruction = "Continuing in front view mode soon..."
            color = (0, 255, 255)
        else:
            instruction = "Please face more to one side"
            color = (0, 100, 255)
    else:
        instruction = "Good positioning! Starting soon..."
        color = (0, 255, 0)

    # Center the instruction text
    text_size = cv2.getTextSize(instruction, font, 0.7, 2)[0]
    text_x = (width - text_size[0]) // 2
    cv2.putText(frame, instruction, (text_x, instruction_y), font, 0.7, color, 2)

    return frame


# Anthropometrics functions
def _distance(p1: np.ndarray, p2: np.ndarray) -> float:
    """Compute Euclidean distance between two 2D points."""
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    return float(np.linalg.norm(p1[:2] - p2[:2]))


def compute_basic_lengths(
    keypoints_xy: np.ndarray,
    confidences: Optional[np.ndarray],
    kpt: dict,
) -> dict:
    """
    Compute key limb segment lengths in pixels.

    Args:
        keypoints_xy: Array of shape (N, 2) with (x, y) for each keypoint index per YOLO.
        confidences: Optional array of shape (N,) with confidence [0,1] per keypoint.
        kpt: Mapping of anatomical names to YOLO indices, e.g., from config["keypoints"].

    Returns:
        Dict of segment lengths in pixels.
    """

    def ok(idx: int) -> bool:
        if confidences is None:
            return True
        return idx is not None and idx >= 0 and confidences[idx] > 0.3

    def safe_len(a: str, b: str) -> float:
        ia = kpt.get(a)
        ib = kpt.get(b)
        if ia is None or ib is None:
            return float("nan")
        if not ok(ia) or not ok(ib):
            return float("nan")
        return _distance(keypoints_xy[ia], keypoints_xy[ib])

    lengths = {
        # Arms
        "upper_arm_left": safe_len("left_shoulder", "left_elbow"),
        "forearm_left": safe_len("left_elbow", "left_wrist"),
        "upper_arm_right": safe_len("right_shoulder", "right_elbow"),
        "forearm_right": safe_len("right_elbow", "right_wrist"),
        # Legs
        "thigh_left": safe_len("left_hip", "left_knee"),
        "shank_left": safe_len("left_knee", "left_ankle"),
        "thigh_right": safe_len("right_hip", "right_knee"),
        "shank_right": safe_len("right_knee", "right_ankle"),
        # Torso/shoulders/hips
        "shoulder_width": safe_len("left_shoulder", "right_shoulder"),
        "hip_width": safe_len("left_hip", "right_hip"),
        # Approx body height proxy (nose-to-ankle average side)
        "nose_to_left_ankle": safe_len("nose", "left_ankle"),
        "nose_to_right_ankle": safe_len("nose", "right_ankle"),
    }

    # Aggregate helpers
    def nanmean(vals):
        arr = np.array(vals, dtype=float)
        if np.all(np.isnan(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    # Symmetric aggregates
    lengths.update(
        {
            "upper_arm_avg": nanmean(
                [lengths["upper_arm_left"], lengths["upper_arm_right"]]
            ),
            "forearm_avg": nanmean([lengths["forearm_left"], lengths["forearm_right"]]),
            "thigh_avg": nanmean([lengths["thigh_left"], lengths["thigh_right"]]),
            "shank_avg": nanmean([lengths["shank_left"], lengths["shank_right"]]),
            "leg_total_left": nanmean([lengths["thigh_left"], lengths["shank_left"]]),
            "leg_total_right": nanmean(
                [lengths["thigh_right"], lengths["shank_right"]]
            ),
            "leg_total_avg": nanmean(
                [
                    nanmean([lengths["thigh_left"], lengths["shank_left"]]),
                    nanmean([lengths["thigh_right"], lengths["shank_right"]]),
                ]
            ),
            "body_height_proxy": nanmean(
                [lengths["nose_to_left_ankle"], lengths["nose_to_right_ankle"]]
            ),
        }
    )

    return lengths


def compute_ratios(lengths: dict) -> dict:
    """
    Compute useful ratios from segment lengths.

    Returns:
        Dict of ratios (unitless).
    """

    def ratio(a: str, b: str) -> float:
        va = lengths.get(a)
        vb = lengths.get(b)
        if va is None or vb is None or np.isnan(va) or np.isnan(vb) or vb == 0:
            return float("nan")
        return float(va / vb)

    # Ratios relative to body height proxy
    ratios = {
        "upper_arm_to_height": ratio("upper_arm_avg", "body_height_proxy"),
        "forearm_to_height": ratio("forearm_avg", "body_height_proxy"),
        "thigh_to_height": ratio("thigh_avg", "body_height_proxy"),
        "shank_to_height": ratio("shank_avg", "body_height_proxy"),
        "leg_total_to_height": ratio("leg_total_avg", "body_height_proxy"),
        # Intra-limb ratios
        "upper_to_lower_arm": ratio("upper_arm_avg", "forearm_avg"),
        "thigh_to_shank": ratio("thigh_avg", "shank_avg"),
        # Widths
        "shoulder_to_height": ratio("shoulder_width", "body_height_proxy"),
        "hip_to_height": ratio("hip_width", "body_height_proxy"),
        "shoulder_to_hip": ratio("shoulder_width", "hip_width"),
    }

    return ratios


def compute_anthropometrics(
    keypoints_xy: np.ndarray,
    confidences: Optional[np.ndarray],
    keypoint_indices: dict,
) -> dict:
    """
    Convenience wrapper to compute both lengths and ratios.
    """
    lengths = compute_basic_lengths(keypoints_xy, confidences, keypoint_indices)
    ratios = compute_ratios(lengths)

    # Sanitize NaNs to None for JSON compatibility
    def _nan_to_none(d: dict) -> dict:
        clean = {}
        for k, v in d.items():
            if isinstance(v, float) and np.isnan(v):
                clean[k] = None
            else:
                clean[k] = v
        return clean

    return {"lengths": _nan_to_none(lengths), "ratios": _nan_to_none(ratios)}


# Back curvature functions
def _safe_int(v: float) -> int:
    try:
        return int(round(float(v)))
    except Exception:
        return 0


def _collect_back_boundary_points(
    mask: np.ndarray,
    y_top: int,
    y_bottom: int,
    facing_side: str,
) -> np.ndarray:
    """
    Collect boundary points along the posterior side of the person mask for rows in [y_top, y_bottom].

    Returns array of shape (M, 2) with (x, y) points.
    """
    h, w = mask.shape[:2]
    y0 = max(0, min(y_top, y_bottom))
    y1 = min(h - 1, max(y_top, y_bottom))

    points = []
    choose_left = True if facing_side == "right" else False

    for y in range(y0, y1 + 1):
        row = mask[y]
        # Find indices where mask is present (threshold at 0.5 if float)
        if row.dtype != np.uint8:
            row_bin = row > 0.5
        else:
            row_bin = row > 127
        xs = np.flatnonzero(row_bin)
        if xs.size == 0:
            continue
        x = int(xs[0] if choose_left else xs[-1])
        points.append((x, y))

    if not points:
        return np.empty((0, 2), dtype=float)
    return np.asarray(points, dtype=float)


def _fit_curvature_metric(points: np.ndarray) -> tuple:
    """
    Fit x = f(y) polynomial (degree 3) and compute mean absolute second derivative over normalized y.

    Returns (curvature_metric, coeffs) where coeffs are polynomial coefficients or None if failed.
    """
    if points.shape[0] < 6:
        return float("nan"), None

    xs = points[:, 0]
    ys = points[:, 1]

    # Normalize y to [0, 1] for scale invariance
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    span = max(1.0, y_max - y_min)
    y_norm = (ys - y_min) / span

    try:
        coeffs = np.polyfit(y_norm, xs, deg=3)  # x = a*y^3 + b*y^2 + c*y + d
        a, b, c, d = coeffs
        # Second derivative: d2x/dy2 = 6*a*y + 2*b
        y_samples = np.linspace(0.0, 1.0, num=50)
        d2 = 6.0 * a * y_samples + 2.0 * b
        curvature = float(np.mean(np.abs(d2)))
        # Normalize by the overall lateral extent to reduce pixel scaling
        x_span = max(1.0, float(np.max(xs) - np.min(xs)))
        curvature_norm = curvature / x_span
        return curvature_norm, coeffs
    except Exception:
        return float("nan"), None


def compute_back_curvature(
    mask: np.ndarray,
    keypoints_xy: np.ndarray,
    keypoint_indices: dict,
    facing_side: str = "right",
) -> dict:
    """
    Compute a back curvature metric and provide sampled back boundary points.

    Args:
        mask: Binary person mask (H, W) float or uint8
        keypoints_xy: YOLO keypoints (N, 2)
        keypoint_indices: Mapping with at least 'nose' (or 'left/right_eye'), 'left/right_hip'
        facing_side: 'left' or 'right' to pick posterior boundary

    Returns:
        Dict with fields: 'curvature', 'num_points', 'y_span', 'x_span'
    """
    # Choose head proxy: prefer nose, otherwise average of eyes if available
    head_idx = keypoint_indices.get("nose")
    if head_idx is None:
        le = keypoint_indices.get("left_eye")
        re = keypoint_indices.get("right_eye")
        if le is not None and re is not None:
            head_point = 0.5 * (keypoints_xy[le][:2] + keypoints_xy[re][:2])
        else:
            return {
                "curvature": float("nan"),
                "num_points": 0,
                "y_span": None,
                "x_span": None,
            }
    else:
        head_point = keypoints_xy[head_idx][:2]

    # Choose hip on the facing side for torso span
    hip_idx = (
        keypoint_indices.get("left_hip")
        if facing_side == "left"
        else keypoint_indices.get("right_hip")
    )
    if hip_idx is None:
        return {
            "curvature": float("nan"),
            "num_points": 0,
            "y_span": None,
            "x_span": None,
        }

    y_top = _safe_int(min(head_point[1], keypoints_xy[hip_idx][1]))
    y_bot = _safe_int(max(head_point[1], keypoints_xy[hip_idx][1]))
    if y_bot - y_top < 10:
        return {
            "curvature": float("nan"),
            "num_points": 0,
            "y_span": None,
            "x_span": None,
        }

    points = _collect_back_boundary_points(mask, y_top, y_bot, facing_side)
    if points.shape[0] == 0:
        return {
            "curvature": float("nan"),
            "num_points": 0,
            "y_span": None,
            "x_span": None,
        }

    curvature, _ = _fit_curvature_metric(points)
    ys = points[:, 1]
    xs = points[:, 0]
    return {
        "curvature": curvature,
        "num_points": int(points.shape[0]),
        "y_span": float(np.max(ys) - np.min(ys)),
        "x_span": float(np.max(xs) - np.min(xs)),
    }


# Config class moved to api.core.config for unified configuration management
