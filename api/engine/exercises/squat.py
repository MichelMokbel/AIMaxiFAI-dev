"""
Squat exercise analyzer with complete logic implementation.
Includes side detection, rep counting, form analysis, VBT calculations, and voice feedback.
"""

import math
import numpy as np
from loguru import logger
from typing import Dict, Any, Optional

from api.engine.voice_message_player import VoiceMessagePlayer
from api.engine.core.side_detection import determine_facing_side
from api.engine.core.visualization import SquatVisualizer
from api.engine.velocity_calculator import VelocityCalculator
from api.engine.core.utils import compute_anthropometrics, compute_back_curvature


class SquatExercise:
    """Complete squat exercise analyzer with integrated logic and voice feedback."""

    def __init__(
        self, config: Dict[str, Any], fps: float = 30.0, segmenter: Any = None
    ):
        """
        Initialize the complete squat analyzer.

        Args:
            config: Configuration dictionary
            fps: Video frames per second
        """
        self.config = config
        self.fps = fps
        self.cooldown_frames = int(fps * 0.25)  # 3 seconds cooldown between reps
        self.state_change_cooldown = int(
            fps * 0.5
        )  # 0.5 seconds cooldown between state changes
        self.last_rep_frame = -self.cooldown_frames
        self.last_state_change_frame = 0
        self.min_knee_angle_this_rep = float('inf')


        # Rep counting
        self.successful_reps = 0
        self.unsuccessful_reps = 0
        self.total_reps = 0
        self.state = "up"  # "up", "going_down", "coming_up"
        self.min_knee_angle_reached = False
        self.bottom_position_frame = 0
        self.bottom_position_held = False
        self._prev_knee_angle = 0
        self._knee_velocity = 0
        self.knee_past_toes = False  # Updated every frame
        self.knee_past_toes_violation = (
            False  # True if violation occurred during current rep
        )

        # Side detection
        self.facing_side: Optional[str] = None
        self.side_determined = False

        # VBT calculator
        self.vbt_calculator = VelocityCalculator(fps=fps)

        # Visualizer
        self.visualizer = SquatVisualizer(config)

        # Voice message player
        self.voice_player = VoiceMessagePlayer(config)

        # Voice message recording for audio merging
        self.voice_messages = []  # List of (timestamp, message_type) tuples

        # Workout state tracking
        self.workout_started = False
        self.workout_ended = False

        # Voice feedback tracking
        self.last_voice_feedback_frame = -self.cooldown_frames
        self.voice_feedback_cooldown_frames = int(
            fps * 3
        )  # 3 seconds between voice messages

        logger.info("Squat exercise analyzer initialized")

        self.anthropometrics = None
        self.segmenter = segmenter

        # Front-view mode and metrics
        self.front_view_mode = False
        self.front_view_metrics = None

        # Experience level thresholds (from config with defaults)
        self.experience_level = (self.config.get("experience", {}) or {}).get(
            "level", "intermediate"
        )
        self.thresholds = self._build_thresholds(self.experience_level)

    def determine_side_from_keypoints(self, keypoints_data: np.ndarray) -> None:
        """
        Determine which side is facing the camera using keypoint analysis.

        Args:
            keypoints_data: YOLO keypoints data for one person
        """
        if not self.side_determined and keypoints_data is not None:
            self.facing_side = determine_facing_side(keypoints_data)
            self.side_determined = True
            logger.info(f"Determined facing side: {self.facing_side}")

    def set_front_view_mode(self, enabled: bool) -> None:
        """
        Enable or disable front-view mode.

        In front-view mode, we compute additional metrics such as hip alignment
        and knees distance, and we do not require left/right facing side.
        """
        self.front_view_mode = bool(enabled)
        if self.front_view_mode:
            logger.warning(
                "Front-view mode enabled: computing hip alignment and knees distance"
            )

    def set_experience_level(self, level: str) -> None:
        """Set user experience level and update thresholds."""
        level = (level or "intermediate").lower()
        if level not in ("beginner", "intermediate", "advanced"):
            level = "intermediate"
        self.experience_level = level
        self.thresholds = self._build_thresholds(level)
        logger.info(f"Experience level set to {level}")

    def _build_thresholds(self, level: str) -> Dict[str, float]:
        """
        Build thresholds primarily from config["angles"], with hold duration from experience.

        Returns dict: knee_min, knee_max, hip_min, hip_max, hold_frames
        """
        # 1) Use explicit angles from config.yaml
        angles_cfg = self.config.get("angles", {})
        knee_cfg = angles_cfg.get("knee", {})
        hip_cfg = angles_cfg.get("hip", {})

        # Fallbacks if angles are missing
        knee_min = float(knee_cfg.get("min_threshold", 80.0))
        knee_max = float(knee_cfg.get("max_threshold", 175.0))
        hip_min = float(hip_cfg.get("min_threshold", 145.0))
        hip_max = float(hip_cfg.get("max_threshold", 195.0))

        # 2) Hold duration derived from experience hold_frames_factor
        exp_cfg = (self.config.get("experience", {}) or {}).get("thresholds", {})
        level = (level or "intermediate").lower()
        level_cfg = exp_cfg.get(level, {})
        # Safe defaults if not present
        default_hold_factors = {
            "beginner": 0.10,
            "intermediate": 0.15,
            "advanced": 0.20,
        }
        hold_factor = float(
            level_cfg.get("hold_frames_factor", default_hold_factors.get(level, 0.15))
        )

        return {
            "knee_min": knee_min,
            "knee_max": knee_max,
            "hip_min": hip_min,
            "hip_max": hip_max,
            "hold_frames": int(self.fps * max(0.0, min(1.0, hold_factor))),
        }

    def get_side_specific_keypoints(self) -> Dict[str, int]:
        """
        Get keypoint indices based on the determined facing side.

        Returns:
            Dictionary with keypoint indices for the detected side
        """
        if self.facing_side == "left":
            return {
                "shoulder": self.config["keypoints"]["left_shoulder"],
                "hip": self.config["keypoints"]["left_hip"],
                "knee": self.config["keypoints"]["left_knee"],
                "ankle": self.config["keypoints"]["left_ankle"],
            }
        else:  # Default to right side
            return {
                "shoulder": self.config["keypoints"]["right_shoulder"],
                "hip": self.config["keypoints"]["right_hip"],
                "knee": self.config["keypoints"]["right_knee"],
                "ankle": self.config["keypoints"]["right_ankle"],
            }

    def calculate_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """
        Calculate angle between three points.

        Args:
            p1, p2, p3: Points as [x, y] coordinates

        Returns:
            Angle in degrees
        """
        # Convert to numpy arrays
        p1, p2, p3 = np.array(p1), np.array(p2), np.array(p3)

        # Calculate vectors
        v1 = p1 - p2
        v2 = p3 - p2

        # Calculate angle
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        cos_angle = np.clip(cos_angle, -1, 1)  # Avoid numerical errors
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def extract_keypoints(self, results) -> Optional[np.ndarray]:
        """
        Extract keypoints from YOLO results.

        Args:
            results: YOLO inference results

        Returns:
            Keypoints array or None if not detected with sufficient confidence
        """
        if results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
            return None

        keypoints = results[0].keypoints.xy[0].cpu().numpy()
        confidences = results[0].keypoints.conf[0].cpu().numpy()

        # Get side-specific keypoints (not used for front-view metrics calculation)
        kpt_indices = self.get_side_specific_keypoints()

        # Check if required keypoints are detected with good confidence
        required_indices = [
            kpt_indices["shoulder"],
            kpt_indices["hip"],
            kpt_indices["knee"],
            kpt_indices["ankle"],
        ]

        for idx in required_indices:
            if confidences[idx] < 0.5:  # Confidence threshold
                return None

        return keypoints

    def _compute_front_view_metrics(self, results) -> Optional[Dict[str, Any]]:
        """
        Compute hip alignment and knees distance for front-view mode.

        Returns a dict with:
            - hip_alignment_angle: angle (deg) between the line connecting hips and horizontal
            - hip_vertical_misalignment: |y_left_hip - y_right_hip| in pixels
            - knees_distance_px: Euclidean distance between knees in pixels
            - knees_distance_norm: knees distance normalized by hip width (if available)
        """
        try:
            if results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
                return None

            keypoints_xy = results[0].keypoints.xy[0].cpu().numpy()
            confidences = results[0].keypoints.conf[0].cpu().numpy()
            kpt = self.config["keypoints"]

            li = kpt.get("left_hip")
            ri = kpt.get("right_hip")
            lk = kpt.get("left_knee")
            rk = kpt.get("right_knee")

            # Validate presence and minimum confidence
            needed = [li, ri, lk, rk]
            if any(i is None for i in needed):
                return None
            if any(confidences[i] < 0.35 for i in needed):
                return None

            left_hip = keypoints_xy[li]
            right_hip = keypoints_xy[ri]
            left_knee = keypoints_xy[lk]
            right_knee = keypoints_xy[rk]

            # Hip alignment angle relative to horizontal
            dy = float(left_hip[1] - right_hip[1])
            dx = float(left_hip[0] - right_hip[0])
            if dx == 0:
                hip_alignment_angle = 90.0
            else:
                hip_alignment_angle = abs(math.degrees(math.atan2(dy, dx)))
                # fold to [0,90]
                if hip_alignment_angle > 90:
                    hip_alignment_angle = 180.0 - hip_alignment_angle

            hip_vertical_misalignment = abs(dy)

            # Knees distance
            knees_distance_px = float(np.linalg.norm(left_knee[:2] - right_knee[:2]))

            # Normalize by hip width when available
            hip_width = float(np.linalg.norm(left_hip[:2] - right_hip[:2]))
            knees_distance_norm = (
                knees_distance_px / hip_width if hip_width > 1.0 else None
            )

            return {
                "hip_alignment_angle": hip_alignment_angle,
                "hip_vertical_misalignment": hip_vertical_misalignment,
                "knees_distance_px": knees_distance_px,
                "knees_distance_norm": knees_distance_norm,
            }
        except Exception as e:
            logger.debug(f"Front-view metrics error: {e}")
            return None

    def _is_knee_past_toes(
        self, knee_point: np.ndarray, ankle_point: np.ndarray
    ) -> bool:
        """
        Estimate whether the knee has passed in front of the toes in the camera plane.

        Uses ankle as a heel proxy and estimates toe position along the facing direction
        by approximating foot length as a proportion of shank length.

        Args:
            knee_point: [x, y] knee coordinates
            ankle_point: [x, y] ankle coordinates

        Returns:
            True if knee appears past toes, otherwise False
        """
        try:
            knee_point = np.array(knee_point)
            ankle_point = np.array(ankle_point)

            # Horizontal direction based on facing side
            # If facing left, forward direction is negative X; else positive X
            forward_dir = -1 if self.facing_side == "left" else 1

            # Estimate foot length from shank length (knee-ankle)
            shank_length = float(np.linalg.norm(knee_point - ankle_point))
            foot_length_estimate = 0.62 * shank_length  # anthropometric ratio

            ankle_x = float(ankle_point[0])
            knee_x = float(knee_point[0])
            toes_x_est = ankle_x + forward_dir * foot_length_estimate

            # Knee past toes if it exceeds estimated toes position in forward direction
            if forward_dir > 0:
                return knee_x > toes_x_est
            else:
                return knee_x < toes_x_est
        except Exception:
            return False

    def update_rep_count(
        self, knee_angle: float, hip_angle: float, frame_number: int
    ) -> None:
        """
        Update rep count based on knee angle movement with improved logic.

        Args:
            knee_angle: Current knee angle in degrees
            hip_angle: Current hip angle in degrees
            frame_number: Current frame number
        """
        # Thresholds depend on experience level
        knee_min = self.thresholds["knee_min"]
        knee_max = self.thresholds["knee_max"]
        hip_min = self.thresholds["hip_min"]
        hip_max = self.thresholds["hip_max"]

        # Check if hip angle is in valid range
        hip_in_range = hip_min <= hip_angle <= hip_max

        # Prevent rapid state changes
        state_change_allowed = (
            frame_number - self.last_state_change_frame > self.state_change_cooldown
        )

        # Calculate angle velocity (change per frame)
        if not hasattr(self, "_prev_knee_angle"):
            self._prev_knee_angle = knee_angle
            self._knee_velocity = 0
        else:
            self._knee_velocity = knee_angle - self._prev_knee_angle
            self._prev_knee_angle = knee_angle

        # Enhanced state detection with velocity consideration
        if (
            self.state == "up"
            and knee_angle < knee_max - 10
            and self._knee_velocity < 0
            and state_change_allowed
        ):
            # Starting to go down with clear downward movement
            self.state = "going_down"
            self.min_knee_angle_reached = False
            self.bottom_position_held = False
            self.min_knee_angle_this_rep = float('inf')  # Reset for new rep
            self.last_state_change_frame = frame_number
            logger.debug(
                f"State changed to GOING_DOWN | Frame: {frame_number} | Knee: {knee_angle:.1f}° | Velocity: {self._knee_velocity:.2f}"
            )

        elif self.state == "going_down":
            # Track minimum knee angle during descent
            self.min_knee_angle_this_rep = min(self.min_knee_angle_this_rep, knee_angle)
            
            # Check if reached minimum depth threshold FIRST
            if knee_angle <= knee_min:
                # Reached minimum threshold depth
                if not self.min_knee_angle_reached:
                    self.min_knee_angle_reached = True
                    self.bottom_position_frame = frame_number
                    logger.debug(
                        f"Bottom position reached | Frame: {frame_number} | Knee: {knee_angle:.1f}° | "
                        f"Min this rep: {self.min_knee_angle_this_rep:.1f}° | Hip: {hip_angle:.1f}° | "
                        f"Hip in range: {hip_in_range} | Velocity: {self._knee_velocity:.2f}"
                    )
                else:
                    # Check if holding the bottom position long enough
                    frames_held = frame_number - self.bottom_position_frame
                    if frames_held >= self.thresholds["hold_frames"]:
                        self.bottom_position_held = True
                        logger.debug(
                            f"Bottom position held for {frames_held} frames (required: {self.thresholds['hold_frames']}) | Frame: {frame_number}"
                        )

            # Check if started coming back up (AFTER depth check)
            # Only transition if we're clearly moving upward
            if (
                self.min_knee_angle_reached  # Must have reached depth first
                and knee_angle > knee_min + 5
                and self._knee_velocity > 0
                and state_change_allowed
            ):
                # Moving back up from bottom position
                self.state = "coming_up"
                self.last_state_change_frame = frame_number
                logger.debug(
                    f"Started coming up from bottom | Frame: {frame_number} | Knee: {knee_angle:.1f}° | "
                    f"Min reached: {self.min_knee_angle_this_rep:.1f}° | Bottom reached: {self.min_knee_angle_reached} | "
                    f"Bottom held: {self.bottom_position_held} | Velocity: {self._knee_velocity:.2f}"
                )

        elif self.state == "coming_up":
            # Continue tracking minimum (in case angle decreases slightly during ascent)
            self.min_knee_angle_this_rep = min(self.min_knee_angle_this_rep, knee_angle)
            
            # Check if fully extended
            if knee_angle > knee_max - 5 and self._knee_velocity >= -1:
                # Fully extended at top with controlled movement
                # Only count rep if we actually went down to bottom position
                if (
                    frame_number - self.last_rep_frame > self.cooldown_frames
                    and self.min_knee_angle_reached
                    and self.bottom_position_held
                ):
                    self.total_reps += 1
                    self.last_rep_frame = frame_number
                    self.last_state_change_frame = frame_number

                    # Determine if successful based on form criteria
                    form_correct = (
                        self.min_knee_angle_reached
                        and self.bottom_position_held
                        and hip_in_range
                        and not self.knee_past_toes_violation
                    )

                    if form_correct:
                        self.successful_reps += 1
                        logger.info(
                            f"✅ Successful rep #{self.successful_reps} | Frame: {frame_number} | "
                            f"Min Knee: {self.min_knee_angle_this_rep:.1f}° | Current Knee: {knee_angle:.1f}° | Hip: {hip_angle:.1f}°"
                        )
                    else:
                        self.unsuccessful_reps += 1
                        # Determine specific form issue for targeted feedback
                        if self.knee_past_toes_violation:
                            correction_type = "knees_over_toes"
                        elif not hip_in_range:
                            correction_type = self._determine_form_issue(
                                self.min_knee_angle_this_rep, hip_angle, knee_min, hip_min, hip_max
                            )
                        else:
                            correction_type = "generic"

                        # Play form correction voice message for unsuccessful rep (with cooldown)
                        if (
                            frame_number - self.last_voice_feedback_frame
                            > self.voice_feedback_cooldown_frames
                        ):
                            self.voice_player.play_form_correction(correction_type)
                            # Record timestamp for voice message
                            self.voice_messages.append(
                                (
                                    frame_number / self.fps,
                                    f"form_correction_{correction_type}",
                                )
                            )
                            self.last_voice_feedback_frame = frame_number
                            logger.warning(
                                f"❌ Unsuccessful rep #{self.unsuccessful_reps} | Frame: {frame_number} | "
                                f"Form issues - Depth OK: {self.min_knee_angle_reached}, Held: {self.bottom_position_held}, "
                                f"Hip in range: {hip_in_range}, Knees over toes: {self.knee_past_toes_violation} | "
                                f"Min Knee: {self.min_knee_angle_this_rep:.1f}° | Current Knee: {knee_angle:.1f}° | Hip: {hip_angle:.1f}° | Issue: {correction_type}"
                            )

                    # Reset for next rep
                    self.state = "up"
                    self.min_knee_angle_this_rep = float('inf')
                    logger.debug(f"Rep completed, reset to UP | Frame: {frame_number}")

                elif frame_number - self.last_rep_frame > self.cooldown_frames:
                    # User went back up but didn't reach proper bottom position or didn't hold it
                    self.state = "up"  # Reset to up position
                    self.total_reps += 1
                    self.last_rep_frame = frame_number
                    self.last_state_change_frame = frame_number
                    self.unsuccessful_reps += 1

                    # Determine specific form issue for targeted feedback
                    if not self.min_knee_angle_reached:
                        correction_type = "incomplete_depth"
                    elif not self.bottom_position_held:
                        correction_type = "insufficient_hold"  # New feedback type for not holding bottom
                    else:
                        correction_type = "incomplete_depth"

                    # Play form correction voice message for unsuccessful rep (with cooldown)
                    if (
                        frame_number - self.last_voice_feedback_frame
                        > self.voice_feedback_cooldown_frames
                    ):
                        self.voice_player.play_form_correction(correction_type)
                        # Record timestamp for voice message
                        self.voice_messages.append(
                            (
                                frame_number / self.fps,
                                f"form_correction_{correction_type}",
                            )
                        )
                        self.last_voice_feedback_frame = frame_number

                        logger.warning(
                            f"❌ Unsuccessful rep #{self.unsuccessful_reps} | Frame: {frame_number} | "
                            f"Incomplete rep - Depth reached: {self.min_knee_angle_reached}, Held: {self.bottom_position_held} | "
                            f"Min Knee: {self.min_knee_angle_this_rep:.1f}° | Current Knee: {knee_angle:.1f}° | Hip: {hip_angle:.1f}° | Issue: {correction_type}"
                        )
                    
                    # Reset for next rep
                    self.min_knee_angle_this_rep = float('inf')

    def process_frame(
        self, frame: np.ndarray, results, frame_number: int
    ) -> np.ndarray:
        """
        Process a single frame for squat analysis.

        Args:
            frame: Input video frame
            results: YOLO inference results
            frame_number: Current frame number

        Returns:
            Processed frame with visualizations
        """
        # Play start workout message on first frame with valid keypoints
        if not self.workout_started:
            keypoints_check = self.extract_keypoints(results)
            if keypoints_check is not None:
                self.voice_player.play_start_workout()
                # Record timestamp for voice message
                self.voice_messages.append((frame_number / self.fps, "start_workout"))
                self.workout_started = True
                logger.info("Workout started - playing start message")

        # Extract keypoints
        keypoints = self.extract_keypoints(results)

        if keypoints is None:
            # No valid keypoints detected, return original frame
            # Reset velocity tracking when no keypoints detected
            if hasattr(self, "_prev_knee_angle"):
                delattr(self, "_prev_knee_angle")
            return frame

        # Initialize previous angle on first detection
        if not hasattr(self, "_prev_knee_angle"):
            # Get side-specific keypoint indices
            kpt_indices = self.get_side_specific_keypoints()

            # Extract relevant points
            hip_point = keypoints[kpt_indices["hip"]]
            knee_point = keypoints[kpt_indices["knee"]]
            ankle_point = keypoints[kpt_indices["ankle"]]

            # Calculate initial angle
            initial_angle = self.calculate_angle(hip_point, knee_point, ankle_point)
            self._prev_knee_angle = initial_angle
            self._knee_velocity = 0

        # Determine side if not already done and not in front-view mode
        if not self.front_view_mode and not self.side_determined:
            if results[0].keypoints is not None and len(results[0].keypoints.data) > 0:
                full_keypoints = results[0].keypoints.data[0].cpu().numpy()
                self.determine_side_from_keypoints(full_keypoints)

        # Get side-specific keypoint indices
        kpt_indices = self.get_side_specific_keypoints()

        # Extract relevant points
        shoulder_point = keypoints[kpt_indices["shoulder"]]
        hip_point = keypoints[kpt_indices["hip"]]
        knee_point = keypoints[kpt_indices["knee"]]
        ankle_point = keypoints[kpt_indices["ankle"]]

        # Calculate angles
        # Knee angle: hip-knee-ankle
        knee_angle = self.calculate_angle(hip_point, knee_point, ankle_point)

        # Hip angle: shoulder-hip-knee
        hip_angle = self.calculate_angle(shoulder_point, hip_point, knee_point)

        # Update knee-over-toes estimate for current frame
        self.knee_past_toes = self._is_knee_past_toes(knee_point, ankle_point)

        # Update violation tracking during movement
        if (
            self.state == "up"
            and knee_angle < self.config["angles"]["knee"]["max_threshold"] - 10
        ):
            # Starting a new descent; reset violation when movement begins
            self.knee_past_toes_violation = False
        elif self.state in ("going_down", "coming_up") and self.knee_past_toes:
            self.knee_past_toes_violation = True

        # Update rep count
        self.update_rep_count(knee_angle, hip_angle, frame_number)

        # Add VBT data
        try:
            # Prepare keypoints for VBT (hip, knee, ankle) with confidence
            confidences = results[0].keypoints.conf[0].cpu().numpy()
            hip_idx = kpt_indices["hip"]
            knee_idx = kpt_indices["knee"]
            ankle_idx = kpt_indices["ankle"]

            vbt_keypoints = np.array(
                [
                    [
                        float(hip_point[0]),
                        float(hip_point[1]),
                        float(confidences[hip_idx]),
                    ],
                    [
                        float(knee_point[0]),
                        float(knee_point[1]),
                        float(confidences[knee_idx]),
                    ],
                    [
                        float(ankle_point[0]),
                        float(ankle_point[1]),
                        float(confidences[ankle_idx]),
                    ],
                ]
            )

            # Map detailed state to VBT stages expected by the calculator
            if self.state == "going_down":
                vbt_stage = "down"
            else:  # "coming_up" or "up"
                vbt_stage = "up"

            self.vbt_calculator.add_frame_data(
                frame_number=frame_number,
                keypoints=vbt_keypoints,
                rep_count=self.total_reps,
                stage=vbt_stage,
                angle=knee_angle,
            )
        except Exception as e:
            logger.debug(f"VBT calculation error: {e}")

        # Compute anthropometrics once when we have valid keypoints and confidences
        try:
            if self.anthropometrics is None:
                confidences_full = results[0].keypoints.conf[0].cpu().numpy()
                keypoints_xy_full = results[0].keypoints.xy[0].cpu().numpy()
                self.anthropometrics = compute_anthropometrics(
                    keypoints_xy_full, confidences_full, self.config["keypoints"]
                )
                logger.info("Anthropometrics computed")
        except Exception as e:
            logger.debug(f"Anthropometrics computation error: {e}")

        # Draw visualization
        frame = self.visualizer.visualize(
            frame,
            keypoints,
            knee_angle,
            hip_angle,
            self.successful_reps,
            self.unsuccessful_reps,
            self.total_reps,
            self.state,
            self.facing_side or "right",
        )

        # Draw front-view overlays and compute metrics when enabled
        if self.front_view_mode:
            self.front_view_metrics = self._compute_front_view_metrics(results)
            if self.front_view_metrics is not None:
                try:
                    frame = self.visualizer.draw_front_view_metrics(
                        frame,
                        results[0].keypoints.xy[0].cpu().numpy(),
                        self.front_view_metrics,
                        self.config["keypoints"],
                    )
                except Exception as e:
                    logger.debug(f"Front-view overlay error: {e}")

        # Optional: compute back curvature when segmentation is enabled and mask is available
        try:
            if hasattr(self, "segmenter") and self.segmenter is not None:
                mask = self.segmenter.segment_person(frame)
                if mask is not None:
                    curvature_info = compute_back_curvature(
                        mask,
                        results[0].keypoints.xy[0].cpu().numpy(),
                        self.config["keypoints"],
                        self.facing_side or "right",
                    )
                    # Attach to self for metadata access later
                    setattr(self, "back_curvature", curvature_info)
        except Exception as e:
            logger.debug(f"Back curvature computation error: {e}")

        return frame

    def finalize_analysis(self, output_dir: str, timestamp: str = None) -> None:
        """
        Finalize analysis and save VBT results.

        Args:
            output_dir: Directory to save results
            timestamp: Optional timestamp to use for VBT analysis filename
        """
        # Play end workout message and wait for it to finish
        if not self.workout_ended:
            self.voice_player.play_end_workout_and_wait()
            # Record timestamp for voice message
            if self.voice_messages:  # Get last timestamp if available
                last_timestamp = self.voice_messages[-1][0] + 1.0  # Add 1 second buffer
            else:
                last_timestamp = 0
            self.voice_messages.append((last_timestamp, "end_workout"))
            self.workout_ended = True
            logger.info("Workout ended - end message completed")

        try:
            # Finalize VBT analysis
            self.vbt_calculator.finalize_analysis()
            vbt_file_path = self.vbt_calculator.save_to_json(
                output_dir=output_dir, exercise_name="squat", timestamp=timestamp
            )
            logger.info(f"VBT analysis saved to: {vbt_file_path}")
        except Exception as e:
            logger.warning(f"VBT analysis error: {e}")

        # Log final results
        logger.success(
            f"Final results - Successful: {self.successful_reps}, "
            f"Unsuccessful: {self.unsuccessful_reps}, Total: {self.total_reps}"
        )

        # Cleanup voice player
        self.voice_player.cleanup()

    def _determine_form_issue(
        self,
        knee_angle: float,
        hip_angle: float,
        knee_min_threshold: float,
        hip_min_threshold: float,
        hip_max_threshold: float,
    ) -> str:
        """
        Determine specific form issue based on angle measurements.

        Args:
            knee_angle: Current knee angle in degrees
            hip_angle: Current hip angle in degrees
            knee_min_threshold: Minimum acceptable knee angle
            hip_min_threshold: Minimum acceptable hip angle
            hip_max_threshold: Maximum acceptable hip angle

        Returns:
            String indicating the type of form issue detected
        """
        # Check for specific form issues based on angle thresholds
        if knee_angle < 70:  # Severely shallow squat
            return "limited_depth"
        elif hip_angle < hip_min_threshold - 10:  # Excessive forward lean
            return "forward_lean"
        elif knee_angle > 170:  # Not bending knees enough
            return "insufficient_knee_bend"
        elif hip_angle > hip_max_threshold + 10:  # Hyperextending back
            return "hyperextension"
        else:
            # Default to generic form correction
            return "generic"

    def get_exercise_name(self) -> str:
        """Get the exercise name."""
        return "squat"

    def get_results(self) -> Dict[str, Any]:
        """
        Get current analysis results.

        Returns:
            Dictionary with current results
        """
        results = {
            "successful_reps": self.successful_reps,
            "unsuccessful_reps": self.unsuccessful_reps,
            "total_reps": self.total_reps,
            "facing_side": self.facing_side,
            "current_state": self.state,
        }
        # Attach front-view data if available
        results.update(
            {
                "front_view_mode": self.front_view_mode,
                "front_view_metrics": self.front_view_metrics,
            }
        )
        return results

    def get_anthropometrics(self) -> Optional[Dict[str, Any]]:
        """Return computed anthropometrics if available."""
        return self.anthropometrics

    def get_voice_messages(self) -> list:
        """
        Get recorded voice messages with timestamps.

        Returns:
            List of (timestamp, message_type) tuples
        """
        return self.voice_messages.copy()
