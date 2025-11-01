"""
Enhanced video processing utilities with automatic rotation handling using ffmpeg.
"""

import os
import cv2
import ffmpeg
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from loguru import logger

# Import required modules for the merged VideoProcessor class
from api.engine.audio_processing import SynchronizedOutputManager
from api.engine.segmenter import PersonSegmenter
from api.engine.exercises.exercise_manager import ExerciseManager


class VideoProcessor:
    """Comprehensive video processor with automatic rotation handling and exercise analysis."""

    def __init__(
        self,
        config,
        exercise_type: str,
        use_webcam: bool = False,
        webcam_id: int = 0,
        video_path: str = None,
        force_front_view: bool = False,
        experience_level: str = "intermediate",
    ):
        """
        Initialize the video processor.

        Args:
            config: Configuration dictionary
            exercise_type: Type of exercise
            use_webcam: Whether to use webcam
            webcam_id: Webcam device ID
            video_path: Path to video file
        """
        self.config = config
        self.exercise_type = exercise_type
        self.use_webcam = use_webcam
        self.webcam_id = webcam_id
        self.video_path = video_path
        self.force_front_view = force_front_view
        self.experience_level = experience_level

        # Initialize YOLO model
        self.model = YOLO(config["paths"]["model"])

        # Initialize segmentation model if enabled
        self.segmenter = None
        if config.get("segmentation", {}).get("enabled", True):
            segmentation_model_path = config["paths"]["segmentation_model"]
            self.segmenter = PersonSegmenter(segmentation_model_path)

        # Setup video capture
        self._setup_video_capture()

        # Get video properties
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) if not use_webcam else 30
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if not use_webcam:
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Detect rotation for video files
            self.rotation_code = self.detect_rotation(self.video_path)
            # Adjust dimensions based on rotation
            if self.rotation_code in [1, 3]:  # 90 or 270 degrees
                self.width, self.height = self.height, self.width
        else:
            self.total_frames = float("inf")
            self.rotation_code = 0  # No rotation for webcam

        # Setup synchronized output manager
        self.output_manager = SynchronizedOutputManager(
            config, config["paths"]["output_dir"]
        )

        # Setup output
        self._setup_output()

        # Initialize exercise manager
        self.exercise_manager = ExerciseManager(config, exercise_type, fps=self.fps)
        if hasattr(self.exercise_manager.exercise, "set_experience_level"):
            self.exercise_manager.exercise.set_experience_level(self.experience_level)
        if self.force_front_view and hasattr(
            self.exercise_manager.exercise, "set_front_view_mode"
        ):
            self.exercise_manager.exercise.set_front_view_mode(True)

    def _setup_video_capture(self):
        """Setup video capture."""
        if self.use_webcam:
            self.cap = cv2.VideoCapture(self.webcam_id)
        else:
            if not self.video_path:
                self.video_path = self.config["paths"]["input_video"]

            if not os.path.exists(self.video_path):
                raise FileNotFoundError(f"Video file not found: {self.video_path}")

            self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            source = (
                f"webcam {self.webcam_id}"
                if self.use_webcam
                else f"video {self.video_path}"
            )
            raise IOError(f"Could not open {source}")

    def _setup_output(self):
        """Setup output video writer."""
        # Generate output filename
        if self.use_webcam:
            prefix = f"webcam_{self.webcam_id}_squat"
        else:
            base_name = os.path.splitext(os.path.basename(self.video_path))[0]
            prefix = f"{base_name}_squat"

        # Get synchronized video output path
        self.output_path = self.output_manager.get_video_output_path(prefix)

        # Setup video writer with correct dimensions (accounting for rotation)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, (self.width, self.height)
        )

        # Setup raw input video writer for webcam
        if self.use_webcam:
            raw_prefix = f"webcam_{self.webcam_id}_raw"
            raw_output_path = self.output_manager.get_video_output_path(
                raw_prefix, suffix="raw"
            )
            self.raw_video_writer = cv2.VideoWriter(
                raw_output_path, fourcc, self.fps, (self.width, self.height)
            )
            self.raw_output_path = raw_output_path
            logger.info(f"Raw webcam input will be saved to: {raw_output_path}")
        else:
            self.raw_video_writer = None
            self.raw_output_path = None

    def _setup_audio_output(self):
        """Setup audio output for voice messages."""
        if self.use_webcam:
            return

        # Prepare output directory
        output_dir = self.config["paths"]["output_dir"]
        os.makedirs(output_dir, exist_ok=True)

        # Generate audio output filename
        base_name = os.path.splitext(os.path.basename(self.video_path))[0]
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_output_filename = f"{base_name}_voice_{timestamp}.mp3"
        self.audio_output_path = os.path.join(output_dir, audio_output_filename)

        # Create an empty audio file to collect voice messages
        # We'll use this to store voice feedback during processing
        self.voice_messages = []
        self.voice_message_times = []

    def auto_rotate_frame(self, frame: np.ndarray, rotation_code: int) -> np.ndarray:
        """
        Automatically rotate a frame based on rotation code.

        Args:
            frame: Input frame
            rotation_code: Rotation code (0, 1, 2, 3 for 0, 90, 180, 270 degrees clockwise)

        Returns:
            Rotated frame
        """
        if rotation_code == 0:
            return frame
        elif rotation_code == 1:  # 90 degrees clockwise
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation_code == 2:  # 180 degrees
            return cv2.rotate(frame, cv2.ROTATE_180)
        elif rotation_code == 3:  # 270 degrees clockwise (90 counter-clockwise)
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        return frame

    def detect_rotation(self, video_path: str) -> int:
        """
        Detect video rotation from metadata using ffmpeg.

        Args:
            video_path: Path to video file

        Returns:
            Rotation code (0, 1, 2, 3 for 0, 90, 180, 270 degrees)
        """
        try:
            # Check if file exists
            if not os.path.exists(video_path):
                logger.error(f"Video file not found: {video_path}")
                return 0

            # Use ffmpeg to probe video metadata
            probe = ffmpeg.probe(video_path)
            video_stream = next(
                (
                    stream
                    for stream in probe["streams"]
                    if stream["codec_type"] == "video"
                ),
                None,
            )

            if video_stream:
                # Print debug information
                logger.debug(f"Video stream info: {video_stream}")

                # Check for rotation in side_data_list (newer method)
                if "side_data_list" in video_stream:
                    for side_data in video_stream["side_data_list"]:
                        if "rotation" in side_data:
                            rotation = int(float(side_data["rotation"]))
                            logger.info(f"Detected rotation from side_data: {rotation}")

                            # Convert rotation to our code system (0, 1, 2, 3 for 0, 90, 180, 270 degrees)
                            # Note: ffmpeg rotation is counterclockwise, so we need to convert
                            if rotation == 0:
                                return 0
                            elif rotation == -90 or rotation == 90:
                                return 1
                            elif rotation == 180 or rotation == -180:
                                return 2
                            elif rotation == -270 or rotation == 270:
                                return 3

                # Check for rotation tag in tags (older method)
                if "tags" in video_stream:
                    logger.debug(f"Video tags: {video_stream['tags']}")
                    # Check for rotation tag
                    rotation = video_stream["tags"].get("rotate", 0)
                    if isinstance(rotation, str):
                        rotation = int(rotation)

                    logger.info(f"Detected rotation from tags: {rotation}")

                    # Convert rotation to our code system (0, 1, 2, 3 for 0, 90, 180, 270 degrees)
                    if rotation == 0:
                        return 0
                    elif rotation == 90:
                        return 1
                    elif rotation == 180:
                        return 2
                    elif rotation == 270:
                        return 3

            logger.info("No rotation detected, returning 0")
            return 0  # Default no rotation
        except Exception as e:
            # If ffmpeg fails, return 0 (no rotation)
            logger.error(f"Error detecting rotation: {e}")
            return 0

    def process(self):
        """Process the video."""
        show_viz = self.config["video"].get("show_visualize", False)

        # Create a wrapper function that applies rotation during countdown
        def get_corrected_frame():
            ret, frame = self.cap.read()
            if not ret:
                return ret, frame

            # Apply automatic rotation correction for video files during countdown
            if not self.use_webcam and self.rotation_code != 0:
                frame = self.auto_rotate_frame(frame, self.rotation_code)

            return ret, frame

        # Perform countdown
        self.exercise_manager.perform_countdown(
            self.cap,
            show_viz=show_viz,
            frame_processor=get_corrected_frame,
        )

        # If not forced front-view, try side positioning; else skip
        if not self.force_front_view:
            logger.info("Countdown completed. Starting side visibility detection...")

            positioning_successful = self.exercise_manager.wait_for_optimal_positioning(
                cap=self.cap,
                show_viz=show_viz,
                frame_processor=get_corrected_frame,
                model=self.model,
            )

            if not positioning_successful:
                logger.error("Side visibility detection failed or was interrupted")
                return
        else:
            logger.warning("Front-view forced: skipping side visibility detection")

        logger.success(
            "Side visibility detection completed! Starting exercise analysis..."
        )

        if not self.use_webcam:
            progress_bar = tqdm(
                total=self.total_frames,
                desc=f"Processing {self.exercise_manager.exercise_name} exercise",
                unit="frames",
            )
        else:
            logger.info(
                f"Processing webcam feed ({self.exercise_manager.exercise_name} exercise). Press 'q' to quit."
            )
            logger.info("Raw webcam input will be recorded alongside processed output.")

        frame_number = 0

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break

                frame_number += 1

                # Apply automatic rotation correction for video files
                if not self.use_webcam and self.rotation_code != 0:
                    frame = self.auto_rotate_frame(frame, self.rotation_code)

                # Save raw webcam frame if using webcam
                if self.use_webcam and self.raw_video_writer:
                    self.raw_video_writer.write(frame)

                # Run pose estimation
                results = self.model(frame, verbose=False)

                # Validation: detection zone (middle third) and multi-person stop
                # Compute zone bounds
                zone_x1 = int(self.width / 3)
                zone_x2 = int(2 * self.width / 3)
                persons_in_zone = 0
                try:
                    kp = results[0].keypoints
                    boxes = results[0].boxes if hasattr(results[0], "boxes") else None
                    # Count persons by keypoint centroids falling in zone
                    if kp is not None and len(kp.xy) > 0:
                        for person_idx in range(kp.xy.shape[0]):
                            pts = kp.xy[person_idx].cpu().numpy()
                            valid = pts[:, 0] > 0
                            if np.any(valid):
                                cx = float(np.nanmean(pts[valid, 0]))
                                if zone_x1 <= cx <= zone_x2:
                                    persons_in_zone += 1
                    # Fallback using boxes centers if available
                    elif boxes is not None and hasattr(boxes, "xyxy"):
                        bb = boxes.xyxy.cpu().numpy()
                        for b in bb:
                            cx = float(0.5 * (b[0] + b[2]))
                            if zone_x1 <= cx <= zone_x2:
                                persons_in_zone += 1
                except Exception as e:
                    logger.debug(f"Zone/person counting error: {e}")

                # Visualize zone
                cv2.rectangle(
                    frame, (zone_x1, 0), (zone_x2, self.height), (0, 200, 255), 2
                )
                if persons_in_zone >= 2:
                    logger.error(
                        "Multiple persons detected in detection zone; stopping workout"
                    )
                    # Write the current frame with overlay then stop
                    if show_viz:
                        cv2.putText(
                            frame,
                            "Multiple persons in zone - stopping",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (0, 0, 255),
                            2,
                        )
                        cv2.imshow("AI Trainer - Squat Analysis", frame)
                        cv2.waitKey(1)
                    break

                # Process frame with exercise analyzer
                processed_frame = self.exercise_manager.process_frame(
                    frame, results, frame_number
                )

                # Apply segmentation if enabled
                if self.segmenter is not None:
                    mask = self.segmenter.segment_person(frame)
                    if mask is not None:
                        # Get segmentation settings from config
                        seg_config = self.config.get("segmentation", {})
                        overlay_alpha = seg_config.get("overlay_alpha", 0.3)
                        contour_color = tuple(
                            seg_config.get("contour_color", [0, 255, 0])
                        )
                        contour_thickness = seg_config.get("contour_thickness", 2)

                        # Apply mask overlay
                        processed_frame = self.segmenter.apply_mask_overlay(
                            processed_frame, mask, contour_color, overlay_alpha
                        )

                        # Draw mask contour
                        processed_frame = self.segmenter.draw_mask_contour(
                            processed_frame, mask, contour_color, contour_thickness
                        )

                # Show visualization if enabled
                if show_viz:
                    cv2.imshow("AI Trainer - Squat Analysis", processed_frame)
                    if cv2.waitKey(1) & 0xFF in [ord("q"), ord("Q")]:
                        break

                # Write processed frame to output
                self.video_writer.write(processed_frame)

                if not self.use_webcam:
                    progress_bar.update(1)

        finally:
            # Cleanup
            if not self.use_webcam:
                progress_bar.close()

            self.cap.release()
            self.video_writer.release()

            # Close raw video writer if it exists
            if self.raw_video_writer:
                self.raw_video_writer.release()
                logger.info(f"Raw webcam input saved to: {self.raw_output_path}")

            cv2.destroyAllWindows()

            # Finalize exercise analysis with synchronized timestamp
            synchronized_timestamp = self.output_manager.get_base_filename()
            self.exercise_manager.finalize_analysis(
                self.config["paths"]["output_dir"], synchronized_timestamp
            )

            # Create synchronized outputs
            self._create_synchronized_outputs()

            # Print results
            results = self.exercise_manager.get_results()
            logger.info("\nProcessing complete!")
            logger.info(f"Total frames processed: {frame_number}")
            logger.info(f"Successful reps: {results['successful_reps']}")
            logger.info(f"Unsuccessful reps: {results['unsuccessful_reps']}")
            logger.info(f"Total reps: {results['total_reps']}")
            logger.info(f"Detected facing side: {results['facing_side']}")
            logger.info(f"Output video saved to: {self.output_path}")

            # Show raw video path if using webcam
            if self.use_webcam and self.raw_output_path:
                logger.info(f"Raw webcam input saved to: {self.raw_output_path}")

            # Print synchronized output information
            base_filename = self.output_manager.get_base_filename()
            logger.info(f"Synchronized outputs created with timestamp: {base_filename}")

    def _create_synchronized_outputs(self):
        """Create synchronized video, audio, and data outputs."""
        if self.use_webcam:
            return

        try:
            # Get voice messages from exercise manager
            voice_messages = self.exercise_manager.get_voice_messages()

            # Record voice messages in the synchronized output manager
            for timestamp, message_type in voice_messages:
                self.output_manager.record_voice_message(message_type, timestamp)

            # Calculate video duration
            duration = self.total_frames / self.fps

            # Save synchronized metadata
            metadata = {
                "input_video": self.video_path,
                "output_video": self.output_path,
                "duration": duration,
                "fps": self.fps,
                "total_frames": self.total_frames,
                "voice_messages_count": len(voice_messages),
                "voice_messages": voice_messages,
                "anthropometrics": self.exercise_manager.get_anthropometrics(),
                "back_curvature": getattr(
                    self.exercise_manager, "back_curvature", None
                ),
            }

            metadata_path = self.output_manager.save_synchronized_metadata(metadata)

            # Always create audio track if voice messages exist
            if voice_messages:
                audio_path = self.output_manager.create_audio_track(duration)
                if audio_path:
                    # Generate final merged output
                    final_output_path = self.output_path.replace(".mp4", "_final.mp4")
                    if self.output_manager.merge_video_audio(
                        self.output_path, audio_path, final_output_path
                    ):
                        logger.info(f"Final merged video saved to: {final_output_path}")
                    else:
                        logger.warning(
                            f"Could not merge audio with video. Audio track saved to: {audio_path}"
                        )
                else:
                    logger.warning("Could not create audio track")
            else:
                logger.info("No voice messages to process for audio creation")

            # Print synchronized output information
            base_filename = self.output_manager.get_base_filename()
            logger.info(f"Synchronized outputs created with timestamp: {base_filename}")
            logger.info(f"Metadata saved to: {metadata_path}")

        except Exception as e:
            logger.warning(f"Could not create synchronized outputs: {e}")
