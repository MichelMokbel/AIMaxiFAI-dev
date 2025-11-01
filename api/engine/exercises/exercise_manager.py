"""
Exercise management utilities for AI Trainer application.

This module handles exercise-specific logic, including:
- Exercise instantiation
- Exercise state management
- Coordination between video processing and exercise analysis
"""

from loguru import logger
from typing import Dict, Any, Optional

from api.engine.core.utils import start_countdown, side_visibility_detector


class ExerciseManager:
    """Manager for exercise-specific logic and coordination."""

    def __init__(self, config: Dict[str, Any], exercise_type: str, fps: float = 30.0):
        """
        Initialize the exercise manager.

        Args:
            config: Configuration dictionary
            exercise_type: Type of exercise to analyze
            fps: Video frames per second
        """
        self.config = config
        self.exercise_type = exercise_type
        self.fps = fps

        # Initialize exercise analyzer
        self.exercise = self.create_exercise(exercise_type, config, fps=fps)

        logger.info(f"Exercise manager initialized for {exercise_type} analysis")

    def create_exercise(
        self, exercise_type: str, config: Dict[str, Any], fps: float = 30.0
    ):
        """
        Create an exercise analyzer of the specified type.

        Args:
            exercise_type: Type of exercise to create
            config: Exercise-specific configuration
            fps: Video frames per second

        Returns:
            Exercise analyzer instance

        Raises:
            ValueError: If exercise type is not supported
        """
        if exercise_type == "squat":
            from api.engine.exercises.squat import SquatExercise

            return SquatExercise(config, fps=fps)
        else:
            raise ValueError(
                f"Exercise type '{exercise_type}' not supported in new implementation. Only 'squat' is currently available."
            )

    def perform_countdown(self, cap, show_viz: bool = True, frame_processor=None):
        """
        Perform countdown before starting exercise analysis.

        Args:
            cap: Video capture object
            show_viz: Whether to show visualization
            frame_processor: Optional frame processor function
        """
        countdown_duration = self.config.get("countdown", {}).get("time", 5)
        start_countdown(
            cap,
            fps=self.fps,
            show_viz=show_viz,
            frame_processor=frame_processor,
            countdown_duration=countdown_duration,
        )

    def wait_for_optimal_positioning(
        self, cap, show_viz: bool = True, frame_processor=None, model=None
    ):
        """
        Wait for optimal side positioning before exercise analysis.

        Args:
            cap: Video capture object
            show_viz: Whether to show visualization
            frame_processor: Optional frame processor function
            model: YOLO model for pose detection

        Returns:
            bool: True if optimal positioning achieved, False otherwise
        """
        confidence_threshold = self.config.get("side_difference", {}).get(
            "confidence_threshold", 0.25
        )

        # Enable optional timeout to fall back to front-view mode if the user can't turn sideways
        timeout_seconds = self.config.get("side_difference", {}).get(
            "timeout_seconds", None
        )

        success = side_visibility_detector(
            cap,
            fps=self.fps,
            confidence_threshold=confidence_threshold,
            show_viz=show_viz,
            frame_processor=frame_processor,
            model=model,
            timeout_seconds=timeout_seconds,
        )

        if not success and timeout_seconds is not None:
            # Proceed in front-view mode
            logger.warning(
                "Proceeding in front-view mode due to side positioning timeout"
            )
            # Inform the underlying exercise analyzer
            if hasattr(self.exercise, "set_front_view_mode"):
                self.exercise.set_front_view_mode(True)
            return True

        return success

    def process_frame(self, frame, results, frame_number: int):
        """
        Process a single frame with the exercise analyzer.

        Args:
            frame: Video frame to process
            results: YOLO inference results
            frame_number: Current frame number

        Returns:
            Processed frame with visualizations
        """
        return self.exercise.process_frame(frame, results, frame_number)

    def finalize_analysis(self, output_dir: str, timestamp: str = None):
        """
        Finalize exercise analysis and save results.

        Args:
            output_dir: Directory to save results
            timestamp: Optional timestamp for output files
        """
        self.exercise.finalize_analysis(output_dir, timestamp)

    def get_results(self) -> Dict[str, Any]:
        """
        Get current exercise analysis results.

        Returns:
            Dictionary with current results
        """
        return self.exercise.get_results()

    def get_voice_messages(self) -> list:
        """
        Get recorded voice messages with timestamps.

        Returns:
            List of (timestamp, message_type) tuples
        """
        return self.exercise.get_voice_messages()

    def get_anthropometrics(self) -> Optional[Dict[str, Any]]:
        """
        Get computed anthropometrics if available.

        Returns:
            Dictionary with anthropometric data or None
        """
        return self.exercise.get_anthropometrics()

    @property
    def exercise_name(self) -> str:
        """
        Get the exercise name.

        Returns:
            Name of the exercise
        """
        return self.exercise.get_exercise_name()
