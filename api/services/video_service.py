"""
Video processing service that wraps the existing VideoProcessor.
"""

import os
import uuid
import asyncio
from typing import Dict, Any, AsyncGenerator
from datetime import datetime
from pathlib import Path

from loguru import logger
from fastapi import UploadFile

from api.engine.video_processor import VideoProcessor
from api.core.config import Config
from api.core.config import settings
from api.core.exceptions import (
    VideoProcessingError,
    InvalidFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    ModelLoadError,
)


class VideoAnalysisService:
    """Service for video analysis operations."""

    def __init__(self):
        self.active_analyses: Dict[str, Dict[str, Any]] = {}
        self.config = None
        self._load_config()

    def _load_config(self):
        """Load configuration for video processing."""
        try:
            self.config = Config.load_config(settings.config_path)
            logger.info("Video processing configuration loaded")
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise ModelLoadError(f"Failed to load configuration: {e}")

    def _validate_file(self, file: UploadFile) -> None:
        """Validate uploaded file."""
        # Check file size
        if hasattr(file, "size") and file.size > settings.max_file_size:
            raise FileTooLargeError(
                f"File size ({file.size} bytes) exceeds maximum allowed size ({settings.max_file_size} bytes)"
            )

        # Check file extension
        file_extension = Path(file.filename).suffix.lower()
        if file_extension not in settings.allowed_extensions:
            raise UnsupportedFileTypeError(
                f"File type '{file_extension}' is not supported. Allowed types: {settings.allowed_extensions}"
            )

        # Check if file has content
        if not file.filename:
            raise InvalidFileError("No filename provided")

    async def _save_uploaded_file(self, file: UploadFile) -> str:
        """Save uploaded file to temporary location."""
        try:
            # Create unique filename
            file_extension = Path(file.filename).suffix
            unique_filename = f"{uuid.uuid4()}{file_extension}"
            file_path = os.path.join(settings.upload_dir, unique_filename)

            # Save file
            with open(file_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)

            logger.info(f"File saved to: {file_path}")
            return file_path

        except Exception as e:
            logger.error(f"Error saving uploaded file: {e}")
            raise VideoProcessingError(f"Failed to save uploaded file: {e}")

    def _create_analysis_config(self, request_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create analysis configuration from request data."""
        config = self.config.copy()

        # Update configuration based on request
        if "experience_level" in request_data:
            config["experience"] = {"level": request_data["experience_level"]}

        if "force_front_view" in request_data:
            config["view"] = {"force_front_view": request_data["force_front_view"]}

        if "enable_voice_feedback" in request_data:
            config["voice"] = {"enabled": request_data["enable_voice_feedback"]}

        if "voice_volume" in request_data:
            config["voice"]["volume"] = request_data["voice_volume"]

        if "enable_segmentation" in request_data:
            config["segmentation"] = {"enabled": request_data["enable_segmentation"]}

        if "show_visualization" in request_data:
            config["video"] = {"show_visualize": request_data["show_visualization"]}

        return config

    async def analyze_video_file(
        self, file: UploadFile, request_data: Dict[str, Any]
    ) -> str:
        """
        Analyze uploaded video file.

        Args:
            file: Uploaded video file
            request_data: Analysis request parameters

        Returns:
            Analysis ID
        """
        analysis_id = str(uuid.uuid4())

        try:
            # Validate file
            self._validate_file(file)

            # Save uploaded file
            video_path = await self._save_uploaded_file(file)

            # Create analysis configuration
            analysis_config = self._create_analysis_config(request_data)

            # Update config with video path
            analysis_config["paths"]["input_video"] = video_path
            analysis_config["paths"]["output_dir"] = settings.output_dir

            # Create analysis record
            self.active_analyses[analysis_id] = {
                "status": "pending",
                "exercise_type": request_data.get("exercise_type", "squat"),
                "experience_level": request_data.get(
                    "experience_level", "intermediate"
                ),
                "video_path": video_path,
                "config": analysis_config,
                "created_at": datetime.now(),
                "progress": 0.0,
                "current_frame": 0,
                "total_frames": None,
                "error_message": None,
            }

            logger.info(f"Video analysis created with ID: {analysis_id}")
            return analysis_id

        except Exception as e:
            logger.error(f"Error creating video analysis: {e}")
            # Clean up analysis record if it was created
            if analysis_id in self.active_analyses:
                del self.active_analyses[analysis_id]
            raise

    async def start_webcam_analysis(self, request_data: Dict[str, Any]) -> str:
        """
        Start webcam analysis.

        Args:
            request_data: Analysis request parameters

        Returns:
            Analysis ID
        """
        analysis_id = str(uuid.uuid4())

        try:
            # Create analysis configuration
            analysis_config = self._create_analysis_config(request_data)

            # Update config for webcam
            analysis_config["video"]["use_webcam"] = True
            analysis_config["video"]["webcam_id"] = request_data.get("webcam_id", 0)
            analysis_config["paths"]["output_dir"] = settings.output_dir

            # Create analysis record
            self.active_analyses[analysis_id] = {
                "status": "pending",
                "exercise_type": request_data.get("exercise_type", "squat"),
                "experience_level": request_data.get(
                    "experience_level", "intermediate"
                ),
                "webcam_id": request_data.get("webcam_id", 0),
                "config": analysis_config,
                "created_at": datetime.now(),
                "progress": 0.0,
                "current_frame": 0,
                "total_frames": None,
                "error_message": None,
                "is_webcam": True,
            }

            logger.info(f"Webcam analysis created with ID: {analysis_id}")
            return analysis_id

        except Exception as e:
            logger.error(f"Error creating webcam analysis: {e}")
            # Clean up analysis record if it was created
            if analysis_id in self.active_analyses:
                del self.active_analyses[analysis_id]
            raise

    async def process_analysis(
        self, analysis_id: str
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Process video analysis with progress updates.

        Args:
            analysis_id: Analysis ID

        Yields:
            Progress updates
        """
        if analysis_id not in self.active_analyses:
            raise VideoProcessingError(f"Analysis {analysis_id} not found")

        analysis = self.active_analyses[analysis_id]

        try:
            # Update status to processing
            analysis["status"] = "processing"
            analysis["progress"] = 0.0
            yield {
                "analysis_id": analysis_id,
                "status": "processing",
                "progress": 0.0,
                "message": "Starting analysis...",
            }

            # Create video processor
            processor = VideoProcessor(
                config=analysis["config"],
                exercise_type=analysis["exercise_type"],
                use_webcam=analysis.get("is_webcam", False),
                webcam_id=analysis.get("webcam_id", 0),
                video_path=analysis.get("video_path"),
                force_front_view=analysis["config"]
                .get("view", {})
                .get("force_front_view", False),
                experience_level=analysis["experience_level"],
            )

            # Update progress to 25% when starting
            analysis["progress"] = 25.0
            yield {
                "analysis_id": analysis_id,
                "status": "processing",
                "progress": 25.0,
                "message": "Processing video...",
            }

            # Run analysis in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, processor.process)

            # Update progress to 75% when processing is done
            analysis["progress"] = 75.0
            yield {
                "analysis_id": analysis_id,
                "status": "processing",
                "progress": 75.0,
                "message": "Finalizing results...",
            }

            # Update status to completed
            analysis["status"] = "completed"
            analysis["progress"] = 100.0
            analysis["completed_at"] = datetime.now()

            yield {
                "analysis_id": analysis_id,
                "status": "completed",
                "progress": 100.0,
                "message": "Analysis completed successfully",
            }

        except Exception as e:
            logger.error(f"Error processing analysis {analysis_id}: {e}")
            analysis["status"] = "failed"
            analysis["error_message"] = str(e)

            yield {
                "analysis_id": analysis_id,
                "status": "failed",
                "progress": analysis.get("progress", 0.0),
                "error_message": str(e),
            }

    def get_analysis_status(self, analysis_id: str) -> Dict[str, Any]:
        """Get analysis status."""
        if analysis_id not in self.active_analyses:
            raise VideoProcessingError(f"Analysis {analysis_id} not found")

        analysis = self.active_analyses[analysis_id].copy()

        # Ensure all required fields are present with defaults
        analysis.setdefault("status", "pending")
        analysis.setdefault("progress", 0.0)
        analysis.setdefault("current_frame", 0)
        analysis.setdefault("total_frames", None)
        analysis.setdefault("error_message", None)

        # Convert datetime objects to ISO strings for JSON serialization
        if "created_at" in analysis and hasattr(analysis["created_at"], "isoformat"):
            analysis["created_at"] = analysis["created_at"].isoformat()
        if "completed_at" in analysis and hasattr(
            analysis["completed_at"], "isoformat"
        ):
            analysis["completed_at"] = analysis["completed_at"].isoformat()

        return analysis

    def update_analysis_progress(
        self,
        analysis_id: str,
        progress: float,
        current_frame: int = None,
        total_frames: int = None,
    ):
        """Update analysis progress."""
        if analysis_id in self.active_analyses:
            analysis = self.active_analyses[analysis_id]
            analysis["progress"] = max(0.0, min(100.0, progress))
            if current_frame is not None:
                analysis["current_frame"] = current_frame
            if total_frames is not None:
                analysis["total_frames"] = total_frames
            logger.debug(f"Updated progress for {analysis_id}: {progress}%")

    def stop_analysis(self, analysis_id: str) -> bool:
        """Stop running analysis."""
        if analysis_id not in self.active_analyses:
            return False

        analysis = self.active_analyses[analysis_id]
        if analysis["status"] in ["completed", "failed", "cancelled"]:
            return False

        analysis["status"] = "cancelled"
        logger.info(f"Analysis {analysis_id} cancelled")
        return True

    def cleanup_analysis(self, analysis_id: str) -> bool:
        """Clean up analysis files and records."""
        if analysis_id not in self.active_analyses:
            return False

        analysis = self.active_analyses[analysis_id]

        try:
            # Clean up uploaded video file
            if "video_path" in analysis and os.path.exists(analysis["video_path"]):
                os.remove(analysis["video_path"])
                logger.info(f"Cleaned up video file: {analysis['video_path']}")

            # Remove analysis record
            del self.active_analyses[analysis_id]
            logger.info(f"Cleaned up analysis: {analysis_id}")
            return True

        except Exception as e:
            logger.error(f"Error cleaning up analysis {analysis_id}: {e}")
            return False


# Global service instance
video_service = VideoAnalysisService()
