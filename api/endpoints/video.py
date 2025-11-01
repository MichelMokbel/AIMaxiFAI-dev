"""
Video analysis endpoints.
"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks
from loguru import logger

from api.models.requests import WebcamAnalysisRequest
from api.models.responses import AnalysisResponse, AnalysisStatusResponse
from api.services.video_service import video_service
from api.services.analysis_service import analysis_service
from api.core.exceptions import (
    VideoProcessingError,
    InvalidFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    AnalysisNotFoundError,
)

router = APIRouter(prefix="/api/v1/video", tags=["Video Analysis"])


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video file to analyze"),
    exercise_type: str = Form(default="squat", description="Exercise type"),
    experience_level: str = Form(
        default="intermediate", description="Experience level"
    ),
    force_front_view: bool = Form(default=False, description="Force front view"),
    enable_voice_feedback: bool = Form(
        default=True, description="Enable voice feedback"
    ),
    enable_segmentation: bool = Form(default=True, description="Enable segmentation"),
    show_visualization: bool = Form(default=False, description="Show visualization"),
    voice_volume: float = Form(default=0.7, ge=0.0, le=1.0, description="Voice volume"),
):
    """
    Analyze uploaded video file for exercise form.

    This endpoint accepts a video file and analyzes it for exercise form,
    providing detailed metrics and feedback.
    """
    try:
        # Create request data
        request_data = {
            "exercise_type": exercise_type,
            "experience_level": experience_level,
            "force_front_view": force_front_view,
            "enable_voice_feedback": enable_voice_feedback,
            "enable_segmentation": enable_segmentation,
            "show_visualization": show_visualization,
            "voice_volume": voice_volume,
        }

        # Create analysis
        analysis_id = await video_service.analyze_video_file(file, request_data)

        # Start background processing
        background_tasks.add_task(process_video_analysis, analysis_id)

        # Get analysis info
        analysis_info = video_service.get_analysis_status(analysis_id)

        return AnalysisResponse(
            analysis_id=analysis_id,
            status=analysis_info["status"],
            exercise_type=analysis_info["exercise_type"],
            experience_level=analysis_info["experience_level"],
            created_at=analysis_info["created_at"],
        )

    except (InvalidFileError, FileTooLargeError, UnsupportedFileTypeError) as e:
        logger.warning(f"File validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except VideoProcessingError as e:
        logger.error(f"Video processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in video analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/webcam/start", response_model=AnalysisResponse)
async def start_webcam_analysis(
    background_tasks: BackgroundTasks, request: WebcamAnalysisRequest
):
    """
    Start real-time webcam analysis.

    This endpoint starts a real-time analysis session using the webcam.
    The analysis runs continuously until stopped.
    """
    try:
        # Create analysis
        analysis_id = await video_service.start_webcam_analysis(request.dict())

        # Start background processing
        background_tasks.add_task(process_webcam_analysis, analysis_id)

        # Get analysis info
        analysis_info = video_service.get_analysis_status(analysis_id)

        return AnalysisResponse(
            analysis_id=analysis_id,
            status=analysis_info["status"],
            exercise_type=analysis_info["exercise_type"],
            experience_level=analysis_info["experience_level"],
            created_at=analysis_info["created_at"],
        )

    except VideoProcessingError as e:
        logger.error(f"Webcam analysis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error in webcam analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/analysis/{analysis_id}/status", response_model=AnalysisStatusResponse)
async def get_analysis_status(analysis_id: str):
    """
    Get analysis status and progress.

    Returns the current status and progress of a video analysis.
    """
    try:
        analysis_info = video_service.get_analysis_status(analysis_id)

        # Calculate processing time if analysis has started
        processing_time = None
        if analysis_info.get("created_at"):
            from datetime import datetime

            created_at = analysis_info["created_at"]
            if isinstance(created_at, str):
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            processing_time = (datetime.now() - created_at).total_seconds()

        # Map status to proper enum value
        status = analysis_info.get("status", "pending")
        if status not in ["pending", "processing", "completed", "failed", "cancelled"]:
            status = "pending"

        return AnalysisStatusResponse(
            analysis_id=analysis_id,
            status=status,
            progress_percentage=analysis_info.get("progress", 0.0),
            current_frame=analysis_info.get("current_frame", 0),
            total_frames=analysis_info.get("total_frames"),
            processing_time=processing_time,
            error_message=analysis_info.get("error_message"),
        )

    except VideoProcessingError as e:
        logger.warning(f"Analysis not found: {analysis_id}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting analysis status: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post("/analysis/{analysis_id}/stop")
async def stop_analysis(analysis_id: str):
    """
    Stop running analysis.

    Stops a running analysis (primarily for webcam analysis).
    """
    try:
        success = video_service.stop_analysis(analysis_id)

        if not success:
            raise HTTPException(
                status_code=404, detail="Analysis not found or not running"
            )

        return {"message": f"Analysis {analysis_id} stopped successfully"}

    except Exception as e:
        logger.error(f"Error stopping analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/analysis/{analysis_id}")
async def delete_analysis(analysis_id: str):
    """
    Delete analysis and clean up files.

    Removes analysis data and cleans up associated files.
    """
    try:
        success = video_service.cleanup_analysis(analysis_id)

        if not success:
            raise HTTPException(status_code=404, detail="Analysis not found")

        return {"message": f"Analysis {analysis_id} deleted successfully"}

    except Exception as e:
        logger.error(f"Error deleting analysis: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.get("/analysis/{analysis_id}/download")
async def download_analysis_video(analysis_id: str):
    """
    Download processed analysis video.

    Downloads the processed video with analysis overlays.
    """
    try:
        import os
        from fastapi.responses import FileResponse

        video_path = analysis_service.get_output_file_path(analysis_id, "video")

        if not video_path or not os.path.exists(video_path):
            raise HTTPException(status_code=404, detail="Video file not found")

        return FileResponse(
            path=video_path,
            media_type="video/mp4",
            filename=f"analysis_{analysis_id}.mp4",
        )

    except AnalysisNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error downloading video: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


async def process_video_analysis(analysis_id: str):
    """Background task to process video analysis."""
    try:
        logger.info(f"Starting background processing for analysis {analysis_id}")

        async for progress_update in video_service.process_analysis(analysis_id):
            logger.info(f"Analysis {analysis_id} progress: {progress_update}")

    except Exception as e:
        logger.error(f"Error in background video processing: {e}")


async def process_webcam_analysis(analysis_id: str):
    """Background task to process webcam analysis."""
    try:
        logger.info(f"Starting background webcam processing for analysis {analysis_id}")

        async for progress_update in video_service.process_analysis(analysis_id):
            logger.info(f"Webcam analysis {analysis_id} progress: {progress_update}")

    except Exception as e:
        logger.error(f"Error in background webcam processing: {e}")
