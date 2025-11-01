# AIMaxiFAI - AI-Powered Exercise Analysis System

A comprehensive AI-powered exercise analysis system with both command-line interface and FastAPI backend that uses YOLO pose estimation to analyze and track exercise form for various exercises like squats, with advanced features including voice feedback, audio-video synchronization, and velocity-based training (VBT) analysis.

## 🚀 Features

### Core AI Analysis
- **Real-time pose estimation** for exercise tracking using YOLO11x-pose
- **Advanced exercise analysis** with form correction feedback
- **Velocity-based training (VBT) analysis** for performance metrics
- **Automatic video rotation detection** and correction

### Audio & Video Processing
- **Voice guidance system** with customizable audio messages
- **Automatic audio generation** and video merging (always enabled)
- **Synchronized outputs** with unified timestamps for all files
- **Audio-video merging** capabilities
- **Support for video files and webcam input**

### API & Integration
- **FastAPI REST API** for programmatic access
- **Background task processing** for long-running video analysis
- **WebSocket support** for real-time updates
- **Docker containerization** for easy deployment
- **Postman collection** for API testing

### Development & Monitoring
- **Comprehensive logging** using loguru for debugging and monitoring
- **Modular architecture** with clean separation of video processing and exercise logic
- **Unit testing** with pytest
- **Configuration management** with YAML and environment variables

## 📁 Project Structure

```
AIMaxiFAI/
├── api/                        # FastAPI application
│   ├── __init__.py
│   ├── main.py                 # FastAPI app instance
│   ├── start_api.py            # API startup script
│   ├── test_api.py             # API testing script
│   ├── Dockerfile              # Docker configuration
│   ├── docker-compose.yml      # Docker Compose setup
│   ├── env.example             # Environment variables template
│   ├── postman_collection.json # API testing collection
│   ├── README.md               # API documentation
│   ├── models/                 # Pydantic models
│   │   ├── __init__.py
│   │   ├── requests.py         # Request models
│   │   └── responses.py        # Response models
│   ├── services/               # Business logic services
│   │   ├── __init__.py
│   │   ├── video_service.py    # Video processing service
│   │   └── analysis_service.py # Analysis management service
│   ├── endpoints/              # API endpoints
│   │   ├── __init__.py
│   │   ├── video.py            # Video analysis endpoints
│   │   ├── analysis.py         # Analysis results endpoints
│   │   └── health.py           # Health check endpoints
│   ├── core/                   # Core API utilities
│   │   ├── __init__.py
│   │   ├── config.py           # Configuration management
│   │   └── exceptions.py       # Custom exceptions
│   └── engine/                 # AI analysis engine (formerly src/)
│       ├── __init__.py
│       ├── main.py             # CLI entry point
│       ├── video_processor.py  # Main video processing pipeline
│       ├── velocity_calculator.py # VBT analysis engine
│       ├── voice_message_player.py # Voice feedback system
│       ├── segmenter.py        # Person segmentation
│       ├── audio_processing.py # Audio mixing and synchronized output
│       ├── core/               # Core utilities and shared components
│       │   ├── __init__.py
│       │   ├── utils.py        # General utilities, config, anthropometrics
│       │   ├── side_detection.py # Facing side detection algorithms
│       │   └── visualization.py # Visualization utilities
│       └── exercises/          # Exercise-specific modules
│           ├── __init__.py
│           ├── exercise_manager.py # Exercise logic coordination
│           ├── squat.py        # Squat exercise analyzer (fully implemented)
│           ├── pushup.py       # Pushup exercise analyzer (placeholder)
│           └── pullup.py       # Pullup exercise analyzer (placeholder)
├── assets/                     # Assets and outputs
│   ├── models/                 # YOLO model files
│   ├── videos/                 # Input video files
│   ├── voice_messages/         # Audio feedback files
│   ├── logs/                   # Application log files
│   └── output/                 # Generated outputs
│       ├── videos/             # Processed videos
│       ├── audio/              # Generated audio tracks
│       └── velocity_calculations/ # VBT analysis results
├── api/config.yaml             # Main configuration file
├── pyproject.toml              # Project dependencies and metadata
├── README.md                   # Project documentation
├── TODOs.md                    # Project tasks and roadmap
└── REFACTOR.md                 # Refactoring progress tracking
```

### Architecture Overview

The project follows a modular architecture with clear separation of concerns:

#### API Layer (`api/`)
- **FastAPI Application** (`api/main.py`): Main FastAPI app with middleware, CORS, and route registration
- **Services** (`api/services/`): Business logic layer wrapping the AI engine
- **Endpoints** (`api/endpoints/`): REST API endpoints for video analysis and results
- **Models** (`api/models/`): Pydantic models for request/response validation
- **Core API** (`api/core/`): Configuration management and custom exceptions

#### AI Engine (`api/engine/`)
- **Video Processing** (`api/engine/video_processor.py`): Handles all video input/output operations, including webcam capture, file processing, rotation detection, and frame handling.
- **Exercise Management** (`api/engine/exercises/exercise_manager.py`): Coordinates exercise-specific logic, including exercise instantiation, state management, and analysis coordination.
- **Exercise Implementations** (`api/engine/exercises/`): Contains concrete implementations for each exercise type (currently only squat is fully implemented).
- **Core Utilities** (`api/engine/core/`): Provides shared utilities including side detection algorithms, anthropometric calculations, and general helper functions.
- **Audio/I/O Handling** (`api/engine/audio_processing.py`): Manages audio processing, voice message mixing, and synchronized output generation.
- **Specialized Components**: Includes velocity calculation, person segmentation, and voice message playback functionality.

This architecture allows for easy extension with new exercises while maintaining clean separation between API layer, video processing, exercise logic, and I/O operations.

## 🛠️ Installation

### Prerequisites
- Python 3.10+
- FFmpeg (for audio-video processing)

### Setup

1. **Clone this repository**
   ```bash
   git clone <repository-url>
   cd AIMaxiFAI
   ```

2. **Install dependencies using uv (recommended)**
   ```bash
   uv sync
   ```

3. **Download YOLO model**
   - The YOLO11x-pose model is already included in `assets/models/`
   - Ensure the model path in `api/config.yaml` is correct

## 🎯 Usage

### Command Line Interface (CLI)

Run the application with default settings:

```bash
uv run python api/engine/main.py
```

### FastAPI Web API

Start the API server:

```bash
# Development server
uv run python api/start_api.py

# Or using uvicorn directly
uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at:
- **API Documentation**: http://localhost:8000/docs
- **Alternative Docs**: http://localhost:8000/redoc
- **Health Check**: http://localhost:8000/health

#### API Endpoints

- **POST** `/api/v1/video/upload` - Upload video for analysis
- **POST** `/api/v1/video/webcam` - Start webcam analysis
- **GET** `/api/v1/video/status/{task_id}` - Check analysis status
- **POST** `/api/v1/video/stop/{task_id}` - Stop running analysis
- **DELETE** `/api/v1/video/{task_id}` - Delete analysis results
- **GET** `/api/v1/analysis/{task_id}` - Get full analysis results
- **GET** `/api/v1/analysis/{task_id}/metrics` - Get analysis metrics
- **GET** `/api/v1/analysis/{task_id}/summary` - Get analysis summary
- **GET** `/api/v1/analysis/{task_id}/exercise/{exercise_type}` - Get exercise-specific results
- **GET** `/api/v1/analysis/{task_id}/download/{file_type}` - Download analysis files
- **GET** `/api/v1/analysis/` - List all analyses

#### Example API Usage

```bash
# Upload video for analysis
curl -X POST "http://localhost:8000/api/v1/video/upload" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_video.mp4" \
  -F "exercise_type=squat"

# Check analysis status
curl "http://localhost:8000/api/v1/video/status/your_task_id"

# Get analysis results
curl "http://localhost:8000/api/v1/analysis/your_task_id"
```

### Docker Deployment

```bash
# Build and run with Docker Compose
cd api
docker-compose up --build

# Or build and run manually
docker build -t aimaxifai-api .
docker run -p 8000:8000 aimaxifai-api
```

### Command-line Arguments

- `--video`, `-v`: Path to input video file (overrides config)
- `--config`, `-c`: Path to configuration file (default: `./config.yaml`)
- `--exercise`, `-e`: Exercise type to analyze (currently only `squat` supported)
- `--webcam`, `-w`: Use webcam instead of video file
- `--webcam-id`, `-wid`: Webcam device ID to use (default: 0)


### Examples

**Analyze a squat video (audio automatically saved):**
```bash
uv run python api/engine/main.py --video ./assets/videos/your_video.mp4
```

**Use webcam for real-time squat analysis:**
```bash
uv run python api/engine/main.py --webcam
```

**Custom configuration file:**
```bash
uv run python api/engine/main.py --config ./custom_config.yaml
```

## ⚙️ Configuration

Edit `api/config.yaml` to customize:

- **Input/Output paths**: Video, model, and output directories
- **Exercise thresholds**: Angle thresholds for form validation
- **Video settings**: Display options, webcam settings
- **Voice settings**: Audio feedback configuration
- **Keypoint mappings**: YOLO pose keypoint indices

### Key Configuration Sections

```yaml
paths:
  input_video: "./assets/videos/your_video.mp4"
  output_dir: "./assets/output"
  model: "./assets/models/yolo11x-pose.pt"
  voice_messages: "./assets/voice_messages/Tone_A"  # Directory containing audio feedback files

angles:
  knee:
    min_threshold: 90    # Minimum angle for successful squat
    max_threshold: 160   # Maximum angle for standing position
  hip:
    min_threshold: 45    # Minimum hip angle for valid form
    max_threshold: 150   # Maximum hip angle for standing position
```

### Voice Messages
The system uses pre-recorded audio files for real-time feedback during workouts. The `voice_messages` path in the configuration points to a directory containing various audio files such as:
- `Start_Workout.mp3` - Played at the beginning of a workout
- `SquatFormCorrection.mp3` - Generic form correction message
- `End_Workout.mp3` - Played at the end of a workout

The system now also provides specific feedback based on detected form issues:
- `Corrections/Knee Valgus_Tone_A_Energetic_Male.mp3` - For knees caving inward
- `Corrections/Heel Lift_Tone_A_Energetic_Male_gen_sp100_s50_sb75_v3.mp3` - For lifting heels
- `Corrections/Excessive Forward Lean_Tone_A_Energetic_Male_gen_sp100_s50_sb75_v3.mp3` - For leaning too far forward
- `Corrections/Limited Depth_Tone_A_Energetic_Male.mp3` - For not going deep enough
- `Corrections/Hyperextending Lower Back_Tone_A_Energetic_Male.mp3` - For over-arching the back

Additional voice messages are available in subdirectories for more specific feedback.

## 📊 Output Files

The system generates synchronized outputs with unified timestamps:

### Video Outputs
- **Processed video**: `{prefix}_squat_{timestamp}.mp4` (with pose estimation overlays)
- **Raw webcam input**: `{prefix}_raw_{timestamp}.mp4` (unprocessed webcam feed, webcam mode only)
- **Final merged video**: `{prefix}_squat_{timestamp}_final.mp4` (with audio, video mode only)

### Audio Outputs
- **Voice track**: `voice_track_{timestamp}.wav` (always generated when voice messages exist)

### Data Outputs
- **VBT analysis**: `squat_vbt_analysis_{timestamp}.json`
- **Metadata**: `metadata_{timestamp}.json`

### Example Output Structure

**Video Mode:**
```
assets/output/
├── videos/
│   ├── test1_squat_20250814_154231.mp4
│   └── test1_squat_20250814_154231_final.mp4
├── audio/
│   └── voice_track_20250814_154231.wav
└── velocity_calculations/
    ├── squat_vbt_analysis_20250814_154231.json
    └── metadata_20250814_154231.json
```

**Webcam Mode:**
```
assets/output/
├── videos/
│   ├── webcam_0_squat_20250814_154231.mp4
│   └── webcam_0_raw_20250814_154231.mp4
└── velocity_calculations/
    └── squat_vbt_analysis_20250814_154231.json
```

## 🔍 Logging

The application uses **loguru** for comprehensive logging:

- **Console output**: All logs are displayed in the terminal with color coding
- **File logging**: Logs are automatically saved to files for persistence
- **Log levels**: DEBUG, INFO, WARNING, ERROR, SUCCESS
- **Structured logging**: Consistent format across all modules
- **Real-time feedback**: Live updates during processing

### Log Files Location
```
assets/logs/
├── app.log          # General application logs (DEBUG level)
└── errors.log       # Error-only logs (ERROR level)
```

### Log File Features
- **Automatic rotation**: Logs rotate when they reach 10MB (app.log) or 5MB (errors.log)
- **Retention policy**: app.log kept for 7 days, errors.log kept for 30 days
- **Compression**: Old log files are automatically compressed as ZIP files
- **Timestamped entries**: Each log entry includes precise timestamp

### Log Levels
- **DEBUG**: Detailed diagnostic information (heuristic analysis, VBT calculations)
- **INFO**: General information (success messages, file operations)
- **WARNING**: Non-critical issues (fallbacks, form corrections)
- **ERROR**: Critical errors (file not found, processing failures)
- **SUCCESS**: Achievement milestones (completed reps, analysis results)

## 🎵 Voice Feedback System

### Supported Voice Messages
- **Start Workout**: Played when exercise begins
- **Form Correction**: Triggered for improper form
- **End Workout**: Played when exercise completes

### Audio Features
- **Synchronized timing**: Voice messages aligned with video timestamps
- **Customizable messages**: Easy to add new audio files
- **Automatic generation**: Audio tracks are always created when voice messages exist
- **Seamless merging**: Audio automatically integrated with output videos

## 📈 VBT Analysis

### Velocity-Based Training Metrics
- **Concentric velocity**: Upward movement speed
- **Peak velocity**: Maximum movement speed
- **Rep duration**: Time per repetition
- **Quality scoring**: Form assessment based on velocity patterns
- **Consistency metrics**: Performance variation analysis

### Analysis Output
```json
{
  "rep_number": 1,
  "total_duration": 2.45,
  "concentric_velocity": 15.2,
  "peak_velocity": 18.7,
  "velocity_consistency": 0.85,
  "rep_quality_score": 0.92
}
```

## 🎬 Video Processing Features

### Webcam Recording
- **Dual video output**: Saves both raw webcam feed and processed analysis video
- **Raw input preservation**: Maintains original webcam quality without processing artifacts
- **Synchronized timestamps**: Both videos share the same timestamp for easy correlation
- **Real-time processing**: Processes and saves frames as they're captured

### Automatic Rotation Detection
- **FFmpeg integration**: Detects video rotation from metadata
- **Auto-correction**: Automatically rotates frames for proper analysis
- **Multiple formats**: Supports various video codecs and containers

### Processing Pipeline
1. **Input validation**: Checks video file existence and format
2. **Rotation detection**: Analyzes video metadata for orientation
3. **Frame processing**: Processes each frame with YOLO pose estimation
4. **Exercise analysis**: Tracks form and counts repetitions
5. **Output generation**: Creates synchronized video, audio, and data files

### Debug Mode

Enable detailed logging by setting log level to DEBUG in your environment:
```bash
export LOGURU_LEVEL=DEBUG
uv run python api/engine/main.py
```

## ✅ Rep Completion and Validation

### Rep completion formula (squat)
- A rep is completed at full extension after a valid descent and bottom hold:
  - Start going down when knee_angle < (knee_max − 10) and the knee angle is decreasing.
  - Bottom reached when knee_angle ≤ knee_min AND hip angle is within [hip_min, hip_max] with controlled velocity.
  - Bottom must be held for hold_frames before coming up counts.
  - Rep completes when knee_angle > (knee_max − 5) with controlled velocity.
- Successful rep conditions:
  - Bottom reached and held, hips within [hip_min, hip_max], and no knees-over-toes violation during movement.

### Experience-based thresholds
- Source: `experience.level` and `experience.thresholds` in `config.yaml` (CLI can override with `--experience`).
- Per level values:
  - `knee_min`, `knee_max`, `hip_min`, `hip_max` (angles in degrees)
  - `hold_frames_factor` (fraction of FPS to hold at bottom). Effective hold is `int(fps * hold_frames_factor)`.

Example config:
```yaml
experience:
  level: intermediate  # beginner | intermediate | advanced
  thresholds:
    beginner:     { knee_min: 85.0, knee_max: 170.0, hip_min: 140.0, hip_max: 200.0, hold_frames_factor: 0.10 }
    intermediate: { knee_min: 80.0, knee_max: 175.0, hip_min: 145.0, hip_max: 195.0, hold_frames_factor: 0.15 }
    advanced:     { knee_min: 75.0, knee_max: 178.0, hip_min: 150.0, hip_max: 190.0, hold_frames_factor: 0.20 }
```

### Validation rules
- Detection zone: the middle third of the frame width is used as the active zone and shown as an overlay.
- Multi-person stop: if 2 or more persons are detected in the active zone, the workout stops immediately.
- Countdown: default 5 seconds before analysis (configurable via `countdown.time`).

### Front view mode
- Force front view: `--front-view` or `view.force_front_view: true` in config.
- Front-view metrics overlaid: hip alignment (tilt and vertical misalignment) and knees distance (absolute and normalized to hip width).