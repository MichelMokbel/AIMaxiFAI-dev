#!/usr/bin/env python3
"""
Startup script for AI Trainer API.
"""

import os
import sys
import argparse
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import uvicorn
from api.core.config import settings


def main():
    """Main startup function."""
    parser = argparse.ArgumentParser(description="Start AI Trainer API")
    parser.add_argument("--host", default=settings.host, help="Host to bind to")
    parser.add_argument(
        "--port", type=int, default=settings.port, help="Port to bind to"
    )
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument(
        "--workers", type=int, default=1, help="Number of worker processes"
    )
    parser.add_argument("--log-level", default="info", help="Log level")

    args = parser.parse_args()

    # Ensure required directories exist
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.output_dir, exist_ok=True)
    os.makedirs("./logs", exist_ok=True)

    print(f"Starting AI Trainer API...")
    print(f"Host: {args.host}")
    print(f"Port: {args.port}")
    print(f"Debug Mode: {settings.debug}")
    print(f"Upload Directory: {settings.upload_dir}")
    print(f"Output Directory: {settings.output_dir}")
    print(f"API Documentation: http://{args.host}:{args.port}/docs")

    # Start the server
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload or settings.debug,
        workers=args.workers if not args.reload else 1,
        log_level=args.log_level,
        access_log=True,
    )


if __name__ == "__main__":
    main()
