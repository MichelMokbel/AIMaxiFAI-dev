#!/usr/bin/env python3
"""
Simple test script for AI Trainer API.
"""

import requests
import json
import time
from pathlib import Path


def test_health_check(base_url="http://localhost:8000"):
    """Test health check endpoint."""
    print("Testing health check...")

    try:
        response = requests.get(f"{base_url}/api/v1/health/")
        print(f"Health check status: {response.status_code}")

        if response.status_code == 200:
            health_data = response.json()
            print(f"API Status: {health_data['status']}")
            print(f"Version: {health_data['version']}")
            print("Dependencies:")
            for dep, status in health_data["dependencies"].items():
                print(f"  {dep}: {status}")
        else:
            print(f"Health check failed: {response.text}")

    except requests.exceptions.ConnectionError:
        print("Could not connect to API. Make sure it's running on the correct port.")
        return False
    except Exception as e:
        print(f"Error testing health check: {e}")
        return False

    return True


def test_video_analysis(base_url="http://localhost:8000", video_path=None):
    """Test video analysis endpoint."""
    print("\nTesting video analysis...")

    if not video_path or not Path(video_path).exists():
        print("No valid video file provided. Skipping video analysis test.")
        return None

    try:
        # Prepare form data
        files = {"file": open(video_path, "rb")}

        data = {
            "exercise_type": "squat",
            "experience_level": "intermediate",
            "force_front_view": "false",
            "enable_voice_feedback": "true",
            "enable_segmentation": "true",
            "show_visualization": "false",
            "voice_volume": "0.7",
        }

        # Submit analysis request
        response = requests.post(
            f"{base_url}/api/v1/video/analyze", files=files, data=data
        )
        files["file"].close()

        print(f"Analysis request status: {response.status_code}")

        if response.status_code == 200:
            analysis_data = response.json()
            analysis_id = analysis_data["analysis_id"]
            print(f"Analysis ID: {analysis_id}")
            print(f"Status: {analysis_data['status']}")
            print(f"Exercise Type: {analysis_data['exercise_type']}")

            # Poll for completion
            print("Waiting for analysis to complete...")
            max_wait = 300  # 5 minutes
            wait_time = 0

            while wait_time < max_wait:
                time.sleep(5)
                wait_time += 5

                status_response = requests.get(
                    f"{base_url}/api/v1/video/analysis/{analysis_id}/status"
                )

                if status_response.status_code == 200:
                    status_data = status_response.json()
                    status = status_data["status"]
                    progress = status_data.get("progress_percentage", 0)

                    print(f"Status: {status}, Progress: {progress}%")

                    if status == "completed":
                        print("Analysis completed successfully!")
                        return analysis_id
                    elif status == "failed":
                        print(
                            f"Analysis failed: {status_data.get('error_message', 'Unknown error')}"
                        )
                        return None
                else:
                    print(f"Error checking status: {status_response.status_code}")
                    break

            print("Analysis timed out")
            return None

        else:
            print(f"Analysis request failed: {response.text}")
            return None

    except Exception as e:
        print(f"Error testing video analysis: {e}")
        return None


def test_analysis_results(base_url="http://localhost:8000", analysis_id=None):
    """Test analysis results endpoints."""
    if not analysis_id:
        print("\nNo analysis ID provided. Skipping results test.")
        return

    print(f"\nTesting analysis results for ID: {analysis_id}")

    try:
        # Get complete results
        response = requests.get(f"{base_url}/api/v1/analysis/{analysis_id}")

        if response.status_code == 200:
            results = response.json()
            print("Complete Results:")
            print(f"  Status: {results['status']}")
            print(f"  Exercise Results: {results['exercise_results']}")
            print(f"  Velocity Metrics Count: {len(results['velocity_metrics'])}")
            print(f"  Summary Statistics: {results['summary_statistics']}")
        else:
            print(f"Error getting results: {response.status_code}")

        # Get velocity metrics
        response = requests.get(f"{base_url}/api/v1/analysis/{analysis_id}/metrics")

        if response.status_code == 200:
            metrics = response.json()
            print(f"\nVelocity Metrics ({len(metrics)} reps):")
            for i, metric in enumerate(metrics[:3]):  # Show first 3 reps
                print(
                    f"  Rep {metric['rep_number']}: "
                    f"Duration={metric['total_duration']:.2f}s, "
                    f"Peak Velocity={metric['peak_velocity']:.2f}, "
                    f"Quality={metric['rep_quality_score']:.2f}"
                )
        else:
            print(f"Error getting metrics: {response.status_code}")

        # Get summary statistics
        response = requests.get(f"{base_url}/api/v1/analysis/{analysis_id}/summary")

        if response.status_code == 200:
            stats = response.json()
            print(f"\nSummary Statistics:")
            print(f"  Total Reps: {stats['total_reps_analyzed']}")
            print(f"  Concentric Velocity: {stats['concentric_velocity_stats']}")
            print(f"  Quality Stats: {stats['quality_stats']}")
        else:
            print(f"Error getting summary: {response.status_code}")

    except Exception as e:
        print(f"Error testing analysis results: {e}")


def test_list_analyses(base_url="http://localhost:8000"):
    """Test listing all analyses."""
    print("\nTesting list analyses...")

    try:
        response = requests.get(f"{base_url}/api/v1/analysis/")

        if response.status_code == 200:
            analyses = response.json()
            print(f"Found {len(analyses)} analyses:")
            for analysis in analyses[:5]:  # Show first 5
                print(f"  ID: {analysis['analysis_id']}")
                print(f"  Created: {analysis.get('created_at', 'Unknown')}")
                print(f"  Reps: {analysis.get('total_reps', 0)}")
                print()
        else:
            print(f"Error listing analyses: {response.status_code}")

    except Exception as e:
        print(f"Error testing list analyses: {e}")


def main():
    """Main test function."""
    import argparse

    parser = argparse.ArgumentParser(description="Test AI Trainer API")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--video", help="Path to test video file")
    parser.add_argument("--analysis-id", help="Analysis ID to test results")

    args = parser.parse_args()

    print("AI Trainer API Test Suite")
    print("=" * 50)

    # Test health check
    if not test_health_check(args.url):
        print("API is not available. Exiting.")
        return

    # Test video analysis if video provided
    analysis_id = None
    if args.video:
        analysis_id = test_video_analysis(args.url, args.video)

    # Use provided analysis ID if no video test was run
    if not analysis_id and args.analysis_id:
        analysis_id = args.analysis_id

    # Test analysis results
    test_analysis_results(args.url, analysis_id)

    # Test list analyses
    test_list_analyses(args.url)

    print("\nTest suite completed!")


if __name__ == "__main__":
    main()
