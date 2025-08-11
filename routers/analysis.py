#!/usr/bin/env python3

import uuid
import valkey
import json
import cv2
import httpx
import supervision as sv
import numpy as np
import os
import shutil
import tempfile
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import (
    APIRouter,
    Depends,
    BackgroundTasks,
    HTTPException,
    status,
    UploadFile,
    File,
)
from fastapi.responses import JSONResponse
from ollama import AsyncClient
from moviepy import VideoFileClip

# Correctly import the Pydantic model from your schemas
from schemas import AnalysisJob
from dependencies import get_valkey_client, get_ollama_client, require_managerial_user
from loguru import logger

# --- Configuration ---
logger.add("./logs/analysis.log", rotation="1 week", level="INFO")

# YOLO service running in a separate container
YOLO_SERVICE_URL = "http://yolo_service:5000/detect"

# Create a single, reusable async client for performance
async_http_client = httpx.AsyncClient(
    timeout=30.0
)  # Increased timeout for potentially slower model responses

router = APIRouter(
    prefix="/analyse",
    tags=["Analysis"],
    dependencies=[Depends(require_managerial_user)],
)

# --- Helper Functions ---


async def get_detections_from_service(frame: np.ndarray) -> Optional[List[Dict]]:
    """Encodes a frame and sends it to the YOLO service for detection."""
    try:
        is_success, buffer = cv2.imencode(".jpg", frame)
        if not is_success:
            logger.warning("Failed to encode frame to JPEG.")
            return None

        files = {"file": (f"{uuid.uuid4()}.jpg", buffer.tobytes(), "image/jpeg")}
        response = await async_http_client.post(YOLO_SERVICE_URL, files=files)
        response.raise_for_status()
        return response.json()

    except httpx.RequestError as e:
        logger.error(f"HTTP request to YOLO service failed: {e}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred when calling YOLO service: {e}")
        return None


async def process_video_in_background(
    job_id: str,
    temp_video_path: str,
    valkey_client: valkey.Valkey,
    ollama_client: AsyncClient,
):
    """
    The core background task for video processing.
    """
    job_key = f"job:{job_id}"
    temp_dir = os.path.dirname(temp_video_path)

    try:
        # 1. Update job status to 'Processing'
        initial_status = {
            "status": "processing",
            "message": "Video chunking started.",
            "results": None,
        }
        valkey_client.set(job_key, json.dumps(initial_status))
        logger.info(f"Job {job_id}: Started processing video {temp_video_path}")

        # 2. Split video into 1-minute (120 seconds) chunks
        video = VideoFileClip(temp_video_path)
        duration = video.duration
        chunk_duration = 60  # 1 minutes

        chunk_paths = []
        for i in range(0, int(duration), chunk_duration):
            start_time = i
            end_time = min(i + chunk_duration, duration)
            chunk_filename = os.path.join(temp_dir, f"chunk_{len(chunk_paths)}.mp4")

            logger.info(
                f"Job {job_id}: Creating chunk {len(chunk_paths)} from {start_time}s to {end_time}s."
            )
            subclip = video.subclip(start_time, end_time)
            subclip.write_videofile(
                chunk_filename, codec="libx264", audio=False, logger=None
            )
            chunk_paths.append(chunk_filename)

        video.close()

        # 3. Process each chunk
        all_detection_results = []
        tracker = sv.ByteTrack()

        for chunk_index, chunk_path in enumerate(chunk_paths):
            logger.info(
                f"Job {job_id}: Processing chunk {chunk_index+1}/{len(chunk_paths)}."
            )
            valkey_client.set(
                job_key,
                json.dumps(
                    {
                        "status": "processing",
                        "message": f"Analyzing chunk {chunk_index+1}/{len(chunk_paths)}.",
                        "results": None,
                    }
                ),
            )

            tracker.reset()
            frame_generator = sv.get_video_frames_generator(source_path=chunk_path)

            for frame_index, frame in enumerate(frame_generator):
                yolo_raw_results = await get_detections_from_service(frame)

                # ### CORE FIX ###
                # Manually construct supervision.Detections from the JSON response
                if yolo_raw_results:
                    # Unpack the list of dictionaries into numpy arrays
                    boxes = np.array([item["box"] for item in yolo_raw_results])
                    confidences = np.array(
                        [item["confidence"] for item in yolo_raw_results]
                    )
                    class_ids = np.array(
                        [item["class_id"] for item in yolo_raw_results], dtype=int
                    )

                    detections = sv.Detections(
                        xyxy=boxes, confidence=confidences, class_id=class_ids
                    )
                else:
                    # If detection fails or returns nothing, use an empty Detections object
                    detections = sv.Detections.empty()

                # Update tracker with new detections
                tracked_detections = tracker.update_with_detections(detections)

                # Collect data
                for detection_data in tracked_detections:
                    xyxy, mask, confidence, class_id, tracker_id = detection_data
                    all_detection_results.append(
                        {
                            "chunk_index": chunk_index,
                            "frame_index": frame_index,
                            "box": [int(coord) for coord in xyxy],
                            "confidence": float(confidence),
                            "class_id": int(class_id),
                            "tracker_id": int(tracker_id),
                        }
                    )

        # 4. Finalize job: Update status to 'Completed' and store results
        final_status = {
            "status": "completed",
            "message": f"Analysis complete. Found {len(all_detection_results)} tracked detections.",
            "results": all_detection_results,
        }
        valkey_client.set(job_key, json.dumps(final_status))
        logger.info(f"Job {job_id}: Processing completed successfully.")

    except Exception as e:
        logger.error(f"Job {job_id}: Failed with error: {e}", exc_info=True)
        error_status = {"status": "failed", "message": str(e), "results": None}
        valkey_client.set(job_key, json.dumps(error_status))

    finally:
        logger.info(f"Job {job_id}: Cleaning up temporary directory {temp_dir}.")
        shutil.rmtree(temp_dir, ignore_errors=True)


# --- API Endpoints ---


@router.post("/", response_model=AnalysisJob, status_code=status.HTTP_202_ACCEPTED)
async def analyse_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="The video file to be analyzed."),
    valkey_client: valkey.Valkey = Depends(get_valkey_client),
    ollama_client: AsyncClient = Depends(get_ollama_client),
):
    """
    Accepts a video file, starts a background analysis job, and returns a job ID.
    """
    if not file.content_type.startswith("video/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Please upload a video.",
        )

    job_id = str(uuid.uuid4())
    temp_dir = tempfile.mkdtemp()
    temp_video_path = os.path.join(temp_dir, file.filename)

    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    logger.info(
        f"Received video upload. Starting job {job_id}. File saved to {temp_video_path}"
    )

    background_tasks.add_task(
        process_video_in_background,
        job_id,
        temp_video_path,
        valkey_client,
        ollama_client,
    )

    return {
        "job_id": job_id,
        "message": "Analysis job accepted and started.",
        "status_url": router.url_path_for("get_analysis_status", job_id=job_id),
    }


@router.get(
    "/status/{job_id}", name="get_analysis_status", response_model=Dict[str, Any]
)
async def get_analysis_status(
    job_id: str, valkey_client: valkey.Valkey = Depends(get_valkey_client)
):
    """
    Retrieves the status and results of a previously started analysis job.
    """
    job_data = valkey_client.get(f"job:{job_id}")
    if not job_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Job ID not found."
        )
    return JSONResponse(content=json.loads(job_data))
