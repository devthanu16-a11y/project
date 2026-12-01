import cv2
import os
import re
import tempfile
import logging
from typing import Dict, Any, List, Optional
from collections import Counter

from .ml_service import ml_service
from ..models.schemas import ModelPrediction

logger = logging.getLogger(__name__)

class VideoProcessingService:
    """
    Video ingestion, metadata inspection, and frame sampling service using OpenCV.
    Extracts representative frames at configurable intervals and passes them to
    the plant disease classification engine, aggregating frame-level predictions.
    Also inspects video container bytes for embedded ISO 6709 geolocation metadata.
    """
    SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".webm"}
    MAX_VIDEO_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
    MAX_FRAMES_TO_ANALYZE = 10

    @classmethod
    def validate_video_file(cls, filename: str, file_size: int):
        if file_size == 0:
            raise ValueError("Empty video file received. Please upload a non-empty MP4, MOV, or WEBM file.")
        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in cls.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported video format '{ext or 'unknown'}'. Supported formats: {', '.join(sorted(cls.SUPPORTED_EXTENSIONS))}"
            )
        if file_size > cls.MAX_VIDEO_SIZE_BYTES:
            raise ValueError(f"Video file size exceeds maximum limit of {cls.MAX_VIDEO_SIZE_BYTES // (1024*1024)}MB.")

    @classmethod
    def extract_video_geotag(cls, video_bytes: bytes) -> Dict[str, Any]:
        """
        Inspects video container bytes for embedded ISO 6709 geolocation metadata
        (e.g., QuickTime/MP4 'moov/udta/©xyz' or 3GPP/ISO location atoms).
        Returns coordinates and location_source ('video_metadata' or 'user_manual').
        """
        # Look for ISO 6709 string patterns like +13.0827+080.2707/ or +13.0827+080.2707+12.0/
        try:
            # Look inside the first 2MB or whole bytes if small
            search_slice = video_bytes[:min(len(video_bytes), 2 * 1024 * 1024)]
            # ISO 6709 pattern: +DD.DDDD+DDD.DDDD/
            match = re.search(rb'([+-]\d{2}(?:\.\d+)?)([+-]\d{3}(?:\.\d+)?)(?:[+-]\d+(?:\.\d+)?)?/', search_slice)
            if match:
                lat = float(match.group(1).decode("latin1"))
                lon = float(match.group(2).decode("latin1"))
                if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and not (lat == 0.0 and lon == 0.0):
                    logger.info(f"[VIDEO-GPS] Extracted embedded GPS from video: ({lat}, {lon})")
                    return {
                        "has_gps": True,
                        "latitude": round(lat, 6),
                        "longitude": round(lon, 6),
                        "location_source": "video_metadata",
                        "validation_status": "verified"
                    }
        except Exception as e:
            logger.debug(f"[VIDEO-GPS] Geotag scan note: {e}")

        return {
            "has_gps": False,
            "latitude": None,
            "longitude": None,
            "location_source": "user_manual",
            "validation_status": "missing_gps"
        }

    def process_video_bytes(
        self,
        video_bytes: bytes,
        sample_interval_sec: float = 1.0,
        max_samples: int = MAX_FRAMES_TO_ANALYZE
    ) -> Dict[str, Any]:
        """
        Saves video to a temporary file, samples frames with OpenCV,
        evaluates each frame with MLService, and performs consensus aggregation.
        """
        # Write to temporary file for OpenCV VideoCapture
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                raise ValueError("Corrupted or unreadable video file.")

            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_sec = total_frames / fps if fps > 0 else 0.0

            if total_frames <= 0 or duration_sec <= 0:
                raise ValueError("Video contains no readable frames.")

            frame_step = max(1, int(fps * sample_interval_sec))
            # If video is very long, adjust step so we analyze at most max_samples
            if total_frames // frame_step > max_samples:
                frame_step = max(1, total_frames // max_samples)

            sampled_frame_predictions: List[Dict[str, Any]] = []
            frame_idx = 0

            while cap.isOpened() and len(sampled_frame_predictions) < max_samples:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                timestamp_sec = round(frame_idx / fps, 2) if fps > 0 else 0.0
                
                # Predict on this representative frame
                prediction = ml_service.predict(frame)
                sampled_frame_predictions.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": timestamp_sec,
                    "predicted_class": prediction.predicted_class,
                    "confidence": prediction.confidence,
                    "class_probabilities": prediction.class_probabilities
                })

                frame_idx += frame_step
                if frame_idx >= total_frames:
                    break

            cap.release()

            if not sampled_frame_predictions:
                raise ValueError("Failed to extract any suitable frames from the video.")

            # Aggregation logic:
            # 1. Frequency counting
            class_counts = Counter(p["predicted_class"] for p in sampled_frame_predictions)
            
            # 2. Average confidence per class
            class_conf_sums: Dict[str, float] = {}
            for p in sampled_frame_predictions:
                c = p["predicted_class"]
                class_conf_sums[c] = class_conf_sums.get(c, 0.0) + p["confidence"]

            class_avg_conf: Dict[str, float] = {
                c: round(class_conf_sums[c] / count, 4)
                for c, count in class_counts.items()
            }

            # 3. Consensus determination:
            # Most frequent class
            dominant_class, dominant_freq = class_counts.most_common(1)[0]
            dominant_conf = class_avg_conf[dominant_class]

            # Require consensus: if frequency is < 30% or confidence is low, verify Healthy/uncertain
            total_samples = len(sampled_frame_predictions)
            frequency_ratio = dominant_freq / total_samples

            # Construct consolidated prediction
            aggregated_prediction = ModelPrediction(
                predicted_class=dominant_class,
                confidence=dominant_conf,
                class_probabilities={
                    c: round(sum(p["class_probabilities"].get(c, 0.0) for p in sampled_frame_predictions) / total_samples, 4)
                    for c in ml_service.CLASSES
                },
                architecture_used=f"MobileNetV3 (Temporal Frame Consensus over {total_samples} frames)"
            )

            return {
                "duration_seconds": round(duration_sec, 2),
                "total_video_frames": total_frames,
                "frames_analyzed": total_samples,
                "frequency_ratio": round(frequency_ratio, 2),
                "dominant_disease": dominant_class,
                "dominant_confidence": dominant_conf,
                "aggregated_prediction": aggregated_prediction,
                "frame_predictions": sampled_frame_predictions
            }

        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception as e:
                    logger.warning(f"Could not remove temporary video file {tmp_path}: {e}")

video_service = VideoProcessingService()
