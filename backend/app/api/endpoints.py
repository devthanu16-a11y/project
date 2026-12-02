from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Form, Body, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile as StarletteUploadFile
from typing import List, Dict, Any, Optional
from datetime import datetime
import os
import io
import time
import json
import uuid
import asyncio
import logging
from PIL import Image

from ..models.schemas import (
    HealthCheckResponse,
    Coordinates,
    LocationDetails,
    ModelPrediction,
    DiseasePredictResponse,
    ImageUploadResponse,
    VideoUploadResponse,
    VideoAnalyzeResponse,
    WeatherResponse,
    HistoricalOutbreakRecord,
    NearbyHistoryResponse,
    RAGQueryRequest,
    RAGQueryResponse,
    RiskAssessmentRequest,
    RiskAssessmentResponse,
    CommonDiseaseAnalysisRequest,
    CommonDiseaseAnalysisResponse,
    AdvisoryGenerateRequest
)
from ..core.config import settings
from ..services.ml_service import ml_service
from ..services.gps_service import gps_service
from ..services.weather_service import weather_service
from ..services.historical_service import historical_service
from ..services.rag_service import rag_service
from ..services.risk_service import risk_service
from ..services.cloudinary_service import cloudinary_service
from ..services.firebase_service import firebase_service
from ..services.exif_service import exif_service, GPSMetadataMissingError, InvalidGPSCoordinatesError
from ..services.geocoding_service import geocoding_service
from ..services.video_service import video_service
from ..services.analysis_orchestrator import analysis_orchestrator
from ..services.advisory_service import advisory_service
from ..services.knowledge_base import get_disease_knowledge, list_all_disease_knowledge
from ..services.ocr_service import ocr_service

logger = logging.getLogger(__name__)

router = APIRouter()

# -------------------------------------------------------------
# Module Diagnostics & System Health
# -------------------------------------------------------------

@router.get("/health", response_model=HealthCheckResponse, summary="API Health and Subsystem Status")
def health_check():
    rag_health = rag_service.check_health()
    ocr_diag = ocr_service.get_diagnostics()
    ocr_status = (
        f"{ocr_diag.get('primary_engine', 'unknown')} "
        f"(available={ocr_diag.get('ocr_available')}, "
        f"eng={ocr_diag.get('eng_traineddata_available')})"
    )
    return HealthCheckResponse(
        status="ok",
        timestamp=datetime.utcnow(),
        version=settings.VERSION,
        environment=settings.ENVIRONMENT,
        services={
            "ml_engine": ml_service.check_health(),
            "ocr_engine": ocr_status,
            "gemini": rag_health.get("gemini", "unknown"),
            "qdrant": rag_health.get("qdrant", "unknown"),
            "knowledge_base": rag_health.get("knowledge_base_chunks", "active"),
            "cloudinary": cloudinary_service.check_health(),
            "firebase": firebase_service.check_health(),
            "weather_api": "active"
        }
    )

@router.get("/classes", summary="List Supported Plant Disease Classes")
def get_disease_classes():
    return {
        "classes": settings.DISEASE_CLASSES,
        "count": len(settings.DISEASE_CLASSES),
        "target_crop": "Rice",
        "supported_architectures": ["MobileNetV3", "EfficientNet-B0"]
    }

# -------------------------------------------------------------
# Module 1: Geotagged Image Upload and EXIF GPS Extraction
# -------------------------------------------------------------

@router.post("/media/image", response_model=ImageUploadResponse, summary="Upload Plant Image (GPS Optional)")
async def upload_geotagged_image(
    file: UploadFile = File(...),
    require_gps: bool = Query(False, description="Whether to reject image if GPS is missing")
):
    """
    Module 1: Accepts JPEG/JPG/PNG plant images.
    Inspects embedded GPS EXIF metadata.
    If GPS exists: extracts coordinates, reverse-geocodes administrative location, sets location_source="image_exif".
    If GPS does not exist and require_gps=False: sets has_gps=False, location_source="user_manual",
    allowing frontend to prompt user for manual location entry without rejecting upload.
    Runs CNN inference on uploaded image.
    """
    filename = file.filename or "unknown.jpg"
    content_type = file.content_type or "image/jpeg"

    contents = await file.read()
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image size exceeds 15MB limit")

    # 1. Format inspection
    try:
        from PIL import Image
        import io
        img_inspect = Image.open(io.BytesIO(contents))
        detected_format = (img_inspect.format or "UNKNOWN").upper()
    except Exception as e:
        logger.error(f"[IMAGE-PARSE-ERROR] Failed to open image bytes: {e}")
        raise HTTPException(
            status_code=400,
            detail="Invalid image format. Supported formats are JPEG, JPG and PNG with embedded GPS metadata."
        )

    ext = os.path.splitext(filename)[1].lower()
    is_supported_ext = ext in {".jpg", ".jpeg", ".jfif", ".jpe", ".png"}
    is_supported_format = detected_format in {"JPEG", "MPO", "JPG", "PNG"}

    if not (is_supported_format or is_supported_ext):
        logger.warning(f"[FORMAT-REJECTED] Filename: {filename} | MIME: {content_type} | Detected Format: {detected_format}")
        raise HTTPException(
            status_code=400,
            detail="Invalid image format. Supported formats are JPEG, JPG and PNG with embedded GPS metadata."
        )

    # 2. Extract GPS metadata
    try:
        geotag = exif_service.extract_geotag(contents, filename=filename, content_type=content_type, require_gps=require_gps)
    except GPSMetadataMissingError:
        raise HTTPException(
            status_code=400,
            detail="GPS location metadata not found. Please upload an image containing embedded location information."
        )
    except InvalidGPSCoordinatesError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image parsing error: {str(e)}")

    has_gps = geotag.get("has_gps", False)
    lat = geotag.get("latitude")
    lon = geotag.get("longitude")
    loc_source = geotag.get("location_source", "image_exif" if has_gps else "user_manual")
    validation_status = geotag.get("validation_status", "verified" if has_gps else "missing_gps")
    message = geotag.get("message", "GPS metadata verified successfully." if has_gps else "GPS location metadata not found. Please confirm observation location manually.")

    # 3. Reverse geocode location if GPS is present
    location_details = None
    if has_gps and lat is not None and lon is not None:
        location_info = await geocoding_service.reverse_geocode(lat, lon)
        location_details = LocationDetails(
            village=location_info.get("village", ""),
            city=location_info.get("city", ""),
            district=location_info.get("district", ""),
            state=location_info.get("state", ""),
            country=location_info.get("country", ""),
            display_name=location_info.get("display_name", f"{lat:.4f}, {lon:.4f}"),
            latitude=lat,
            longitude=lon,
            location_source="image_exif"
        )

    # 4. Predict disease classification on image
    try:
        prediction = ml_service.predict(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vision model prediction failed: {str(e)}")

    # 5. Upload to Cloudinary (optional fallback)
    try:
        cloud_res = cloudinary_service.upload_image(contents, folder="plant_disease_geotagged_images")
        media_url = cloud_res["secure_url"]
        public_id = cloud_res["public_id"]
    except Exception:
        media_url = f"local://uploads/{filename}"
        public_id = str(uuid.uuid4())

    return ImageUploadResponse(
        status="success",
        validation_status=validation_status,
        message=message,
        media_url=media_url,
        public_id=public_id,
        media_type="image",
        latitude=lat,
        longitude=lon,
        latitude_ref=geotag.get("latitude_ref"),
        longitude_ref=geotag.get("longitude_ref"),
        detected_format=geotag.get("detected_format", detected_format),
        capture_datetime=geotag.get("capture_datetime"),
        location_details=location_details,
        prediction=prediction,
        has_gps=has_gps,
        location_source=loc_source
    )

# -------------------------------------------------------------
# Module 2: CNN Plant Disease Classification Endpoint
# -------------------------------------------------------------

@router.post("/predict/disease", summary="Classify Foliage Image with Trained CNN Model")
async def predict_disease_single(file: UploadFile = File(...)):
    """
    Accepts uploaded leaf image (JPEG, JPG, PNG, WEBP), validates format and size,
    applies preprocessing, and runs inference on the best-performing trained CNN model.
    Returns predicted disease, confidence, all class probabilities, and inference timing.
    """
    filename = file.filename or "leaf.jpg"
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty image file received. Please select a valid image.")
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image size exceeds 15MB limit.")

    # Validate image format using Pillow
    try:
        img_check = Image.open(io.BytesIO(contents))
        detected_format = (img_check.format or "UNKNOWN").upper()
        img_check.verify()
    except Exception as e:
        logger.warning(f"Invalid image uploaded to /predict/disease ({filename}): {e}")
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Please upload a valid JPEG, JPG, or PNG image."
        )

    if detected_format not in {"JPEG", "JPG", "MPO", "PNG", "WEBP"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{detected_format}'. Supported formats: JPEG, JPG, PNG, WEBP."
        )

    try:
        start_ts = time.perf_counter()
        prediction = ml_service.predict(contents)
        inference_ms = round((time.perf_counter() - start_ts) * 1000, 1)
        threshold = float(settings.CNN_CONFIDENCE_THRESHOLD)
        is_uncertain = float(prediction.confidence) < threshold
        return {
            "predicted_disease": prediction.predicted_class,
            "confidence": prediction.confidence,
            "class_probabilities": prediction.class_probabilities,
            "architecture_used": prediction.architecture_used,
            "model_name": prediction.architecture_used,
            "model_version": prediction.model_version,
            "filename": filename,
            "media_reference": filename,
            "detected_format": detected_format,
            "inference_time_ms": inference_ms,
            "prediction_timestamp": datetime.utcnow().isoformat() + "Z",
            "confidence_threshold": threshold,
            "is_uncertain": is_uncertain,
        }
    except Exception as e:
        logger.error(f"CNN prediction failure for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"CNN inference error: {str(e)}")

@router.get("/training/status", summary="Get CNN Model Training Progress & Metrics")
async def get_training_status():
    """
    Returns real-time CNN training status, dataset count, class distributions,
    training epochs, and final evaluation metrics for the training dashboard.
    """
    try:
        status_data = ml_service.get_training_status()
        return status_data
    except Exception as e:
        logger.error(f"Failed to fetch training status: {e}")
        raise HTTPException(status_code=500, detail=f"Training status query error: {str(e)}")

@router.get("/training/artifacts/{filename}", summary="Get Model Artifact Plot")
async def get_training_artifact(filename: str):
    """
    Serves training visual artifacts (confusion_matrix.png, training_history.png).
    """
    artifacts_dir = os.path.abspath(
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "models", "rice_disease")
    )
    safe_filename = os.path.basename(filename)
    file_path = os.path.join(artifacts_dir, safe_filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"Artifact {safe_filename} not found.")
    return FileResponse(file_path, media_type="image/png")

@router.post("/disease/predict", response_model=DiseasePredictResponse, summary="Classify Foliage Image with CNN Models")
async def predict_disease_image(file: UploadFile = File(...)):
    """
    Module 2: Evaluates uploaded leaf image with PyTorch MobileNetV3 and EfficientNet-B0 architectures.
    Returns predicted class, probabilities, model confidence, and dual-model consensus comparison.
    """
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty image file received.")

    try:
        comparison_res = ml_service.predict_with_comparison(contents)
        primary = comparison_res["primary_prediction"]

        return DiseasePredictResponse(
            predicted_class=primary["predicted_class"],
            confidence=primary["confidence"],
            class_probabilities=primary["probabilities"],
            architecture_used=primary["architecture"],
            model_version=comparison_res["model_version"],
            model_comparison=comparison_res
        )
    except Exception as e:
        logger.error(f"CNN prediction failure: {e}")
        raise HTTPException(status_code=500, detail=f"CNN inference error: {str(e)}")

# -------------------------------------------------------------
# Module 3: Historical Geolocation Disease Retrieval Endpoints
# -------------------------------------------------------------

@router.get("/history/nearby", response_model=NearbyHistoryResponse, summary="Search Historical Disease Outbreaks Near GPS")
async def get_nearby_history(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
    radius_km: float = Query(50.0, ge=1.0, le=500.0, description="Search radius in kilometers"),
    crop: str = Query("Rice", description="Crop type")
):
    """
    Module 3: Queries confirmed historical agricultural disease outbreaks near the GPS coordinates.
    Returns distance, dates, districts, sources, and verified ICAR records.
    """
    records = await historical_service.get_nearby_outbreaks(lat, lon, radius_km=radius_km, crop=crop)
    summary = historical_service.format_historical_summary(records, radius_km=radius_km)

    return NearbyHistoryResponse(
        latitude=lat,
        longitude=lon,
        radius_km=radius_km,
        count=summary["count"],
        status=summary["status"],
        message=summary["message"],
        outbreaks=records
    )

@router.get("/historical-outbreaks", summary="Historical Outbreaks Alias")
async def get_historical_outbreaks(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_km: float = Query(50.0, ge=1.0, le=500.0)
):
    records = await historical_service.get_nearby_outbreaks(lat, lon, radius_km)
    return {
        "latitude": lat,
        "longitude": lon,
        "radius_km": radius_km,
        "count": len(records),
        "outbreaks": records
    }

# -------------------------------------------------------------
# Module 4: Weather Data Retrieval & Environmental Suitability
# -------------------------------------------------------------

@router.get("/weather/location", response_model=WeatherResponse, summary="Retrieve Microclimate Weather & Suitability")
async def get_weather_location(
    lat: float = Query(..., ge=-90.0, le=90.0, description="Latitude"),
    lon: float = Query(..., ge=-180.0, le=180.0, description="Longitude"),
    disease: Optional[str] = Query("Rice Blast", description="Disease for environmental suitability calculation")
):
    """
    Module 4: Retrieves live microclimate parameters (temperature, relative humidity, precipitation, wind speed, observation time)
    and assesses disease-specific environmental suitability according to plant pathology criteria.
    """
    if not gps_service.validate_coordinates(lat, lon):
        raise HTTPException(status_code=400, detail="Invalid GPS coordinates range")

    weather_data = await weather_service.get_current_weather(lat, lon)
    suitability = weather_service.assess_disease_suitability(disease or "Rice Blast", weather_data)

    return WeatherResponse(
        latitude=lat,
        longitude=lon,
        temperature_celsius=weather_data.get("temperature_celsius", 25.0),
        relative_humidity_percent=weather_data.get("relative_humidity_percent", 70.0),
        precipitation_mm=weather_data.get("precipitation_mm", 0.0),
        wind_speed_kmh=weather_data.get("wind_speed_kmh", 5.0),
        observation_time=weather_data.get("observation_time"),
        source=weather_data.get("source", "Open-Meteo Real-time API"),
        disease_suitability=suitability
    )

@router.get("/weather", summary="General Weather Query")
async def get_weather(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0)
):
    if not gps_service.validate_coordinates(lat, lon):
        raise HTTPException(status_code=400, detail="Invalid GPS coordinates")
    return await weather_service.get_current_weather(lat, lon)

# -------------------------------------------------------------
# Module 5: Qdrant + Gemini RAG Query Endpoint
# -------------------------------------------------------------

@router.post("/rag/query", response_model=RAGQueryResponse, summary="Query Agricultural Knowledge via Qdrant & Gemini")
async def query_rag_knowledge(request: RAGQueryRequest):
    """
    Module 5: Retrieves relevant agricultural research chunks from Qdrant/ICAR
    and synthesizes an evidence-based explanation using Google Gemini.
    """
    try:
        chunks = rag_service.retrieve_relevant_knowledge(request.disease_name, limit=3)
        weather = request.weather or {"temperature_celsius": 28.0, "relative_humidity_percent": 80.0, "precipitation_mm": 0.5, "source": "Baseline"}
        
        explanation = await rag_service.generate_disease_explanation(
            disease_name=request.disease_name,
            confidence=request.confidence,
            weather=weather,
            historical_cases=request.historical_cases or 0,
            location_name=request.location_name or "Regional Field Site"
        )

        citations = [c.get("citation", "") for c in chunks if c.get("citation")]

        return RAGQueryResponse(
            disease_name=request.disease_name,
            explanation=explanation,
            retrieved_knowledge_chunks=chunks,
            source_citations=citations
        )
    except Exception as e:
        logger.error(f"RAG query error: {e}")
        raise HTTPException(status_code=500, detail=f"RAG reasoning error: {str(e)}")

# -------------------------------------------------------------
# Module 6: Multimodal Risk Assessment Endpoint
# -------------------------------------------------------------

@router.post("/risk/assess", response_model=RiskAssessmentResponse, summary="Calculate Multimodal Risk Score")
async def assess_multimodal_risk(request: RiskAssessmentRequest):
    """
    Module 6: Computes multimodal risk score:
      R = alpha * I_s + beta * H_s + gamma * W_s
    where alpha + beta + gamma = 1.0.
    """
    try:
        return await risk_service.compute_risk(request)
    except Exception as e:
        logger.error(f"Risk calculation error: {e}")
        raise HTTPException(status_code=500, detail=f"Risk assessment error: {str(e)}")

# -------------------------------------------------------------
# Module 8: Central Automatic Media Analysis Orchestration Endpoint
# -------------------------------------------------------------

@router.post("/analysis/run", summary="Run Full Automatic Multimodal Image/Media Analysis Pipeline")
async def run_automatic_analysis(
    file: UploadFile = File(..., description="Plant foliage image or video"),
    radius_km: float = Form(50.0),
    crop_type: str = Form("Rice"),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    location_source: Optional[str] = Form(None),
    village: Optional[str] = Form(None),
    city: Optional[str] = Form(None),
    district: Optional[str] = Form(None),
    state: Optional[str] = Form(None),
    country: Optional[str] = Form(None),
    display_name: Optional[str] = Form(None),
    media_type: Optional[str] = Form(None)
):
    """
    Module 8 Central Orchestration:
    Automatically coordinates all modules for submitted leaf image or video:
      1. Inspects GPS EXIF/container metadata or consumes user manual confirmed coordinates
      2. Runs CNN MobileNetV3 and EfficientNet-B0 inference (or temporal video consensus)
      3. Reverse-geocodes administrative location
      4. Searches nearby historical disease records from ICAR & state databases
      5. Retrieves weather & evaluates disease-specific environmental suitability
      6. Queries Qdrant & generates Gemini evidence-based explanation
      7. Computes multimodal risk score: R = alpha * I_s + beta * H_s + gamma * W_s
      8. Persists complete record into Firebase Firestore
    """
    filename = file.filename or "uploaded_plant_sample.jpg"
    content_type = file.content_type or "image/jpeg"
    contents = await file.read()

    # Determine media type
    ext = os.path.splitext(filename)[1].lower()
    is_video = media_type == "video" or ext in {".mp4", ".mov", ".webm"} or "video" in content_type
    detected_media = "video" if is_video else "image"

    manual_loc = None
    if latitude is not None and longitude is not None:
        manual_loc = {
            "village": village or "",
            "city": city or "",
            "district": district or "",
            "state": state or "",
            "country": country or "",
            "display_name": display_name or f"Coordinates: {latitude:.4f}, {longitude:.4f}"
        }

    try:
        result = await analysis_orchestrator.run_full_analysis(
            media_bytes=contents,
            media_type=detected_media,
            filename=filename,
            content_type=content_type,
            manual_latitude=latitude,
            manual_longitude=longitude,
            location_source=location_source,
            manual_location_details=manual_loc,
            radius_km=radius_km,
            crop_type=crop_type
        )
        return result
    except GPSMetadataMissingError:
        raise HTTPException(
            status_code=400,
            detail="GPS location metadata not found. Please upload an image containing embedded location information."
        )
    except InvalidGPSCoordinatesError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Orchestration failure: {e}")
        raise HTTPException(status_code=400, detail=str(e))

# -------------------------------------------------------------
# Video Workflows & Legacy Compatible Endpoints
# -------------------------------------------------------------

@router.post("/media/video", response_model=VideoUploadResponse, summary="Upload Plant Video File")
async def upload_plant_video(file: UploadFile = File(...)):
    filename = file.filename or ""
    contents = await file.read()
    file_size = len(contents)

    try:
        video_service.validate_video_file(filename, file_size)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))

    # Inspect video metadata for embedded GPS
    vid_geotag = video_service.extract_video_geotag(contents)
    has_gps = vid_geotag.get("has_gps", False)
    lat = vid_geotag.get("latitude")
    lon = vid_geotag.get("longitude")
    loc_source = vid_geotag.get("location_source", "video_metadata" if has_gps else "user_manual")

    location_details = None
    if has_gps and lat is not None and lon is not None:
        location_info = await geocoding_service.reverse_geocode(lat, lon)
        location_details = LocationDetails(
            village=location_info.get("village", ""),
            city=location_info.get("city", ""),
            district=location_info.get("district", ""),
            state=location_info.get("state", ""),
            country=location_info.get("country", ""),
            display_name=location_info.get("display_name", f"{lat:.4f}, {lon:.4f}"),
            latitude=lat,
            longitude=lon,
            location_source="video_metadata"
        )

    try:
        cloud_res = cloudinary_service.upload_video(contents, folder="plant_disease_videos")
        return VideoUploadResponse(
            status="success",
            media_url=cloud_res.get("secure_url", ""),
            public_id=cloud_res.get("public_id", ""),
            media_type="video",
            duration_seconds=cloud_res.get("duration"),
            bytes=file_size,
            has_gps=has_gps,
            latitude=lat,
            longitude=lon,
            location_source=loc_source,
            location_details=location_details,
            validation_status="verified" if has_gps else "missing_gps"
        )
    except Exception:
        return VideoUploadResponse(
            status="success",
            media_url=f"local://videos/{filename}",
            public_id=str(uuid.uuid4()),
            media_type="video",
            duration_seconds=None,
            bytes=file_size,
            has_gps=has_gps,
            latitude=lat,
            longitude=lon,
            location_source=loc_source,
            location_details=location_details,
            validation_status="verified" if has_gps else "missing_gps"
        )

@router.post("/media/video/analyze", response_model=VideoAnalyzeResponse, summary="Sample Frames and Classify Video")
async def analyze_video_frames(file: UploadFile = File(...)):
    filename = file.filename or ""
    contents = await file.read()
    file_size = len(contents)

    try:
        video_service.validate_video_file(filename, file_size)
        analysis_result = video_service.process_video_bytes(contents)
        return VideoAnalyzeResponse(
            status="success",
            duration_seconds=analysis_result["duration_seconds"],
            total_video_frames=analysis_result["total_video_frames"],
            frames_analyzed=analysis_result["frames_analyzed"],
            frequency_ratio=analysis_result["frequency_ratio"],
            dominant_disease=analysis_result["dominant_disease"],
            dominant_confidence=analysis_result["dominant_confidence"],
            aggregated_prediction=analysis_result["aggregated_prediction"],
            frame_predictions=analysis_result["frame_predictions"]
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Video analysis error: {str(e)}")

@router.post("/disease/analyze", summary="Execute Disease Analysis Pipeline (Supports MP4 Multipart Upload or JSON Payload)")
async def execute_disease_analysis(request: Request):
    """
    Supports two input modes:
    1. multipart/form-data: Direct MP4/MOV/WEBM video upload (`file`) with optional manual coordinates/location fields.
       Validates video format and size, samples frames via OpenCV + PyTorch CNN pipeline, and if coordinates
       are provided (manually or via embedded video metadata), runs full weather, historical, risk, and RAG analysis.
    2. application/json: Pre-computed `CommonDiseaseAnalysisRequest` payload from image/video preprocessing.
    """
    content_type = (request.headers.get("content-type") or "").lower()

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload_file = form.get("file")
        if upload_file is None or not isinstance(upload_file, StarletteUploadFile):
            raise HTTPException(
                status_code=400,
                detail="Video file is required in the 'file' form-data field."
            )

        filename = upload_file.filename or "upload.mp4"
        contents = await upload_file.read()
        file_size = len(contents)

        try:
            video_service.validate_video_file(filename, file_size)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))

        try:
            video_analysis = video_service.process_video_bytes(contents)
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as e:
            logger.error(f"Video frame analysis failed in /disease/analyze: {e}")
            raise HTTPException(status_code=500, detail=f"Video frame processing failed: {str(e)}")

        # Upload video to Cloudinary (with local fallback)
        try:
            cloud_res = cloudinary_service.upload_video(contents, folder="plant_disease_videos")
            media_url = cloud_res.get("secure_url") or f"local://videos/{filename}"
        except Exception:
            media_url = f"local://videos/{filename}"

        # Resolve coordinates from manual form inputs or embedded video metadata
        lat_raw = form.get("latitude")
        lon_raw = form.get("longitude")
        lat: Optional[float] = None
        lon: Optional[float] = None
        loc_source = str(form.get("location_source") or "user_manual")

        if lat_raw not in (None, "") and lon_raw not in (None, ""):
            try:
                lat = float(str(lat_raw))
                lon = float(str(lon_raw))
            except ValueError:
                raise HTTPException(status_code=400, detail="Latitude and longitude must be valid numbers.")
            if not gps_service.validate_coordinates(lat, lon):
                raise HTTPException(status_code=400, detail="Invalid coordinates: latitude must be -90..90, longitude -180..180.")
        else:
            vid_geotag = video_service.extract_video_geotag(contents)
            if vid_geotag.get("has_gps"):
                lat = vid_geotag["latitude"]
                lon = vid_geotag["longitude"]
                loc_source = "video_metadata"

        agg_pred: ModelPrediction = video_analysis["aggregated_prediction"]
        video_summary = {
            "status": "success",
            "duration_seconds": video_analysis["duration_seconds"],
            "total_video_frames": video_analysis["total_video_frames"],
            "frames_analyzed": video_analysis["frames_analyzed"],
            "frequency_ratio": video_analysis["frequency_ratio"],
            "dominant_disease": video_analysis["dominant_disease"],
            "dominant_confidence": video_analysis["dominant_confidence"],
            "aggregated_prediction": agg_pred.model_dump(),
            "frame_predictions": video_analysis["frame_predictions"],
        }

        # If no coordinates provided and no GPS in video, return processed video frame analysis cleanly
        if lat is None or lon is None:
            return {
                "status": "success",
                "has_gps": False,
                "media_type": "video",
                "media_url": media_url,
                "dominant_disease": video_analysis["dominant_disease"],
                "confidence": video_analysis["dominant_confidence"],
                "disease_prediction": agg_pred.model_dump(),
                "aggregated_prediction": agg_pred.model_dump(),
                "duration_seconds": video_analysis["duration_seconds"],
                "total_video_frames": video_analysis["total_video_frames"],
                "frames_analyzed": video_analysis["frames_analyzed"],
                "frequency_ratio": video_analysis["frequency_ratio"],
                "frame_predictions": video_analysis["frame_predictions"],
                "video_analysis": video_summary,
                "message": "Video frames processed successfully. Provide coordinates for full geo-aware multimodal risk assessment.",
            }

        village = str(form.get("village") or "")
        district = str(form.get("district") or "")
        state = str(form.get("state") or "")
        country = str(form.get("country") or "")
        display_name = str(form.get("display_name") or "").strip()
        crop_type = str(form.get("crop_type") or "Rice")

        if not display_name:
            geo = await geocoding_service.reverse_geocode(lat, lon)
            village = village or geo.get("village", "")
            district = district or geo.get("district", "")
            state = state or geo.get("state", "")
            country = country or geo.get("country", "")
            display_name = geo.get("display_name") or f"{lat:.4f}, {lon:.4f}"

        loc_details = LocationDetails(
            village=village,
            district=district,
            state=state,
            country=country,
            display_name=display_name,
            latitude=lat,
            longitude=lon,
            location_source=loc_source,
        )
        coords = Coordinates(latitude=lat, longitude=lon, source=loc_source)

        return await _complete_common_disease_analysis(
            media_type="video",
            media_url=media_url,
            coordinates=coords,
            location_details=loc_details,
            loc_source=loc_source,
            capture_datetime=None,
            crop_type=crop_type,
            visual_prediction=agg_pred,
            video_analysis=video_summary,
        )

    # Default / JSON mode (application/json)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unsupported or malformed request body. Send JSON payload or multipart/form-data with a video file."
        )

    try:
        parsed_req = CommonDiseaseAnalysisRequest(**body)
    except Exception as ve:
        raise HTTPException(status_code=422, detail=f"Invalid analysis request fields: {str(ve)}")

    lat = parsed_req.coordinates.latitude
    lon = parsed_req.coordinates.longitude
    if not gps_service.validate_coordinates(lat, lon):
        raise HTTPException(status_code=400, detail="Invalid coordinates provided for disease analysis.")

    loc_source = parsed_req.location_source or parsed_req.location_details.location_source or "user_manual"
    parsed_req.location_details.location_source = loc_source

    return await _complete_common_disease_analysis(
        media_type=parsed_req.media_type,
        media_url=parsed_req.media_url,
        coordinates=parsed_req.coordinates,
        location_details=parsed_req.location_details,
        loc_source=loc_source,
        capture_datetime=parsed_req.capture_datetime,
        crop_type=parsed_req.crop_type,
        visual_prediction=parsed_req.visual_prediction,
        video_analysis=None,
    )


async def _complete_common_disease_analysis(
    media_type: str,
    media_url: str,
    coordinates: Coordinates,
    location_details: LocationDetails,
    loc_source: str,
    capture_datetime: Optional[str],
    crop_type: str,
    visual_prediction: ModelPrediction,
    video_analysis: Optional[Dict[str, Any]] = None,
) -> CommonDiseaseAnalysisResponse:
    lat = coordinates.latitude
    lon = coordinates.longitude

    weather = await weather_service.get_weather_for_observation(lat, lon, capture_datetime=capture_datetime)
    weather_suitability = weather_service.assess_disease_suitability(visual_prediction.predicted_class, weather)
    outbreaks = await historical_service.get_nearby_outbreaks(lat, lon, radius_km=50.0, crop=crop_type)
    historical_summary = historical_service.format_historical_summary(outbreaks, radius_km=50.0)

    risk_calc = risk_service.calculate_multimodal_risk(
        disease_name=visual_prediction.predicted_class,
        visual_confidence=visual_prediction.confidence,
        weather_suitability=weather_suitability,
        historical_records=outbreaks,
        radius_km=50.0,
    )

    rag_explanation = await rag_service.generate_disease_explanation(
        disease_name=visual_prediction.predicted_class,
        confidence=visual_prediction.confidence,
        weather=weather,
        historical_cases=len(outbreaks),
        location_name=location_details.display_name or "Observation Site",
        nearby_records=outbreaks
    )

    risk_result = RiskAssessmentResponse(
        risk_level=risk_calc["risk_level"],
        risk_score=risk_calc["risk_score"],
        primary_threat=visual_prediction.predicted_class,
        location_source=loc_source,
        formula=risk_calc.get("formula_definition"),
        weights_configured=risk_calc.get("weights_configured"),
        weights_effective=risk_calc.get("weights_effective"),
        component_scores=risk_calc.get("component_scores"),
        evidence_availability=risk_calc.get("evidence_availability"),
        contributing_historical_outbreaks=risk_calc.get("contributing_historical_outbreaks"),
        multimodal_factors={
            "weather": weather,
            "weather_suitability": weather_suitability,
            "nearby_historical_outbreaks_count": len(outbreaks),
            "historical_records": outbreaks,
            "risk_breakdown": risk_calc,
        },
        preventative_guidance=[
            "Maintain optimal field aeration and avoid high-density transplanting.",
            "Balance nitrogen fertilizer usage with potassium (K2O) supplementation.",
            "Monitor water drainage channels during persistent rains and overcast weather.",
        ],
        curative_measures=[
            "Isolate identified diseased foliage clusters to limit sporulation and splash spread.",
            f"Follow ICAR protocol for {visual_prediction.predicted_class} intervention.",
            "Conduct routine surveillance within a 1 km perimeter of the identified locus.",
        ],
        rag_explanation=rag_explanation,
        disclaimer=risk_calc.get("disclaimer"),
    )

    analysis_id = str(uuid.uuid4())
    timestamp_str = datetime.utcnow().isoformat()

    record_to_store = {
        "id": analysis_id,
        "timestamp": timestamp_str,
        "media_type": media_type,
        "media_url": media_url,
        "latitude": lat,
        "longitude": lon,
        "location_source": loc_source,
        "resolved_location": location_details.model_dump(),
        "capture_datetime": capture_datetime,
        "crop_type": crop_type,
        "disease_prediction": visual_prediction.model_dump(),
        "model_confidence": visual_prediction.confidence,
        "weather_information": weather,
        "historical_retrieval_evidence": outbreaks,
        "rag_explanation": rag_explanation,
        "risk_assessment": risk_result.model_dump()
    }

    storage_res = firebase_service.save_analysis_record(record_to_store)

    advisory_res = None
    try:
        advisory_res = await advisory_service.generate_advisory(
            predicted_disease=visual_prediction.predicted_class,
            confidence=visual_prediction.confidence,
            class_probabilities=visual_prediction.class_probabilities,
            model_name=visual_prediction.architecture_used,
            model_version=visual_prediction.model_version or ml_service.MODEL_VERSION,
            media_reference=media_url,
            media_type=media_type,
            prediction_timestamp=timestamp_str + "Z",
            latitude=lat,
            longitude=lon,
            district=location_details.district,
            state=location_details.state,
            location_name=location_details.display_name,
            report_date=capture_datetime,
            frame_predictions=video_analysis.get("frame_predictions") if video_analysis else None,
            weather_override=weather,
            historical_override=outbreaks,
            persist=True,
        )
    except Exception as adv_err:
        logger.warning(f"Advisory generation note: {adv_err}")

    return CommonDiseaseAnalysisResponse(
        analysis_id=analysis_id,
        timestamp=timestamp_str,
        media_type=media_type,
        media_url=media_url,
        coordinates=coordinates,
        location_details=location_details,
        location_source=loc_source,
        capture_datetime=capture_datetime,
        crop_type=crop_type,
        disease_prediction=visual_prediction,
        weather=weather,
        weather_suitability=weather_suitability,
        historical_evidence=outbreaks,
        historical_summary=historical_summary,
        rag_explanation=rag_explanation,
        risk_assessment=risk_result,
        storage_status=storage_res.get("status", "saved"),
        video_analysis=video_analysis,
        advisory=advisory_res,
    )

# -------------------------------------------------------------
# Module 9: AI Disease Diagnosis & Farmer Advisory Endpoints
# -------------------------------------------------------------

@router.post("/advisory/generate", summary="Generate AI Disease Diagnosis & Farmer Advisory")
async def generate_farmer_advisory(request: AdvisoryGenerateRequest):
    """
    Generates a complete, structured farmer advisory from CNN prediction outputs,
    verified 6-class knowledge base, weather suitability, historical Qdrant/ICAR outbreaks,
    and Gemini + LangChain RAG explanation.
    """
    if request.latitude is not None and request.longitude is not None:
        if not gps_service.validate_coordinates(request.latitude, request.longitude):
            raise HTTPException(status_code=400, detail="Invalid coordinates provided for weather/historical lookup.")

    try:
        advisory = await advisory_service.generate_advisory(
            predicted_disease=request.predicted_disease,
            confidence=request.confidence,
            class_probabilities=request.class_probabilities,
            model_name=request.model_name or "MobileNetV3-Large",
            model_version=request.model_version or ml_service.MODEL_VERSION,
            media_reference=request.media_reference or "uploaded_media",
            media_type=request.media_type or "image",
            prediction_timestamp=request.prediction_timestamp,
            latitude=request.latitude,
            longitude=request.longitude,
            district=request.district,
            state=request.state,
            location_name=request.location_name,
            report_date=request.report_date,
            crop_stage=request.crop_stage,
            soil_test_info=request.soil_test_info,
            fertilizer_history=request.fertilizer_history,
            frame_predictions=request.frame_predictions,
            persist=True,
        )
        return advisory
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error(f"Advisory generation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Advisory generation failed: {str(e)}")


@router.get("/advisory/disease/{disease_name}", summary="Get Verified Disease Knowledge Base Entry")
async def get_advisory_disease_info(disease_name: str):
    """
    Returns verified agricultural pathology, nutrient, prevention, treatment, and reference details
    for one of the 6 supported rice disease classes (or 'all' for full catalog).
    """
    if disease_name.strip().lower() == "all":
        entries = list_all_disease_knowledge()
        return {"count": len(entries), "diseases": entries}

    entry = get_disease_knowledge(disease_name)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=f"Disease '{disease_name}' not found in verified rice disease knowledge base."
        )
    return entry


@router.get("/advisory/history", summary="Get Stored Farmer Advisory History")
async def get_advisory_history(limit: int = Query(20, ge=1, le=100)):
    """Returns recently generated and stored farmer advisories."""
    records = firebase_service.get_recent_advisories(limit=limit)
    return {"count": len(records), "advisories": records}


@router.delete("/advisory/history/{advisory_id}", summary="Delete Stored Farmer Advisory Record")
async def delete_advisory_history_item(advisory_id: str):
    """Deletes a saved advisory or analysis record by ID from backend storage."""
    deleted = firebase_service.delete_advisory_record(advisory_id)
    return {"deleted": deleted, "advisory_id": advisory_id}


@router.get("/advisory/weather", summary="Get Weather, Forecast & Disease Suitability for Advisory")
async def get_advisory_weather(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    disease: str = Query("Leaf Blast"),
    report_date: Optional[str] = Query(None)
):
    """Returns current ambient weather, 3-day forecast (when online), and disease-specific suitability."""
    if not gps_service.validate_coordinates(lat, lon):
        raise HTTPException(status_code=400, detail="Invalid GPS coordinates range.")
    weather_data = await weather_service.get_weather_for_observation(lat, lon, capture_datetime=report_date)
    suitability = weather_service.assess_disease_suitability(disease, weather_data)
    return {
        "latitude": lat,
        "longitude": lon,
        "current_weather": weather_data,
        "forecast": weather_data.get("forecast", []),
        "forecast_available": bool(weather_data.get("forecast_available", False)),
        "suitability": suitability,
    }

@router.post("/location/extract-from-image", summary="Extract GPS & Address from Image EXIF and OCR")
async def extract_location_from_image(file: UploadFile = File(...)):
    """
    Priority-based location extraction from JPEG/JPG/PNG images:
      1. Native GPS EXIF metadata
      2. Printed GPS coordinates, Plus Code, PIN code, and address via OCR
      3. Reverse geocoding using valid extracted coordinates
      4. Flags EXIF vs OCR coordinate conflicts (>1 km) for user confirmation
    """
    filename = file.filename or "upload.jpg"
    content_type = file.content_type or "image/jpeg"
    contents = await file.read()

    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Empty image file received.")
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image size exceeds 15MB limit.")

    try:
        img_check = Image.open(io.BytesIO(contents))
        detected_format = (img_check.format or "UNKNOWN").upper()
        img_check.verify()
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image file. Supported formats are JPEG, JPG, and PNG."
        )

    if detected_format not in {"JPEG", "JPG", "MPO", "PNG"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{detected_format}'. Supported formats are JPEG, JPG, and PNG."
        )

    # 1. Inspect native EXIF GPS metadata (never treats watermark as EXIF)
    exif_lat: Optional[float] = None
    exif_lon: Optional[float] = None
    exif_error: Optional[str] = None
    capture_dt: Optional[str] = None
    try:
        exif_res = exif_service.extract_geotag(
            contents, filename=filename, content_type=content_type, require_gps=False
        )
        capture_dt = exif_res.get("capture_datetime")
        if exif_res.get("has_gps") and exif_res.get("latitude") is not None and exif_res.get("longitude") is not None:
            exif_lat = float(exif_res["latitude"])
            exif_lon = float(exif_res["longitude"])
    except InvalidGPSCoordinatesError as e:
        exif_error = str(e)
    except Exception as e:
        logger.debug(f"EXIF extraction note in /location/extract-from-image: {e}")

    # 2. Run OCR on uploaded image to extract printed GPS coordinates & address
    ocr_res = await asyncio.to_thread(ocr_service.extract_from_image_bytes, contents)
    ocr_lat = ocr_res.get("latitude")
    ocr_lon = ocr_res.get("longitude")
    capture_dt = capture_dt or ocr_res.get("capture_datetime")
    ocr_available = bool(ocr_res.get("ocr_available", False))
    ocr_error = ocr_res.get("ocr_error")

    # 3. Conflict detection when both native EXIF and printed OCR coordinates are present
    has_conflict = False
    conflict_message: Optional[str] = None
    if exif_lat is not None and exif_lon is not None and ocr_lat is not None and ocr_lon is not None:
        diff_km = gps_service.calculate_distance_km(exif_lat, exif_lon, float(ocr_lat), float(ocr_lon))
        if diff_km > 1.0:
            has_conflict = True
            conflict_message = (
                f"Conflicting coordinates detected: Native EXIF GPS ({exif_lat:.5f}, {exif_lon:.5f}) "
                f"differs from printed image OCR GPS ({ocr_lat:.5f}, {ocr_lon:.5f}) by {diff_km:.2f} km. "
                f"Please review and confirm the correct observation location."
            )

    # 4. Priority selection: EXIF -> OCR -> Reverse Geocoding -> Manual
    primary_lat: Optional[float] = None
    primary_lon: Optional[float] = None
    source = "user_manual"
    confidence = float(ocr_res.get("confidence") or 0.0)

    if exif_lat is not None and exif_lon is not None:
        primary_lat, primary_lon = exif_lat, exif_lon
        source = "image_exif"
        confidence = max(confidence, 1.0)
    elif ocr_lat is not None and ocr_lon is not None and gps_service.validate_coordinates(float(ocr_lat), float(ocr_lon)):
        primary_lat, primary_lon = float(ocr_lat), float(ocr_lon)
        source = "image_ocr"

    address = ocr_res.get("address")
    plus_code = ocr_res.get("plus_code")
    village = ocr_res.get("village")
    district = ocr_res.get("district")
    state = ocr_res.get("state")
    pincode = ocr_res.get("pincode")
    country = ocr_res.get("country")

    if source == "user_manual" and any([address, plus_code, village, district, state, pincode, country]):
        source = "image_ocr"

    # 5. Enrich missing administrative fields via reverse geocoding when coordinates are valid
    reverse_geocoded = False
    if primary_lat is not None and primary_lon is not None:
        geo = await geocoding_service.reverse_geocode(primary_lat, primary_lon)
        if geo.get("geocoded"):
            reverse_geocoded = True
            if not village:
                village = geo.get("village") or geo.get("city") or None
            if not district:
                district = geo.get("district") or None
            if not state:
                state = geo.get("state") or None
            if not country:
                country = geo.get("country") or None
            if not pincode:
                pincode = geo.get("pincode") or None
            if not address and geo.get("display_name"):
                address = geo.get("display_name")

    # Build clean missing_fields list
    field_map = {
        "address": address,
        "latitude": primary_lat,
        "longitude": primary_lon,
        "village": village,
        "district": district,
        "state": state,
        "pincode": pincode,
        "country": country,
    }
    missing_fields = [k for k, v in field_map.items() if v is None or str(v).strip() == ""]

    has_coords = primary_lat is not None and primary_lon is not None
    has_any_addr = any([address, village, district, state, pincode, country, plus_code])

    if has_conflict:
        extraction_status = "conflict"
    elif has_coords and has_any_addr:
        extraction_status = "detected"
    elif has_coords or has_any_addr:
        extraction_status = "partial"
    else:
        extraction_status = "not_found"

    success = extraction_status in {"detected", "partial", "conflict"}

    return {
        "success": success,
        "source": source,
        "extraction_status": extraction_status,
        "reverse_geocoded": reverse_geocoded,
        "address": address,
        "plus_code": plus_code,
        "latitude": primary_lat,
        "longitude": primary_lon,
        "village": village,
        "district": district,
        "state": state,
        "pincode": pincode,
        "country": country,
        "confidence": round(confidence, 4),
        "missing_fields": missing_fields,
        "has_conflict": has_conflict,
        "conflict_message": conflict_message,
        "exif_error": exif_error,
        "exif_coordinates": {"latitude": exif_lat, "longitude": exif_lon} if exif_lat is not None and exif_lon is not None else None,
        "ocr_coordinates": {"latitude": ocr_lat, "longitude": ocr_lon} if ocr_lat is not None and ocr_lon is not None else None,
        "capture_datetime": capture_dt,
        "raw_ocr_text": ocr_res.get("raw_text", ""),
        "ocr_available": ocr_available,
        "ocr_error": ocr_error,
    }

@router.get("/location/reverse-geocode", summary="Reverse Geocode Coordinates")
async def reverse_geocode_location(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0)
):
    if not gps_service.validate_coordinates(lat, lon):
        raise HTTPException(status_code=400, detail="Invalid GPS coordinates range")
    return await geocoding_service.reverse_geocode(lat, lon)

@router.get("/location/search", summary="Search Location by Name")
async def search_location_by_name(q: str = Query(..., min_length=2)):
    return await geocoding_service.search_location(q)
