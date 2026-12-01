import logging
import uuid
from datetime import datetime
from typing import Dict, Any, Optional

from .exif_service import exif_service, GPSMetadataMissingError, InvalidGPSCoordinatesError
from .geocoding_service import geocoding_service
from .ml_service import ml_service
from .weather_service import weather_service
from .historical_service import historical_service
from .risk_service import risk_service
from .rag_service import rag_service
from .cloudinary_service import cloudinary_service
from .firebase_service import firebase_service
from .video_service import video_service
from .advisory_service import advisory_service
from ..models.schemas import Coordinates, LocationDetails, ModelPrediction

logger = logging.getLogger(__name__)

class AnalysisOrchestrator:
    """
    Central Analysis Orchestration Service.
    Coordinates the multimodal modules:
      1. Media ingestion (Image EXIF / Video ISO 6709 metadata / User manual location)
      2. CNN disease classification & dual-architecture comparison (MobileNetV3 vs EfficientNet-B0)
      3. Reverse geocoding of administrative boundaries
      4. Geospatial historical disease retrieval (ICAR / State Depts / Firestore)
      5. Real-time / Historical meteorological retrieval & disease-specific environmental suitability
      6. Qdrant vector retrieval of agricultural knowledge chunks
      7. Google Gemini evidence-based RAG agronomic reasoning with citations
      8. Multimodal risk assessment formula: R = alpha * I_s + beta * H_s + gamma * W_s
      9. Cloudinary asset upload & Firebase Firestore persistence
    """

    async def run_full_analysis(
        self,
        media_bytes: bytes,
        media_type: str = "image",
        filename: str = "field_sample.jpg",
        content_type: str = "image/jpeg",
        manual_latitude: Optional[float] = None,
        manual_longitude: Optional[float] = None,
        location_source: Optional[str] = None,
        manual_location_details: Optional[Dict[str, Any]] = None,
        radius_km: float = 50.0,
        crop_type: str = "Rice",
        alpha: float = 0.50,
        beta: float = 0.20,
        gamma: float = 0.30
    ) -> Dict[str, Any]:
        """
        Executes end-to-end multimodal analysis pipeline for images and videos,
        supporting both embedded GPS metadata and user manual location inputs.
        """
        analysis_id = str(uuid.uuid4())
        start_time = datetime.utcnow()
        capture_dt = None
        loc_source = location_source

        # Step 1: Location Resolution
        if manual_latitude is not None and manual_longitude is not None:
            lat = float(manual_latitude)
            lon = float(manual_longitude)
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise InvalidGPSCoordinatesError(
                    f"Invalid GPS coordinates: Latitude must be between -90 and 90, Longitude between -180 and 180. Extracted: ({lat}, {lon})"
                )
            loc_source = location_source or "user_manual"
        elif media_type == "video":
            vid_geotag = video_service.extract_video_geotag(media_bytes)
            if vid_geotag.get("has_gps"):
                lat = vid_geotag["latitude"]
                lon = vid_geotag["longitude"]
                loc_source = "video_metadata"
            else:
                raise GPSMetadataMissingError(
                    "GPS location metadata not found. Please confirm observation location manually."
                )
        else:
            # Image EXIF
            geotag = exif_service.extract_geotag(media_bytes, filename=filename, content_type=content_type, require_gps=False)
            if geotag.get("has_gps"):
                lat = geotag["latitude"]
                lon = geotag["longitude"]
                loc_source = "image_exif"
                capture_dt = geotag.get("capture_datetime")
            else:
                raise GPSMetadataMissingError(
                    "GPS location metadata not found. Please upload an image containing embedded location information."
                )

        # Step 2: Reverse Geocode Administrative Location
        if manual_location_details and manual_location_details.get("display_name"):
            location_details = {
                "village": manual_location_details.get("village", ""),
                "city": manual_location_details.get("city", ""),
                "district": manual_location_details.get("district", ""),
                "state": manual_location_details.get("state", ""),
                "country": manual_location_details.get("country", ""),
                "display_name": manual_location_details.get("display_name", f"Coordinates: {lat:.4f}, {lon:.4f}"),
                "latitude": lat,
                "longitude": lon,
                "location_source": loc_source
            }
        else:
            location_info = await geocoding_service.reverse_geocode(lat, lon)
            location_details = {
                "village": location_info.get("village", ""),
                "city": location_info.get("city", ""),
                "district": location_info.get("district", ""),
                "state": location_info.get("state", ""),
                "country": location_info.get("country", ""),
                "display_name": location_info.get("display_name", f"Coordinates: {lat:.4f}, {lon:.4f}"),
                "latitude": lat,
                "longitude": lon,
                "location_source": loc_source
            }

        # Step 3: CNN Deep Learning Classification
        if media_type == "video":
            vid_result = video_service.process_video_bytes(media_bytes)
            primary_pred = vid_result["aggregated_prediction"]
            disease_name = vid_result["dominant_disease"]
            confidence = vid_result["dominant_confidence"]
            ml_comparison = {
                "primary_prediction": {
                    "predicted_class": disease_name,
                    "confidence": confidence,
                    "probabilities": primary_pred.class_probabilities,
                    "architecture": primary_pred.architecture_used
                },
                "model_version": ml_service.MODEL_VERSION,
                "video_consensus": vid_result
            }
            probabilities = primary_pred.class_probabilities
            architecture_used = primary_pred.architecture_used
        else:
            ml_comparison = ml_service.predict_with_comparison(media_bytes)
            primary_pred = ml_comparison["primary_prediction"]
            disease_name = primary_pred["predicted_class"]
            confidence = primary_pred["confidence"]
            probabilities = primary_pred["probabilities"]
            architecture_used = primary_pred["architecture"]

        # Step 4: Meteorological Retrieval & Environmental Suitability
        weather_data = await weather_service.get_weather_for_observation(lat, lon, capture_datetime=capture_dt)
        suitability_eval = weather_service.assess_disease_suitability(disease_name, weather_data)

        # Step 5: Historical Geographical Disease Retrieval
        historical_records = await historical_service.get_nearby_outbreaks(lat, lon, radius_km=radius_km, crop=crop_type)
        historical_summary = historical_service.format_historical_summary(historical_records, radius_km=radius_km)

        # Step 6: Multimodal Risk Assessment (R = alpha * I_s + beta * H_s + gamma * W_s)
        risk_calc = risk_service.calculate_multimodal_risk(
            disease_name=disease_name,
            visual_confidence=confidence,
            weather_suitability=suitability_eval,
            historical_records=historical_records,
            radius_km=radius_km,
            alpha=alpha,
            beta=beta,
            gamma=gamma
        )

        # Step 7: Qdrant Retrieval & Gemini RAG Agronomic Reasoning
        rag_explanation = await rag_service.generate_disease_explanation(
            disease_name=disease_name,
            confidence=confidence,
            weather=weather_data,
            historical_cases=len(historical_records),
            location_name=location_details["display_name"],
            nearby_records=historical_records,
            model_comparison=ml_comparison
        )

        # Step 8: Cloudinary Media Upload
        try:
            if media_type == "video":
                cloud_res = cloudinary_service.upload_video(media_bytes, folder="plant_disease_analyses")
            else:
                cloud_res = cloudinary_service.upload_image(media_bytes, folder="plant_disease_analyses")
            media_url = cloud_res.get("secure_url", "")
            public_id = cloud_res.get("public_id", "")
        except Exception as e:
            logger.info(f"Cloudinary upload fallback ({e})")
            media_url = f"local://uploads/{filename}"
            public_id = str(uuid.uuid4())

        # Step 9: Assemble Structured Analysis Record
        analysis_record = {
            "analysis_id": analysis_id,
            "timestamp": start_time.isoformat() + "Z",
            "media_type": media_type,
            "media_url": media_url,
            "public_id": public_id,
            "coordinates": {
                "latitude": lat,
                "longitude": lon,
                "location_source": loc_source
            },
            "location_source": loc_source,
            "location_details": location_details,
            "capture_datetime": capture_dt,
            "crop_type": crop_type,
            "disease_prediction": {
                "predicted_class": disease_name,
                "confidence": confidence,
                "class_probabilities": probabilities,
                "architecture_used": architecture_used,
                "model_version": ml_comparison.get("model_version", ml_service.MODEL_VERSION)
            },
            "model_comparison": ml_comparison,
            "weather": weather_data,
            "weather_suitability": suitability_eval,
            "historical_evidence": historical_records,
            "historical_summary": historical_summary,
            "risk_assessment": {
                "risk_score": risk_calc["risk_score"],
                "risk_level": risk_calc["risk_level"],
                "formula": risk_calc["formula_definition"],
                "weights_configured": risk_calc["weights_configured"],
                "weights_effective": risk_calc["weights_effective"],
                "component_scores": risk_calc["component_scores"],
                "evidence_availability": risk_calc["evidence_availability"],
                "contributing_historical_outbreaks": risk_calc["contributing_historical_outbreaks"],
                "primary_threat": disease_name,
                "preventative_guidance": [
                    "Maintain proper plant spacing (20x15 cm) to optimize canopy aeration.",
                    "Apply potassium (K2O) to strengthen epidermal cell walls against penetration.",
                    "Monitor fields during high humidity (>85%) or leaf wetness periods."
                ],
                "curative_measures": [
                    "Isolate infected plant clusters immediately.",
                    f"Follow ICAR protocol for {disease_name} intervention.",
                    "Inspect surrounding crop perimeter within 500m."
                ],
                "rag_explanation": rag_explanation,
                "disclaimer": risk_calc["disclaimer"]
            },
            "rag_explanation": rag_explanation
        }

        # Step 9b: Generate Structured Farmer Advisory reusing already-retrieved weather & historical data
        try:
            advisory_res = await advisory_service.generate_advisory(
                predicted_disease=disease_name,
                confidence=confidence,
                class_probabilities=probabilities,
                model_name=architecture_used,
                model_version=ml_comparison.get("model_version", ml_service.MODEL_VERSION),
                media_reference=media_url or filename,
                media_type=media_type,
                prediction_timestamp=start_time.isoformat() + "Z",
                latitude=lat,
                longitude=lon,
                district=location_details.get("district"),
                state=location_details.get("state"),
                location_name=location_details.get("display_name"),
                report_date=capture_dt,
                frame_predictions=ml_comparison.get("video_consensus", {}).get("frame_predictions") if media_type == "video" else None,
                weather_override=weather_data,
                historical_override=historical_records,
                persist=True,
            )
            analysis_record["advisory"] = advisory_res
        except Exception as adv_err:
            logger.warning(f"Advisory generation warning in orchestrator: {adv_err}")

        # Step 10: Persist to Firebase Firestore
        storage_res = firebase_service.save_analysis_record(analysis_record)
        analysis_record["storage_status"] = storage_res.get("status", "saved")

        return analysis_record

    async def run_full_image_analysis(
        self,
        image_bytes: bytes,
        filename: str = "field_sample.jpg",
        content_type: str = "image/jpeg",
        radius_km: float = 50.0,
        crop_type: str = "Rice",
        alpha: float = 0.50,
        beta: float = 0.20,
        gamma: float = 0.30
    ) -> Dict[str, Any]:
        """
        Backwards-compatible wrapper for automated image analysis.
        """
        return await self.run_full_analysis(
            media_bytes=image_bytes,
            media_type="image",
            filename=filename,
            content_type=content_type,
            radius_km=radius_km,
            crop_type=crop_type,
            alpha=alpha,
            beta=beta,
            gamma=gamma
        )

analysis_orchestrator = AnalysisOrchestrator()
