import io
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.exif_service import exif_service, GPSMetadataMissingError, InvalidGPSCoordinatesError
from app.services.ml_service import ml_service
from app.services.historical_service import historical_service
from app.services.weather_service import weather_service
from app.services.risk_service import risk_service
from app.services.rag_service import rag_service
from app.services.analysis_orchestrator import analysis_orchestrator
from app.api.endpoints import router

def create_geotagged_image(lat: float = 13.0827, lon: float = 80.2707) -> bytes:
    img = Image.new("RGB", (224, 224), color=(40, 160, 40))
    exif = img.getexif()
    gps_ifd = exif.get_ifd(34853)
    
    lat_deg = int(abs(lat))
    lat_min = int((abs(lat) - lat_deg) * 60)
    lat_sec = round(((abs(lat) - lat_deg) * 60 - lat_min) * 60, 2)
    lat_ref = "N" if lat >= 0 else "S"

    lon_deg = int(abs(lon))
    lon_min = int((abs(lon) - lon_deg) * 60)
    lon_sec = round(((abs(lon) - lon_deg) * 60 - lon_min) * 60, 2)
    lon_ref = "E" if lon >= 0 else "W"

    gps_ifd[1] = lat_ref
    gps_ifd[2] = (lat_deg, lat_min, lat_sec)
    gps_ifd[3] = lon_ref
    gps_ifd[4] = (lon_deg, lon_min, lon_sec)
    exif[306] = "2026:11:30 11:30:00"

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def create_plain_image() -> bytes:
    img = Image.new("RGB", (224, 224), color=(30, 130, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

def test_1_full_analysis_orchestrator():
    print("--- TEST 1: Full Automatic Image Analysis Orchestration ---")
    img_bytes = create_geotagged_image(13.0827, 80.2707)
    
    # Run synchronously with the orchestrator components
    geotag = exif_service.extract_geotag(img_bytes)
    assert abs(geotag["latitude"] - 13.0827) < 0.01
    assert abs(geotag["longitude"] - 80.2707) < 0.01
    print(f" [PASS] 1.1 EXIF GPS Extracted: Lat={geotag['latitude']}°, Lon={geotag['longitude']}°")

    # CNN Inference
    comparison = ml_service.predict_with_comparison(img_bytes)
    primary = comparison["primary_prediction"]
    assert primary["predicted_class"] in ml_service.CLASSES
    assert 0.0 <= primary["confidence"] <= 1.0
    print(f" [PASS] 1.2 CNN Primary Prediction ({primary['architecture']}): {primary['predicted_class']} ({primary['confidence']*100:.1f}%)")

    # Historical retrieval
    history = historical_service.get_nearby_outbreaks_sync(13.0827, 80.2707, radius_km=50.0)
    assert len(history) > 0
    print(f" [PASS] 1.3 Historical Proximity: {len(history)} report(s) found. Nearest: {history[0]['disease_name']} ({history[0]['distance_km']} km)")

    # Weather suitability
    weather = weather_service.get_fallback_weather(13.0827, 80.2707)
    suitability = weather_service.assess_disease_suitability(primary["predicted_class"], weather)
    assert 0.0 <= suitability["suitability_score"] <= 1.0
    print(f" [PASS] 1.4 Weather Suitability ({suitability['disease_evaluated']}): Score={suitability['suitability_score']} ({suitability['suitability_level']})")

    # Multimodal Risk Formula: R = alpha * I_s + beta * H_s + gamma * W_s
    risk_calc = risk_service.calculate_multimodal_risk(
        disease_name=primary["predicted_class"],
        visual_confidence=primary["confidence"],
        weather_suitability=suitability,
        historical_records=history,
        alpha=0.50,
        beta=0.20,
        gamma=0.30
    )
    assert 0.0 <= risk_calc["risk_score"] <= 100.0
    assert risk_calc["risk_level"] in ["Low", "Moderate", "High", "Severe"]
    print(f" [PASS] 1.5 Multimodal Risk Formula: Score={risk_calc['risk_score']}/100, Level={risk_calc['risk_level']}")
    print(f"       Formula breakdown: I_s={risk_calc['component_scores']['image_evidence_score_Is']}, H_s={risk_calc['component_scores']['historical_evidence_score_Hs']}, W_s={risk_calc['component_scores']['weather_suitability_score_Ws']}")

    # RAG Knowledge Retrieval
    chunks = rag_service.retrieve_relevant_knowledge(primary["predicted_class"])
    assert len(chunks) > 0
    print(f" [PASS] 1.6 Qdrant/ICAR Knowledge: Retrieved {len(chunks)} citations. Top: '{chunks[0]['citation'][:60]}...'")

def test_2_missing_gps_exif_rejection():
    print("\n--- TEST 2: Missing GPS EXIF Rejection ---")
    plain_bytes = create_plain_image()
    try:
        exif_service.extract_geotag(plain_bytes)
        assert False, "Should have raised GPSMetadataMissingError"
    except GPSMetadataMissingError as e:
        expected = "GPS location metadata not found. Please upload an image containing embedded location information."
        assert str(e) == expected
        print(f" [PASS] 2. Exact required error verified: '{str(e)}'")

def test_3_zero_historical_outbreaks_scenario():
    print("\n--- TEST 3: Zero Historical Outbreaks (North Pole) ---")
    # Coordinates where no Indian rice outbreaks exist
    history = historical_service.get_nearby_outbreaks_sync(85.0, 0.0, radius_km=50.0)
    assert len(history) == 0
    summary = historical_service.format_historical_summary(history, radius_km=50.0)
    expected_msg = "No verified historical disease reports found for the selected geographical area."
    assert summary["message"] == expected_msg
    print(f" [PASS] 3.1 Exact zero-outbreaks message verified: '{summary['message']}'")

    # Risk calculation with zero historical evidence handles dynamic weight normalization
    weather = weather_service.get_fallback_weather(85.0, 0.0)
    suitability = weather_service.assess_disease_suitability("Rice Blast", weather)
    risk_calc = risk_service.calculate_multimodal_risk(
        disease_name="Rice Blast",
        visual_confidence=0.85,
        weather_suitability=suitability,
        historical_records=[],
        alpha=0.50,
        beta=0.20,
        gamma=0.30
    )
    assert risk_calc["evidence_availability"]["historical_records_available"] is False
    assert risk_calc["weights_effective"]["beta_effective"] == 0.0
    print(f" [PASS] 3.2 Dynamic Weight Normalization: alpha_eff={risk_calc['weights_effective']['alpha_effective']}, gamma_eff={risk_calc['weights_effective']['gamma_effective']} (Sum=1.0)")

def test_4_disease_specific_weather_suitability():
    print("\n--- TEST 4: Disease-Specific Weather Suitability ---")
    humid_warm_weather = {
        "temperature_celsius": 26.5,
        "relative_humidity_percent": 92.0,
        "precipitation_mm": 2.5,
        "wind_speed_kmh": 6.0,
        "source": "Test Meter"
    }

    blast_eval = weather_service.assess_disease_suitability("Rice Blast", humid_warm_weather)
    assert blast_eval["suitability_score"] >= 0.75
    assert blast_eval["suitability_level"] == "Critical / Highly Favorable"
    print(f" [PASS] 4.1 Rice Blast Suitability: {blast_eval['suitability_score']} ({blast_eval['suitability_level']})")

    healthy_eval = weather_service.assess_disease_suitability("Healthy", humid_warm_weather)
    assert healthy_eval["suitability_score"] <= 0.25
    print(f" [PASS] 4.2 Healthy Suitability: {healthy_eval['suitability_score']} ({healthy_eval['suitability_level']})")

def test_5_dual_cnn_model_comparison():
    print("\n--- TEST 5: Dual CNN Architecture Comparison (MobileNetV3 vs EfficientNet-B0) ---")
    dummy_frame = np.full((224, 224, 3), (35, 140, 45), dtype=np.uint8)
    res = ml_service.predict_with_comparison(dummy_frame)
    
    assert "primary_prediction" in res
    assert "comparison_prediction" in res
    assert "consensus" in res
    assert res["primary_prediction"]["architecture"] == "MobileNetV3"
    assert res["comparison_prediction"]["architecture"] == "EfficientNet-B0"
    assert len(res["primary_prediction"]["probabilities"]) == 4
    assert len(res["comparison_prediction"]["probabilities"]) == 4

    print(f" [PASS] 5. Dual Model Comparison: Primary={res['primary_prediction']['predicted_class']} ({res['primary_prediction']['confidence']*100:.1f}%), Comparison={res['comparison_prediction']['predicted_class']} ({res['comparison_prediction']['confidence']*100:.1f}%)")
    print(f"       Consensus Agree: {res['consensus']['agree']}, Gap: {res['consensus']['confidence_gap']}")

def test_6_api_endpoints_completeness():
    print("\n--- TEST 6: Modular API Endpoints Completeness ---")
    registered_paths = [r.path for r in router.routes]
    required_paths = [
        "/media/image",
        "/disease/predict",
        "/history/nearby",
        "/weather/location",
        "/rag/query",
        "/risk/assess",
        "/analysis/run"
    ]
    for p in required_paths:
        assert p in registered_paths, f"Missing required endpoint: {p}"
        print(f" [PASS] Endpoint registered: {p}")

def run_all_tests():
    print("==================================================================")
    print("RUNNING IEEE SPECIFICATION COMPREHENSIVE MULTIMODAL TEST SUITE")
    print("==================================================================")
    test_1_full_analysis_orchestrator()
    test_2_missing_gps_exif_rejection()
    test_3_zero_historical_outbreaks_scenario()
    test_4_disease_specific_weather_suitability()
    test_5_dual_cnn_model_comparison()
    test_6_api_endpoints_completeness()
    print("==================================================================")
    print("ALL 6 COMPREHENSIVE PIPELINE TESTS PASSED (100% SUCCESS)")
    print("==================================================================")

if __name__ == "__main__":
    run_all_tests()
