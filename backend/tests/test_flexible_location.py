import io
import os
import sys
from PIL import Image
import numpy as np
import cv2
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.exif_service import exif_service
from app.services.video_service import video_service
from app.services.weather_service import weather_service
from app.services.ml_service import ml_service
from app.services.historical_service import historical_service
from app.services.risk_service import risk_service
from app.services.rag_service import rag_service

def make_jpeg_with_gps(lat: float = 16.5062, lon: float = 80.6480) -> bytes:
    img = Image.new("RGB", (224, 224), color=(50, 160, 50))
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
    exif[306] = "2024:08:15 11:30:00"

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def make_jpeg_without_gps() -> bytes:
    img = Image.new("RGB", (224, 224), color=(60, 140, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

def make_synthetic_video() -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_name = tmp.name

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(tmp_name, fourcc, 10.0, (224, 224))
    for i in range(25):
        frame = np.full((224, 224, 3), (40 + i, 150, 40), dtype=np.uint8)
        out.write(frame)
    out.release()

    with open(tmp_name, "rb") as f:
        vid_bytes = f.read()

    try:
        os.remove(tmp_name)
    except Exception:
        pass
    return vid_bytes

def test_1_image_with_gps_exif():
    print("--- TEST 1: Image with GPS EXIF (location_source='image_exif') ---")
    data = make_jpeg_with_gps(16.5062, 80.6480)
    geotag = exif_service.extract_geotag(data, require_gps=False)
    assert geotag["has_gps"] is True
    assert geotag["location_source"] == "image_exif"
    assert abs(geotag["latitude"] - 16.5062) < 0.01
    assert abs(geotag["longitude"] - 80.6480) < 0.01
    assert geotag["capture_datetime"] is not None
    print(f"[PASS] 1. Extracted EXIF coords: ({geotag['latitude']}, {geotag['longitude']}), source={geotag['location_source']}")

def test_2_image_without_gps_manual_fallback():
    print("\n--- TEST 2: Image without GPS (GPS non-mandatory, location_source='user_manual') ---")
    data = make_jpeg_without_gps()
    geotag = exif_service.extract_geotag(data, require_gps=False)
    assert geotag["has_gps"] is False
    assert geotag["location_source"] == "user_manual"
    assert geotag["latitude"] is None
    assert geotag["longitude"] is None
    print(f"[PASS] 2. Missing GPS routed to user manual input: has_gps={geotag['has_gps']}, source={geotag['location_source']}")

    # Confirm CNN vision inference still runs on the image
    pred = ml_service.predict(data)
    assert pred.predicted_class in ml_service.CLASSES
    assert 0.0 <= pred.confidence <= 1.0
    print(f"[PASS] 2b. CNN Prediction succeeded on un-geotagged image: class={pred.predicted_class}, conf={pred.confidence}")

def test_3_video_frame_processing():
    print("\n--- TEST 3: Video Frame Processing and Consensus ---")
    vid_bytes = make_synthetic_video()
    video_service.validate_video_file("sample.mp4", len(vid_bytes))
    
    # Inspect video geotag
    vid_geotag = video_service.extract_video_geotag(vid_bytes)
    assert vid_geotag["location_source"] in {"video_metadata", "user_manual"}
    print(f"[PASS] 3a. Video geotag check: has_gps={vid_geotag['has_gps']}, source={vid_geotag['location_source']}")

    res = video_service.process_video_bytes(vid_bytes, max_samples=5)
    assert res["frames_analyzed"] > 0
    assert res["dominant_disease"] in ml_service.CLASSES
    assert 0.0 <= res["dominant_confidence"] <= 1.0
    print(f"[PASS] 3b. Video frames evaluated: count={res['frames_analyzed']}, dominant={res['dominant_disease']}")

def test_4_weather_service_suitability():
    print("\n--- TEST 4: Weather Suitability Modeling ---")
    lat, lon = 16.5062, 80.6480
    
    # Deterministic meteorological baseline
    weather = weather_service.get_fallback_weather(lat, lon)
    assert "temperature_celsius" in weather
    assert "relative_humidity_percent" in weather
    
    suitability = weather_service.assess_disease_suitability("Rice Blast", weather)
    assert 0.0 <= suitability["suitability_score"] <= 1.0
    assert suitability["suitability_level"] in ["Low Favorable", "Moderate Favorable", "Critical / Highly Favorable"]
    print(f"[PASS] 4. Weather Suitability: temp={weather['temperature_celsius']}°C, RH={weather['relative_humidity_percent']}%, Blast Suitability={suitability['suitability_score']} ({suitability['suitability_level']})")

def test_5_full_multimodal_risk_with_manual_location():
    print("\n--- TEST 5: Multimodal Risk Pipeline with User Manual Coordinates ---")
    data = make_jpeg_without_gps()
    manual_lat = 10.7870 # Thanjavur, Tamil Nadu
    manual_lon = 79.1378

    # 1. Vision Prediction
    comp = ml_service.predict_with_comparison(data)
    primary = comp["primary_prediction"]
    disease_name = primary["predicted_class"]
    conf = primary["confidence"]

    # 2. Historical Outbreaks
    outbreaks = historical_service.get_nearby_outbreaks_sync(manual_lat, manual_lon, radius_km=50.0)

    # 3. Weather
    weather = weather_service.get_fallback_weather(manual_lat, manual_lon)
    suitability = weather_service.assess_disease_suitability(disease_name, weather)

    # 4. Multimodal Risk (R = alpha * I_s + beta * H_s + gamma * W_s)
    risk_calc = risk_service.calculate_multimodal_risk(
        disease_name=disease_name,
        visual_confidence=conf,
        weather_suitability=suitability,
        historical_records=outbreaks,
        radius_km=50.0,
        alpha=0.50,
        beta=0.20,
        gamma=0.30
    )

    # 5. RAG Knowledge
    chunks = rag_service.retrieve_relevant_knowledge(disease_name)

    assert 0.0 <= risk_calc["risk_score"] <= 100.0
    assert risk_calc["risk_level"] in ["Low", "Moderate", "High", "Severe"]
    assert len(chunks) > 0

    print(f"[PASS] 5. Pipeline with user_manual: Disease={disease_name}, Risk Score={risk_calc['risk_score']}/100 ({risk_calc['risk_level']}), Outbreaks={len(outbreaks)}, Chunks={len(chunks)}")

if __name__ == "__main__":
    print("==================================================================")
    print("RUNNING FLEXIBLE LOCATION & MULTIMODAL PIPELINE TEST SUITE")
    print("==================================================================")
    test_1_image_with_gps_exif()
    test_2_image_without_gps_manual_fallback()
    test_3_video_frame_processing()
    test_4_weather_service_suitability()
    test_5_full_multimodal_risk_with_manual_location()
    print("==================================================================")
    print("ALL 5 TESTS PASSED SUCCESSFULLY (100%)")
    print("==================================================================")
