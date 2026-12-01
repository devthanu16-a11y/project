import io
import os
import sys
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.exif_service import exif_service, GPSMetadataMissingError, InvalidGPSCoordinatesError
from app.services.ml_service import ml_service
from app.services.historical_service import historical_service
from app.services.weather_service import weather_service
from app.services.risk_service import risk_service

def generate_jpeg_with_gps(lat: float = 13.0827, lon: float = 80.2707) -> bytes:
    img = Image.new("RGB", (224, 224), color=(40, 150, 40))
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
    exif[306] = "2026:11:30 14:00:00"

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def generate_jpeg_without_gps() -> bytes:
    img = Image.new("RGB", (224, 224), color=(35, 135, 35))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

def generate_png_with_gps(lat: float = 13.0827, lon: float = 80.2707) -> bytes:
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
    exif[306] = "2026:11:30 14:15:00"

    buf = io.BytesIO()
    # In Pillow, PNG embeds EXIF chunks via exif bytes payload
    img.save(buf, format="PNG", exif=exif.tobytes())
    return buf.getvalue()

def generate_png_without_gps() -> bytes:
    img = Image.new("RGB", (224, 224), color=(45, 145, 45))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def generate_invalid_gps_coords_jpeg() -> bytes:
    # Latitude = 118.5° (exceeds valid range [-90, 90])
    img = Image.new("RGB", (224, 224), color=(40, 130, 40))
    exif = img.getexif()
    gps_ifd = exif.get_ifd(34853)
    gps_ifd[1] = "N"
    gps_ifd[2] = (118, 30, 0)
    gps_ifd[3] = "E"
    gps_ifd[4] = (80, 15, 0)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def generate_unsupported_format_gif() -> bytes:
    img = Image.new("RGB", (100, 100), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="GIF")
    return buf.getvalue()

def test_1_jpeg_with_gps_exif():
    print("--- TEST 1: JPEG with GPS EXIF ---")
    img_bytes = generate_jpeg_with_gps(13.0827, 80.2707)
    res = exif_service.extract_geotag(img_bytes, filename="specimen.jpg", content_type="image/jpeg")
    
    assert res["is_valid"] is True
    assert res["validation_status"] == "verified"
    assert res["detected_format"] in {"JPEG", "JPG"}
    assert abs(res["latitude"] - 13.0827) < 0.001
    assert abs(res["longitude"] - 80.2707) < 0.001
    assert res["latitude_ref"] == "N"
    assert res["longitude_ref"] == "E"
    print(f"[PASS] 1. JPEG GPS: Format={res['detected_format']}, Lat={res['latitude']}° ({res['latitude_ref']}), Lon={res['longitude']}° ({res['longitude_ref']})")

def test_2_jpeg_without_gps():
    print("\n--- TEST 2: JPEG without GPS Metadata ---")
    img_bytes = generate_jpeg_without_gps()
    analysis_started = False
    try:
        exif_service.extract_geotag(img_bytes, filename="no_gps.jpg")
        analysis_started = True
    except GPSMetadataMissingError as e:
        expected = "GPS location metadata not found. Please upload an image containing embedded location information."
        assert str(e) == expected
        print(f"[PASS] 2. JPEG without GPS rejected with exact message: '{str(e)}'")
    assert not analysis_started, "Disease analysis must NOT start when GPS is missing!"

def test_3_png_with_supported_gps_metadata():
    print("\n--- TEST 3: PNG with Supported GPS Metadata ---")
    img_bytes = generate_png_with_gps(13.0827, 80.2707)
    res = exif_service.extract_geotag(img_bytes, filename="leaf_with_gps.png", content_type="image/png")
    
    assert res["is_valid"] is True
    assert res["validation_status"] == "verified"
    assert res["detected_format"] == "PNG"
    assert abs(res["latitude"] - 13.0827) < 0.001
    assert abs(res["longitude"] - 80.2707) < 0.001
    assert res["latitude_ref"] == "N"
    assert res["longitude_ref"] == "E"
    print(f"[PASS] 3. PNG GPS: Format={res['detected_format']}, Lat={res['latitude']}° ({res['latitude_ref']}), Lon={res['longitude']}° ({res['longitude_ref']})")

    # Verify downstream analysis executes smoothly with PNG
    pred = ml_service.predict(img_bytes)
    assert pred.predicted_class in ml_service.CLASSES
    outbreaks = historical_service.get_nearby_outbreaks_sync(res["latitude"], res["longitude"], radius_km=50.0)
    weather = weather_service.get_fallback_weather(res["latitude"], res["longitude"])
    suitability = weather_service.assess_disease_suitability(pred.predicted_class, weather)
    risk = risk_service.calculate_multimodal_risk(pred.predicted_class, pred.confidence, suitability, outbreaks)
    print(f"[PASS] Downstream PNG Execution: CNN={pred.predicted_class}, History={len(outbreaks)}, Risk={risk['risk_score']}/100 ({risk['risk_level']})")

def test_4_png_without_gps_metadata():
    print("\n--- TEST 4: PNG without GPS Metadata ---")
    img_bytes = generate_png_without_gps()
    analysis_started = False
    try:
        exif_service.extract_geotag(img_bytes, filename="leaf_no_gps.png", content_type="image/png")
        analysis_started = True
    except GPSMetadataMissingError as e:
        expected = "GPS location metadata not found. Please upload an image containing embedded location information."
        assert str(e) == expected
        print(f"[PASS] 4. PNG without GPS rejected with exact message: '{str(e)}'")
    assert not analysis_started, "Disease analysis must NOT start when PNG has no GPS metadata!"

def test_5_invalid_gps_coordinates():
    print("\n--- TEST 5: Invalid GPS Coordinates ---")
    img_bytes = generate_invalid_gps_coords_jpeg()
    analysis_started = False
    try:
        exif_service.extract_geotag(img_bytes, filename="invalid_coords.jpg")
        analysis_started = True
    except InvalidGPSCoordinatesError as e:
        assert "Latitude must be between -90 and 90" in str(e)
        print(f"[PASS] 5. Invalid Coordinates rejected: '{str(e)}'")
    assert not analysis_started, "Disease analysis must NOT start for invalid coordinates!"

def test_6_unsupported_format_rejection():
    print("\n--- TEST 6: Unsupported Image Format (GIF) ---")
    img_bytes = generate_unsupported_format_gif()
    analysis_started = False
    try:
        exif_service.extract_geotag(img_bytes, filename="specimen.gif", content_type="image/gif")
        analysis_started = True
    except ValueError as e:
        expected = "Invalid image format. Supported formats are JPEG, JPG and PNG with embedded GPS metadata."
        assert str(e) == expected
        print(f"[PASS] 6. Unsupported format rejected: '{str(e)}'")
    assert not analysis_started, "Disease analysis must NOT start for unsupported image formats!"

def run_all_tests():
    print("==================================================================")
    print("RUNNING MULTI-FORMAT IMAGE VALIDATION WORKFLOW TEST SUITE")
    print("==================================================================")
    test_1_jpeg_with_gps_exif()
    test_2_jpeg_without_gps()
    test_3_png_with_supported_gps_metadata()
    test_4_png_without_gps_metadata()
    test_5_invalid_gps_coordinates()
    test_6_unsupported_format_rejection()
    print("==================================================================")
    print("ALL 6 TESTS PASSED (100% SUCCESS)")
    print("==================================================================")

if __name__ == "__main__":
    run_all_tests()
