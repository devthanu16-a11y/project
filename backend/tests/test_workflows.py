import io
import os
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.exif_service import exif_service, GPSMetadataMissingError, InvalidGPSCoordinatesError
from app.services.ml_service import ml_service
from app.services.video_service import video_service
from app.services.firebase_service import firebase_service
from app.api.endpoints import upload_geotagged_image
from fastapi import UploadFile, HTTPException
import asyncio

def create_image_without_gps() -> bytes:
    img = Image.new("RGB", (100, 100), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

def create_geotagged_image(lat: float = 13.0827, lon: float = 80.2707) -> bytes:
    img = Image.new("RGB", (100, 100), color=(40, 160, 40))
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
    exif[306] = "2026:11:30 08:30:00"

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def create_png_image() -> bytes:
    img = Image.new("RGB", (100, 100), color=(50, 150, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def create_image_with_invalid_coords() -> bytes:
    # Latitude 120.5 (exceeds max 90.0)
    img = Image.new("RGB", (100, 100), color=(60, 120, 60))
    exif = img.getexif()
    gps_ifd = exif.get_ifd(34853)
    gps_ifd[1] = "N"
    gps_ifd[2] = (120, 30, 0)
    gps_ifd[3] = "E"
    gps_ifd[4] = (80, 16, 0)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()

def test_1_jpeg_with_valid_gps_exif():
    geotagged_bytes = create_geotagged_image(13.0827, 80.2707)
    res = exif_service.extract_geotag(geotagged_bytes)
    assert abs(res["latitude"] - 13.0827) < 0.01
    assert abs(res["longitude"] - 80.2707) < 0.01
    assert res["capture_datetime"] == "2026-11-30T08:30:00"
    print(f"[PASS] 1. JPEG with valid GPS EXIF: Lat={res['latitude']}°, Lon={res['longitude']}°, Timestamp={res['capture_datetime']}")

def test_2_jpeg_without_gps_exif():
    raw_img = create_image_without_gps()
    try:
        exif_service.extract_geotag(raw_img)
        assert False, "Should have raised GPSMetadataMissingError"
    except GPSMetadataMissingError as e:
        expected = "GPS location metadata not found. Please upload an image containing embedded location information."
        assert str(e) == expected
        print(f"[PASS] 2. JPEG without GPS EXIF rejected with exact message: '{str(e)}'")

def test_3_png_image_format_rejection():
    # PNG is now supported if it has GPS metadata, while PNG without GPS triggers missing GPS error
    img = Image.new("RGB", (100, 100), color=(50, 150, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    try:
        exif_service.extract_geotag(buf.getvalue(), filename="leaf.png", content_type="image/png")
        assert False, "Should raise GPSMetadataMissingError for PNG without GPS"
    except GPSMetadataMissingError as e:
        assert "GPS location metadata not found" in str(e)
        print(f"[PASS] 3. PNG without GPS metadata correctly verified: '{str(e)}'")

def test_4_jpeg_with_invalid_gps_coordinates():
    invalid_bytes = create_image_with_invalid_coords()
    try:
        exif_service.extract_geotag(invalid_bytes)
        assert False, "Should have raised InvalidGPSCoordinatesError"
    except InvalidGPSCoordinatesError as e:
        assert "Latitude must be between -90 and 90" in str(e)
        print(f"[PASS] 4. JPEG with invalid GPS coordinates rejected: '{str(e)}'")

def test_video_and_persistence():
    video_service.validate_video_file("field.mp4", 1024 * 1024)
    frame = np.full((224, 224, 3), (35, 140, 45), dtype=np.uint8)
    prediction = ml_service.predict(frame)
    assert prediction.predicted_class in ml_service.CLASSES
    
    test_record = {
        "id": "test-gps-validation-rec",
        "media_type": "image",
        "latitude": 13.0827,
        "longitude": 80.2707,
        "crop_type": "Rice",
        "disease_prediction": {"predicted_class": "Rice Blast", "confidence": 0.88}
    }
    res = firebase_service.save_analysis_record(test_record)
    assert res["status"] in ["stored_in_firestore", "stored_locally"]
    print(f"[PASS] 5. Auxiliary checks passed: ML Prediction = {prediction.predicted_class}, Record Persistence = {res['status']}")

def run_all_tests():
    print("==================================================")
    print("RUNNING GPS METADATA VALIDATION TEST SUITE")
    print("==================================================")
    test_1_jpeg_with_valid_gps_exif()
    test_2_jpeg_without_gps_exif()
    test_3_png_image_format_rejection()
    test_4_jpeg_with_invalid_gps_coordinates()
    test_video_and_persistence()
    print("==================================================")
    print("ALL 5 TESTS PASSED (100%)")
    print("==================================================")

if __name__ == "__main__":
    run_all_tests()
