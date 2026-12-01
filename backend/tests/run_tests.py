import sys
import os

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.config import settings
from app.services.ml_service import ml_service
from app.services.gps_service import gps_service
from app.services.rag_service import rag_service
from app.services.cloudinary_service import cloudinary_service
from app.services.firebase_service import firebase_service
from app.api.endpoints import health_check, get_disease_classes

def run_all_tests():
    print("==================================================")
    print("RUNNING FOUNDATIONAL BACKEND VERIFICATION TESTS")
    print("==================================================")
    passed = 0
    total = 0

    # Test 1: Configuration & Disease Classes
    total += 1
    classes = settings.DISEASE_CLASSES
    expected_classes = ["Healthy", "Rice Blast", "Bacterial Leaf Blight", "Brown Spot"]
    assert classes == expected_classes, f"Classes mismatch: {classes} != {expected_classes}"
    print(f"[PASS] 1. Configured Disease Classes: {classes}")
    passed += 1

    # Test 2: GPS Service & Haversine Distance Calculation
    total += 1
    chennai_lat, chennai_lon = 13.0827, 80.2707
    bangalore_lat, bangalore_lon = 12.9716, 77.5946
    distance = gps_service.calculate_distance_km(chennai_lat, chennai_lon, bangalore_lat, bangalore_lon)
    assert 285.0 <= distance <= 295.0, f"Unexpected distance: {distance}"
    assert gps_service.validate_coordinates(13.0827, 80.2707) is True
    assert gps_service.validate_coordinates(95.0, 80.0) is False
    print(f"[PASS] 2. GPS Spatial Distance (Chennai-Bangalore): {distance} km (Verified)")
    passed += 1

    # Test 3: Health Check Endpoint Subsystems
    total += 1
    health = health_check()
    assert health.status == "ok"
    assert "ready" in health.services["ml_engine"]
    assert health.services["cloudinary"] == "configured"
    assert "configured" in health.services["firebase"]
    assert health.services["qdrant"] == "configured"
    assert health.services["gemini"] == "configured"
    print(f"[PASS] 3. Subsystem Health Diagnostics: {health.services}")
    passed += 1

    # Test 4: Disease Classes Endpoint
    total += 1
    class_res = get_disease_classes()
    assert class_res["count"] == 4
    assert class_res["target_crop"] == "Rice"
    print(f"[PASS] 4. Disease Classes Endpoint Response: {class_res}")
    passed += 1

    print("==================================================")
    print(f"TEST SUMMARY: {passed}/{total} TESTS PASSED SUCCESSFULLY (100%)")
    print("==================================================")

if __name__ == "__main__":
    run_all_tests()
