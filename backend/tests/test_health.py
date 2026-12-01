from fastapi.testclient import TestClient
from app.main import app
from app.core.config import settings
from app.services.gps_service import gps_service

client = TestClient(app)

def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "project" in data
    assert data["version"] == settings.VERSION

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "services" in data
    assert "ml_engine" in data["services"]
    assert "qdrant" in data["services"]
    assert "cloudinary" in data["services"]
    assert "firebase" in data["services"]
    assert "weather_api" in data["services"]

def test_disease_classes():
    response = client.get("/api/classes")
    assert response.status_code == 200
    data = response.json()
    assert "Healthy" in data["classes"]
    assert "Rice Blast" in data["classes"]
    assert "Bacterial Leaf Blight" in data["classes"]
    assert "Brown Spot" in data["classes"]

def test_gps_service():
    chennai_lat, chennai_lon = 13.0827, 80.2707
    bangalore_lat, bangalore_lon = 12.9716, 77.5946
    dist = gps_service.calculate_distance_km(chennai_lat, chennai_lon, bangalore_lat, bangalore_lon)
    assert 280 <= dist <= 350
    assert gps_service.validate_coordinates(13.0827, 80.2707) is True
    assert gps_service.validate_coordinates(95.0, 80.0) is False
