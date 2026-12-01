import pytest
import os
import sys
import io

# Ensure backend root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from fastapi.testclient import TestClient
import numpy as np

from app.main import app

client = TestClient(app)

def create_synthetic_leaf_image(width=224, height=224, color=(40, 160, 40)):
    """Creates a synthetic RGB leaf image for API testing."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()

def find_real_dataset_sample():
    """Finds a real test sample from the dataset if available."""
    dataset_dir = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG"
    if os.path.exists(dataset_dir):
        for root, dirs, files in os.walk(dataset_dir):
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg")):
                    with open(os.path.join(root, f), "rb") as fp:
                        return fp.read(), os.path.basename(root)
    return create_synthetic_leaf_image(), "Synthetic"

def test_training_status_endpoint():
    """Verify GET /api/training/status returns structured dataset metadata and metrics."""
    response = client.get("/api/training/status")
    assert response.status_code == 200
    data = response.json()
    
    assert "status" in data
    assert "dataset_image_count" in data
    assert data["dataset_image_count"] == 3829
    assert data["num_classes"] == 6
    assert "class_names" in data
    assert len(data["class_names"]) == 6
    assert "Bacterial Leaf Blight" in data["class_names"]
    assert "Healthy Rice Leaf" in data["class_names"]
    assert "artifacts" in data

def test_disease_prediction_endpoint():
    """Verify POST /api/predict/disease classifies input leaf image."""
    img_bytes, expected_folder = find_real_dataset_sample()
    
    response = client.post(
        "/api/predict/disease",
        files={"file": ("sample_leaf.jpg", img_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "predicted_disease" in data
    assert "confidence" in data
    assert "class_probabilities" in data
    assert "architecture_used" in data

    # Confidence must be a valid probability
    assert 0.0 <= data["confidence"] <= 1.0

    # Must contain all 6 target classes
    probs = data["class_probabilities"]
    assert len(probs) == 6
    assert "Bacterial Leaf Blight" in probs
    assert "Brown Spot" in probs
    assert "Healthy Rice Leaf" in probs
    assert "Leaf Blast" in probs
    assert "Leaf scald" in probs
    assert "Sheath Blight" in probs

    # Sum of probabilities must be ~1.0
    total_prob = sum(probs.values())
    assert 0.98 <= total_prob <= 1.02

def test_disease_predict_dual_model_comparison():
    """Verify POST /api/disease/predict returns consensus and comparison."""
    img_bytes, _ = find_real_dataset_sample()

    response = client.post(
        "/api/disease/predict",
        files={"file": ("sample_leaf.jpg", img_bytes, "image/jpeg")}
    )
    assert response.status_code == 200
    data = response.json()

    assert "predicted_class" in data
    assert "confidence" in data
    assert "class_probabilities" in data
    assert "model_comparison" in data

    comparison = data["model_comparison"]
    assert "primary_prediction" in comparison
    assert "comparison_prediction" in comparison
    assert "consensus" in comparison

def test_disease_prediction_invalid_empty_file():
    """Verify empty image submission returns 400 Bad Request."""
    response = client.post(
        "/api/predict/disease",
        files={"file": ("empty.jpg", b"", "image/jpeg")}
    )
    assert response.status_code == 400
