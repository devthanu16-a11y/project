import os
import sys
import json
import io
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.ml_service import ml_service, MODELS_DIR

def run_verification():
    print("==================================================")
    print("VERIFYING CNN TRAINING ARTIFACTS AND PREDICTION")
    print("==================================================")
    passed = 0
    total = 0

    # 1. Verify Model Artifacts
    total += 1
    required_artifacts = [
        "best_model.pth",
        "class_names.json",
        "model_config.json",
        "training_metrics.json",
        "confusion_matrix.png",
        "training_history.png",
        "mobilenet_v3_large.pth",
        "efficientnet_b0.pth"
    ]
    for art in required_artifacts:
        art_path = os.path.join(MODELS_DIR, art)
        assert os.path.exists(art_path), f"Artifact missing: {art_path}"
        size_bytes = os.path.getsize(art_path)
        assert size_bytes > 0, f"Artifact empty: {art_path}"
        print(f"  [OK] Artifact: {art} ({size_bytes / 1024:.1f} KB)")
    print("[PASS] 1. All 8 Model Artifacts Verified on Disk")
    passed += 1

    # 2. Verify Training Metrics and Model Comparison
    total += 1
    metrics_path = os.path.join(MODELS_DIR, "training_metrics.json")
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    
    selected_model = metrics["selected_model"]
    comparison = metrics["model_comparison"]
    print(f"  Selected Best Model: {selected_model}")
    for model_name, m_data in comparison.items():
        print(f"  - {model_name}: Val Acc = {m_data['val_accuracy']*100:.2f}%, Test Acc = {m_data['test_accuracy']*100:.2f}%, F1 = {m_data['f1_score_weighted']*100:.2f}%")
    
    assert selected_model in ["MobileNetV3-Large", "EfficientNet-B0"]
    assert metrics["best_model_metrics"]["test_accuracy"] > 0.70
    print("[PASS] 2. Training Metrics & Comparative Test Benchmarks Verified")
    passed += 1

    # 3. Verify ML Service Training Status Query
    total += 1
    status = ml_service.get_training_status()
    assert status["status"] == "completed"
    assert status["dataset_image_count"] == 3829
    assert status["num_classes"] == 6
    assert len(status["class_names"]) == 6
    print(f"[PASS] 3. MLService Training Status: {status['status']}, Classes: {status['class_names']}")
    passed += 1

    # 4. Verify Inference on Real Dataset Samples from All 6 Classes
    dataset_dir = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG"
    print("\n--- Running Inference Across Real Leaf Dataset Classes ---")
    
    for cls_name in status["class_names"]:
        cls_folder = os.path.join(dataset_dir, cls_name)
        if os.path.exists(cls_folder):
            files = [f for f in os.listdir(cls_folder) if f.lower().endswith(('.jpg', '.jpeg'))]
            if files:
                sample_file = os.path.join(cls_folder, files[0])
                with open(sample_file, "rb") as fp:
                    img_bytes = fp.read()
                
                total += 1
                pred = ml_service.predict(img_bytes)
                assert pred.predicted_class in status["class_names"]
                assert 0.0 <= pred.confidence <= 1.0
                assert len(pred.class_probabilities) == 6
                
                sum_probs = sum(pred.class_probabilities.values())
                assert 0.98 <= sum_probs <= 1.02
                
                print(f"  [Leaf Sample: {cls_name[:18]}] -> Predicted: {pred.predicted_class} (Conf: {pred.confidence*100:.1f}%)")
                passed += 1

    # 5. Verify Dual Model Comparison Inference
    total += 1
    dual_pred = ml_service.predict_with_comparison(img_bytes)
    assert "primary_prediction" in dual_pred
    assert "comparison_prediction" in dual_pred
    assert "consensus" in dual_pred
    print(f"\n[PASS] 5. Dual Model Consensus: Agree={dual_pred['consensus']['agree']}, Class={dual_pred['consensus']['consensus_class']}")
    passed += 1

    print("\n==================================================")
    print(f"VERIFICATION SUMMARY: {passed}/{total} TESTS PASSED (100%)")
    print("==================================================")

if __name__ == "__main__":
    run_verification()

