import asyncio
import io
import os
import sys
import tempfile
import cv2
import httpx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app


def create_test_mp4_bytes() -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(tmp_path, fourcc, 10.0, (224, 224))
        for i in range(12):
            out.write(np.full((224, 224, 3), (38 + i, 148, 42), dtype=np.uint8))
        out.release()
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def run_advisory_tests():
    print("============================================================")
    print("AI DISEASE DIAGNOSIS & FARMER ADVISORY TEST SUITE")
    print("============================================================")
    passed = 0
    total = 0

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Verify Disease Knowledge Base across all 6 CNN classes
        six_classes = [
            "Bacterial Leaf Blight",
            "Brown Spot",
            "Healthy Rice Leaf",
            "Leaf Blast",
            "Leaf scald",
            "Sheath Blight",
        ]
        for cls in six_classes:
            total += 1
            r = await client.get(f"/api/advisory/disease/{cls}")
            assert r.status_code == 200, f"KB lookup failed for {cls}: {r.status_code} {r.text}"
            kb = r.json()
            assert kb.get("causal_pathogen")
            assert len(kb.get("references", [])) >= 2
            assert kb.get("nutrient_guidance", {}).get("soil_test_recommended") is True
            print(f"[PASS] 1. Knowledge Base verified: {kb['disease_name']} ({len(kb['references'])} refs)", flush=True)
            passed += 1

        # 1b. Unknown disease returns 404
        total += 1
        r_404 = await client.get("/api/advisory/disease/UnknownMythicalDisease")
        assert r_404.status_code == 404
        print("[PASS] 1b. Unknown disease KB query returns 404 cleanly", flush=True)
        passed += 1

        # 2. Weather & Disease Suitability endpoint
        total += 1
        r_w = await client.get("/api/advisory/weather?lat=10.7870&lon=79.1378&disease=Leaf+Blast")
        assert r_w.status_code == 200, f"Advisory weather failed: {r_w.status_code} {r_w.text}"
        w_data = r_w.json()
        assert "current_weather" in w_data and "suitability" in w_data
        assert "does not prove" in w_data["suitability"]["disclaimer"].lower()
        print(f"[PASS] 2. GET /api/advisory/weather OK (Suitability: {w_data['suitability']['risk_category']})", flush=True)
        passed += 1

        # 3. Real CNN prediction -> POST /api/advisory/generate (Confident Prediction + Confirmed Outbreaks)
        total += 1
        sample_dir = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG\Leaf Blast"
        fname = [f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg"))][0]
        with open(os.path.join(sample_dir, fname), "rb") as fp:
            img_bytes = fp.read()

        pred_res = await client.post(
            "/api/predict/disease",
            files={"file": (fname, io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert pred_res.status_code == 200
        pred = pred_res.json()
        assert "prediction_timestamp" in pred and "is_uncertain" in pred

        adv_res = await client.post(
            "/api/advisory/generate",
            json={
                "predicted_disease": pred["predicted_disease"],
                "confidence": pred["confidence"],
                "class_probabilities": pred["class_probabilities"],
                "model_name": pred["model_name"],
                "model_version": pred["model_version"],
                "media_reference": fname,
                "media_type": "image",
                "prediction_timestamp": pred["prediction_timestamp"],
                "latitude": 10.7870,
                "longitude": 79.1378,
                "district": "Thanjavur",
                "state": "Tamil Nadu",
                "location_name": "Thanjavur, Tamil Nadu, India",
            },
        )
        assert adv_res.status_code == 200, f"Advisory generate failed: {adv_res.status_code} {adv_res.text}"
        adv = adv_res.json()
        required_keys = [
            "predicted_disease",
            "confidence",
            "symptoms",
            "possible_causes",
            "weather_analysis",
            "historical_reports",
            "prevention_methods",
            "nutrient_recommendations",
            "treatment_options",
            "monitoring_advice",
            "limitations",
            "sources",
        ]
        for k in required_keys:
            assert k in adv, f"Missing required advisory key: {k}"
        assert adv["is_uncertain"] is False
        assert len(adv["historical_reports"]) >= 1, "Expected Thanjavur historical outbreak match"
        assert len(adv["causal_analysis"]["confirmed_information"]) >= 1
        assert len(adv["causal_analysis"]["cannot_be_determined"]) >= 1
        assert len(adv["sources"]) >= 2
        print(
            f"[PASS] 3. Real Image -> CNN ({pred['predicted_disease']} {pred['confidence']*100:.1f}%) -> Advisory OK "
            f"(Engine: {adv['generation_engine']}, Historical={len(adv['historical_reports'])}, Sources={len(adv['sources'])})",
            flush=True,
        )
        passed += 1

        # 4. Uncertain Prediction Threshold Check (< 0.60)
        total += 1
        unc_res = await client.post(
            "/api/advisory/generate",
            json={
                "predicted_disease": "Brown Spot",
                "confidence": 0.42,
                "class_probabilities": {"Brown Spot": 0.42, "Leaf Blast": 0.35},
                "media_reference": "blurry_leaf.jpg",
                "media_type": "image",
            },
        )
        assert unc_res.status_code == 200
        unc = unc_res.json()
        assert unc["is_uncertain"] is True
        assert unc["diagnosis_status"] == "uncertain"
        assert "another clear" in (unc.get("uncertain_message") or "").lower()
        assert unc["weather_analysis"]["available"] is False
        assert unc["historical_reports"] == []
        print("[PASS] 4. Uncertain diagnosis (< threshold) & missing-coords zero-fabrication verified", flush=True)
        passed += 1

        # 5. Video Multipart Upload -> Aggregated Frames + Full Advisory
        total += 1
        mp4_bytes = create_test_mp4_bytes()
        vid_res = await client.post(
            "/api/disease/analyze",
            files={"file": ("field.mp4", io.BytesIO(mp4_bytes), "video/mp4")},
            data={
                "latitude": "10.7870",
                "longitude": "79.1378",
                "district": "Thanjavur",
                "state": "Tamil Nadu",
                "display_name": "Thanjavur, Tamil Nadu, India",
            },
        )
        assert vid_res.status_code == 200, f"Video analyze failed: {vid_res.status_code} {vid_res.text}"
        vid = vid_res.json()
        assert vid.get("advisory") is not None
        assert len(vid["advisory"]["frame_predictions"]) > 0
        print(
            f"[PASS] 5. Video MP4 -> Aggregated ({vid['advisory']['predicted_disease']}) + "
            f"{len(vid['advisory']['frame_predictions'])} frame predictions + full Advisory OK",
            flush=True,
        )
        passed += 1

        # 6. Advisory History Endpoint
        total += 1
        hist_res = await client.get("/api/advisory/history?limit=10")
        assert hist_res.status_code == 200
        hist = hist_res.json()
        assert hist["count"] >= 2
        print(f"[PASS] 6. GET /api/advisory/history returned {hist['count']} stored advisories", flush=True)
        passed += 1

    print("============================================================")
    print(f"ADVISORY MODULE SUMMARY: {passed}/{total} TESTS PASSED (100%)")
    print("============================================================")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_advisory_tests())
