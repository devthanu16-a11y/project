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
        for i in range(15):
            frame = np.full((224, 224, 3), (35 + i, 145, 45), dtype=np.uint8)
            out.write(frame)
        out.release()
        with open(tmp_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def run_api_integration_tests():
    print("============================================================")
    print("FASTAPI CORS, IMAGE & VIDEO INTEGRATION TEST SUITE")
    print("============================================================")
    passed = 0
    total = 0

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Health Endpoint
        total += 1
        res = await client.get("/api/health", headers={"Origin": "http://localhost:3000"})
        assert res.status_code == 200, f"Health failed: {res.status_code} {res.text}"
        assert res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        data = res.json()
        assert data["status"] == "ok"
        print(f"[PASS] 1. Health Endpoint OK + CORS header present ({data['services']['ml_engine']})", flush=True)
        passed += 1

        # 2. CORS Preflight (OPTIONS) from localhost:3000 and 127.0.0.1:3000
        for origin in ["http://localhost:3000", "http://127.0.0.1:3000"]:
            for path in ["/api/predict/disease", "/api/disease/analyze"]:
                total += 1
                pre = await client.options(
                    path,
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type",
                    },
                )
                assert pre.status_code == 200, f"CORS preflight failed for {origin} {path}: {pre.status_code}"
                assert pre.headers.get("access-control-allow-origin") == origin
                allow_methods = pre.headers.get("access-control-allow-methods", "")
                assert "POST" in allow_methods and "OPTIONS" in allow_methods
                print(f"[PASS] 2. CORS Preflight OK: {origin} -> {path} ({allow_methods})", flush=True)
                passed += 1

        # 3a. Image Prediction Upload (POST /api/predict/disease) with real dataset JPEG
        total += 1
        sample_img_path = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG\Leaf Blast"
        img_files = [f for f in os.listdir(sample_img_path) if f.lower().endswith((".jpg", ".jpeg"))]
        assert img_files, "No dataset sample images found"
        with open(os.path.join(sample_img_path, img_files[0]), "rb") as fp:
            img_bytes = fp.read()

        pred_res = await client.post(
            "/api/predict/disease",
            headers={"Origin": "http://localhost:3000"},
            files={"file": (img_files[0], io.BytesIO(img_bytes), "image/jpeg")},
        )
        assert pred_res.status_code == 200, f"Predict disease failed: {pred_res.status_code} {pred_res.text}"
        assert pred_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        pred_json = pred_res.json()
        assert "predicted_disease" in pred_json
        assert len(pred_json["class_probabilities"]) == 6
        print(f"[PASS] 3a. POST /api/predict/disease OK: {pred_json['predicted_disease']} ({pred_json['confidence']*100:.1f}%)", flush=True)
        passed += 1

        # 3b. Invalid image upload returns clean 400 JSON + CORS header
        total += 1
        bad_img_res = await client.post(
            "/api/predict/disease",
            headers={"Origin": "http://localhost:3000"},
            files={"file": ("not_an_image.txt", io.BytesIO(b"not valid image data"), "text/plain")},
        )
        assert bad_img_res.status_code == 400, f"Expected 400 for invalid image, got {bad_img_res.status_code}"
        assert bad_img_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert "detail" in bad_img_res.json()
        print(f"[PASS] 3b. Invalid image rejected cleanly (400): {bad_img_res.json()['detail']}", flush=True)
        passed += 1

        # 4a. Video Multipart Upload (POST /api/disease/analyze) without coordinates
        total += 1
        mp4_bytes = create_test_mp4_bytes()
        vid_only_res = await client.post(
            "/api/disease/analyze",
            headers={"Origin": "http://localhost:3000"},
            files={"file": ("rice_field.mp4", io.BytesIO(mp4_bytes), "video/mp4")},
        )
        assert vid_only_res.status_code == 200, f"Video analyze failed: {vid_only_res.status_code} {vid_only_res.text}"
        assert vid_only_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        vid_only_json = vid_only_res.json()
        assert vid_only_json["frames_analyzed"] > 0
        assert "dominant_disease" in vid_only_json
        print(f"[PASS] 4a. POST /api/disease/analyze (MP4 multipart, frames only) OK: {vid_only_json['dominant_disease']} ({vid_only_json['frames_analyzed']} frames)", flush=True)
        passed += 1

        # 4b. Video Multipart Upload (POST /api/disease/analyze) WITH coordinates (full multimodal pipeline)
        total += 1
        vid_full_res = await client.post(
            "/api/disease/analyze",
            headers={"Origin": "http://localhost:3000"},
            files={"file": ("rice_field.mp4", io.BytesIO(mp4_bytes), "video/mp4")},
            data={
                "latitude": "10.7870",
                "longitude": "79.1378",
                "village": "Aduthurai",
                "district": "Thanjavur",
                "state": "Tamil Nadu",
                "country": "India",
                "display_name": "Aduthurai, Thanjavur, Tamil Nadu, India",
                "crop_type": "Rice",
                "location_source": "user_manual",
            },
        )
        assert vid_full_res.status_code == 200, f"Video full analyze failed: {vid_full_res.status_code} {vid_full_res.text}"
        assert vid_full_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        vid_full_json = vid_full_res.json()
        assert "analysis_id" in vid_full_json
        assert "risk_assessment" in vid_full_json
        assert vid_full_json["location_source"] == "user_manual"
        assert vid_full_json["video_analysis"]["frames_analyzed"] > 0
        print(f"[PASS] 4b. POST /api/disease/analyze (MP4 multipart + Geo Risk) OK: Risk={vid_full_json['risk_assessment']['risk_score']} ({vid_full_json['risk_assessment']['risk_level']})", flush=True)
        passed += 1

        # 4c. JSON mode (POST /api/disease/analyze application/json) - verifies location_source fix!
        total += 1
        json_payload = {
            "media_type": "image",
            "media_url": "local://uploads/test.jpg",
            "coordinates": {"latitude": 10.7870, "longitude": 79.1378},
            "location_source": "image_exif",
            "location_details": {
                "district": "Thanjavur",
                "state": "Tamil Nadu",
                "country": "India",
                "display_name": "Thanjavur, Tamil Nadu, India",
                "latitude": 10.7870,
                "longitude": 79.1378,
                "location_source": "image_exif",
            },
            "crop_type": "Rice",
            "visual_prediction": {
                "predicted_class": pred_json["predicted_disease"],
                "confidence": pred_json["confidence"],
                "class_probabilities": pred_json["class_probabilities"],
                "architecture_used": pred_json["architecture_used"],
            },
        }
        json_res = await client.post(
            "/api/disease/analyze",
            headers={"Origin": "http://localhost:3000"},
            json=json_payload,
        )
        assert json_res.status_code == 200, f"JSON /disease/analyze failed: {json_res.status_code} {json_res.text}"
        assert json_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert json_res.json()["location_source"] == "image_exif"
        print(f"[PASS] 4c. POST /api/disease/analyze (JSON payload) OK: Risk={json_res.json()['risk_assessment']['risk_score']}", flush=True)
        passed += 1

        # 4d. Invalid video format returns clean 400 JSON + CORS header
        total += 1
        bad_vid_res = await client.post(
            "/api/disease/analyze",
            headers={"Origin": "http://localhost:3000"},
            files={"file": ("notes.pdf", io.BytesIO(b"%PDF-1.4 fake"), "application/pdf")},
        )
        assert bad_vid_res.status_code == 400, f"Expected 400 for invalid video, got {bad_vid_res.status_code}"
        assert bad_vid_res.headers.get("access-control-allow-origin") == "http://localhost:3000"
        print(f"[PASS] 4d. Invalid video rejected cleanly (400): {bad_vid_res.json()['detail']}", flush=True)
        passed += 1

    print("============================================================")
    print(f"API INTEGRATION SUMMARY: {passed}/{total} TESTS PASSED (100%)")
    print("============================================================")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_api_integration_tests())
