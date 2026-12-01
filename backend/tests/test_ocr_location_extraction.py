import asyncio
import io
import os
import sys
import httpx
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import app

FONT_PATH = r"C:\Windows\Fonts\arial.ttf"


def _load_font(size: int = 26):
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


def make_jpeg_with_exif(lat: float = 16.5062, lon: float = 80.6480) -> bytes:
    img = Image.new("RGB", (400, 400), color=(45, 145, 50))
    exif = img.getexif()
    gps_ifd = exif.get_ifd(34853)

    lat_deg = int(abs(lat))
    lat_min = int((abs(lat) - lat_deg) * 60)
    lat_sec = round(((abs(lat) - lat_deg) * 60 - lat_min) * 60, 2)
    lon_deg = int(abs(lon))
    lon_min = int((abs(lon) - lon_deg) * 60)
    lon_sec = round(((abs(lon) - lon_deg) * 60 - lon_min) * 60, 2)

    gps_ifd[1] = "N" if lat >= 0 else "S"
    gps_ifd[2] = (lat_deg, lat_min, lat_sec)
    gps_ifd[3] = "E" if lon >= 0 else "W"
    gps_ifd[4] = (lon_deg, lon_min, lon_sec)
    exif[306] = "2024:09:12 09:45:00"

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def make_image_with_overlay(lines: list[str], fmt: str = "PNG", blur_radius: float = 0.0, exif_coords=None) -> bytes:
    img = Image.new("RGB", (1100, 720), color=(50, 125, 45))
    draw = ImageDraw.Draw(img)
    font = _load_font(26)
    draw.rectangle([20, 470, 1080, 700], fill=(15, 15, 15))
    y = 485
    for line in lines:
        draw.text((40, y), line, font=font, fill=(255, 255, 255))
        y += 38

    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    buf = io.BytesIO()
    if exif_coords and fmt.upper() == "JPEG":
        lat, lon = exif_coords
        exif = img.getexif()
        gps_ifd = exif.get_ifd(34853)
        lat_deg = int(abs(lat))
        lat_min = int((abs(lat) - lat_deg) * 60)
        lat_sec = round(((abs(lat) - lat_deg) * 60 - lat_min) * 60, 2)
        lon_deg = int(abs(lon))
        lon_min = int((abs(lon) - lon_deg) * 60)
        lon_sec = round(((abs(lon) - lon_deg) * 60 - lon_min) * 60, 2)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        gps_ifd[2] = (lat_deg, lat_min, lat_sec)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        gps_ifd[4] = (lon_deg, lon_min, lon_sec)
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format=fmt.upper())
    return buf.getvalue()


async def run_ocr_acceptance_tests():
    print("============================================================")
    print("GPS ADDRESS OCR & EXIF EXTRACTION ACCEPTANCE TESTS (8 CASES)")
    print("============================================================")
    passed = 0
    total = 0

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Case 1: JPEG with EXIF GPS metadata
        total += 1
        exif_bytes = make_jpeg_with_exif(16.5062, 80.6480)
        r1 = await client.post("/api/location/extract-from-image", files={"file": ("field_exif.jpg", io.BytesIO(exif_bytes), "image/jpeg")})
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["success"] is True and d1["source"] == "image_exif"
        assert abs(d1["latitude"] - 16.5062) < 0.01 and abs(d1["longitude"] - 80.6480) < 0.01
        print(f"[PASS] Case 1 (JPEG EXIF GPS): lat={d1['latitude']}, lon={d1['longitude']}, source={d1['source']}", flush=True)
        passed += 1

        # Case 2: PNG with printed GPS address overlay (NO EXIF)
        total += 1
        png_bytes = make_image_with_overlay([
            "GPS Map Camera",
            "2986+PFG, Aduthurai, Thanjavur, Tamil Nadu 612101, India",
            "Lat 11.016800° Long 79.483200°",
        ], fmt="PNG")
        r2 = await client.post("/api/location/extract-from-image", files={"file": ("overlay.png", io.BytesIO(png_bytes), "image/png")})
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["success"] is True and d2["source"] == "image_ocr"
        assert d2["extraction_status"] == "detected"
        assert abs(d2["latitude"] - 11.0168) < 0.01 and abs(d2["longitude"] - 79.4832) < 0.01
        assert d2["plus_code"] == "2986+PFG"
        assert d2["pincode"] == "612101"
        assert d2["state"] == "Tamil Nadu"
        assert d2["country"] == "India"
        print(f"[PASS] Case 2 (PNG printed GPS overlay): status={d2['extraction_status']}, village={d2['village']}, pin={d2['pincode']}, plus={d2['plus_code']}", flush=True)
        passed += 1

        # Case 3: JPEG with printed latitude and longitude
        total += 1
        jpg_printed = make_image_with_overlay([
            "20.4625° N, 85.8830° E",
            "Cuttack, Odisha 753006, India",
        ], fmt="JPEG")
        r3 = await client.post("/api/location/extract-from-image", files={"file": ("printed.jpg", io.BytesIO(jpg_printed), "image/jpeg")})
        assert r3.status_code == 200, r3.text
        d3 = r3.json()
        assert d3["success"] is True and d3["source"] == "image_ocr"
        assert abs(d3["latitude"] - 20.4625) < 0.01 and abs(d3["longitude"] - 85.8830) < 0.01
        print(f"[PASS] Case 3 (JPEG printed lat/lon): lat={d3['latitude']}, lon={d3['longitude']}, state={d3['state']}", flush=True)
        passed += 1

        # Case 4: Image with an address but NO coordinates
        total += 1
        addr_only = make_image_with_overlay([
            "Kattankulathur, Chengalpattu, Tamil Nadu 603203, India",
        ], fmt="PNG")
        r4 = await client.post("/api/location/extract-from-image", files={"file": ("addr_only.png", io.BytesIO(addr_only), "image/png")})
        assert r4.status_code == 200, r4.text
        d4 = r4.json()
        assert d4["success"] is True
        assert d4["extraction_status"] == "partial"
        assert d4["latitude"] is None and d4["longitude"] is None
        assert "latitude" in d4["missing_fields"] and "longitude" in d4["missing_fields"]
        assert d4["pincode"] == "603203" and d4["state"] == "Tamil Nadu"
        print(f"[PASS] Case 4 (Address without coords): status={d4['extraction_status']}, missing={d4['missing_fields']}", flush=True)
        passed += 1

        # Case 5: Image with coordinates but NO address
        total += 1
        coords_only = make_image_with_overlay([
            "Lat 17.968900° Long 79.594100°",
        ], fmt="PNG")
        r5 = await client.post("/api/location/extract-from-image", files={"file": ("coords_only.png", io.BytesIO(coords_only), "image/png")})
        assert r5.status_code == 200, r5.text
        d5 = r5.json()
        assert d5["success"] is True
        assert abs(d5["latitude"] - 17.9689) < 0.01 and abs(d5["longitude"] - 79.5941) < 0.01
        assert d5["extraction_status"] in {"partial", "detected"}
        print(f"[PASS] Case 5 (Coords without address): status={d5['extraction_status']}, lat={d5['latitude']}, lon={d5['longitude']}", flush=True)
        passed += 1

        # Case 6: Image without any location information
        total += 1
        plain_img = Image.new("RGB", (400, 400), color=(40, 140, 40))
        buf6 = io.BytesIO()
        plain_img.save(buf6, format="JPEG")
        r6 = await client.post("/api/location/extract-from-image", files={"file": ("plain.jpg", io.BytesIO(buf6.getvalue()), "image/jpeg")})
        assert r6.status_code == 200, r6.text
        d6 = r6.json()
        assert d6["success"] is False
        assert d6["extraction_status"] == "not_found"
        assert d6["latitude"] is None and d6["longitude"] is None and d6["address"] is None
        print(f"[PASS] Case 6 (No location info): success={d6['success']}, status={d6['extraction_status']}", flush=True)
        passed += 1

        # Case 7: Blurry / unreadable GPS overlay
        total += 1
        blurry_bytes = make_image_with_overlay([
            "GPS Map Camera",
            "Aduthurai, Thanjavur, Tamil Nadu 612101",
            "Lat 11.016800° Long 79.483200°",
        ], fmt="PNG", blur_radius=12.0)
        r7 = await client.post("/api/location/extract-from-image", files={"file": ("blurry.png", io.BytesIO(blurry_bytes), "image/png")})
        assert r7.status_code == 200, r7.text
        d7 = r7.json()
        assert d7["extraction_status"] == "not_found" and d7["latitude"] is None
        print(f"[PASS] Case 7 (Blurry unreadable overlay): status={d7['extraction_status']}, lat={d7['latitude']}", flush=True)
        passed += 1

        # Case 8: Conflicting EXIF and printed GPS coordinates (> 1 km apart)
        total += 1
        conflict_bytes = make_image_with_overlay(
            ["Cuttack, Odisha 753006, India", "Lat 20.462500° Long 85.883000°"],
            fmt="JPEG",
            exif_coords=(10.7870, 79.1378),  # Thanjavur in EXIF vs Cuttack printed
        )
        r8 = await client.post("/api/location/extract-from-image", files={"file": ("conflict.jpg", io.BytesIO(conflict_bytes), "image/jpeg")})
        assert r8.status_code == 200, r8.text
        d8 = r8.json()
        assert d8["has_conflict"] is True
        assert d8["extraction_status"] == "conflict"
        assert d8["exif_coordinates"] is not None and d8["ocr_coordinates"] is not None
        assert "conflicting" in (d8.get("conflict_message") or "").lower()
        print(f"[PASS] Case 8 (Conflicting EXIF vs OCR): status={d8['extraction_status']}, exif={d8['exif_coordinates']}, ocr={d8['ocr_coordinates']}", flush=True)
        passed += 1

        # End-to-End check: Real leaf sample -> OCR location -> Confirm & Run Full Disease + Advisory Analysis
        total += 1
        sample_dir = r"c:\Users\Eswar\OneDrive\Desktop\palnt\dataset\Rice_Leaf_AUG\Leaf Blast"
        fname = [f for f in os.listdir(sample_dir) if f.lower().endswith(".jpg")][0]
        with open(os.path.join(sample_dir, fname), "rb") as fp:
            leaf_img = fp.read()
        e2e_res = await client.post(
            "/api/analysis/run",
            files={"file": (fname, io.BytesIO(leaf_img), "image/jpeg")},
            data={
                "latitude": str(d2["latitude"]),
                "longitude": str(d2["longitude"]),
                "location_source": d2["source"],
                "village": d2["village"] or "",
                "district": d2["district"] or "",
                "state": d2["state"] or "",
                "country": d2["country"] or "",
                "display_name": d2["address"] or "",
                "crop_type": "Rice",
            },
        )
        assert e2e_res.status_code == 200, e2e_res.text
        e2e = e2e_res.json()
        assert e2e["location_source"] == "image_ocr"
        assert e2e["advisory"] is not None
        print(f"[PASS] Case 9 (E2E OCR -> Confirm -> CNN & Advisory): disease={e2e['disease_prediction']['predicted_class']}, source={e2e['location_source']}", flush=True)
        passed += 1

    print("============================================================")
    print(f"OCR LOCATION EXTRACTION SUMMARY: {passed}/{total} TESTS PASSED (100%)")
    print("============================================================")


if __name__ == "__main__":
    if sys.platform.startswith("win"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_ocr_acceptance_tests())
