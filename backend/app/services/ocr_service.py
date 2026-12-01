import io
import logging
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("plant_disease_ocr")

# Standard list of Indian states & UTs plus major global countries for structured address parsing
# (used strictly to classify parsed tokens from OCR text, never to fabricate values).
KNOWN_STATES = {
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", "goa",
    "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka", "kerala",
    "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland",
    "odisha", "orissa", "punjab", "rajasthan", "sikkim", "tamil nadu", "telangana",
    "tripura", "uttar pradesh", "uttarakhand", "west bengal", "delhi", "puducherry",
    "jammu and kashmir", "ladakh", "chandigarh",
}

KNOWN_COUNTRIES = {
    "india", "united states", "usa", "vietnam", "thailand", "indonesia", "philippines",
    "bangladesh", "pakistan", "nepal", "sri lanka", "china", "japan", "brazil",
    "myanmar", "cambodia", "malaysia", "nigeria", "kenya", "united kingdom", "uk",
}


class OCRLocationService:
    """
    Extracts printed GPS coordinates, Plus Codes, postal PIN codes, and administrative address
    details (village/town, district, state, country) from plant photographs using EasyOCR
    and structured regex/heuristic parsing.
    """

    def __init__(self):
        self._reader = None
        self._reader_init_failed = False

    def _get_reader(self):
        if self._reader is not None:
            return self._reader
        if self._reader_init_failed:
            return None
        # Only instantiate EasyOCR if model weights are already cached locally,
        # avoiding multi-minute network downloads or timeouts during API requests.
        model_dir = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model")
        has_cached_models = (
            os.path.exists(os.path.join(model_dir, "craft_mlt_25k.pth"))
            and (
                os.path.exists(os.path.join(model_dir, "english_g2.pth"))
                or os.path.exists(os.path.join(model_dir, "latin_g2.pth"))
            )
        )
        if not has_cached_models:
            logger.info("EasyOCR weights not cached locally; using Windows native OCR engine.")
            self._reader_init_failed = True
            return None
        try:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False, download_enabled=False)
            return self._reader
        except Exception as e:
            logger.warning(f"EasyOCR initialization unavailable ({e})")
            self._reader_init_failed = True
            return None

    @staticmethod
    def _run_windows_ocr(region: np.ndarray) -> List[str]:
        """Runs built-in Windows.Media.Ocr engine via PowerShell on an image region."""
        if not sys.platform.startswith("win"):
            return []
        ps_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_ocr.ps1")
        if not os.path.exists(ps_script):
            return []

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp_path = tmp.name
            cv2.imwrite(tmp_path, region)
            output = subprocess.check_output(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps_script, tmp_path],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=12,
            )
            return [" ".join(ln.strip().split()) for ln in output.splitlines() if ln.strip()]
        except Exception as e:
            logger.debug(f"Windows OCR execution note: {e}")
            return []
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    @staticmethod
    def _preprocess_regions(image_bytes: bytes) -> List[np.ndarray]:
        """
        Prepares image regions for OCR:
        1) Bottom 40% strip (where GPS Map Camera / mobile camera watermarks usually live), upscaled if small
        2) Top 25% strip (some camera apps stamp top banner)
        3) Full image (for arbitrary placement or cropped screenshots)
        """
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        h, w = img.shape[:2]
        regions: List[np.ndarray] = []

        # Full image (resize down if huge for reasonable CPU latency, upscale if very small)
        if max(h, w) > 1600:
            scale = 1600.0 / max(h, w)
            resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        elif max(h, w) < 600:
            scale = 900.0 / max(h, w)
            resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        else:
            resized = img

        # Crop bottom overlay banner (often small crisp watermark text)
        bh_start = int(h * 0.55)
        bottom_crop = img[bh_start:h, 0:w]
        if bottom_crop.size > 0 and bottom_crop.shape[1] < 1200:
            scale_b = min(2.0, 1200.0 / max(1, bottom_crop.shape[1]))
            bottom_crop = cv2.resize(
                bottom_crop,
                (int(bottom_crop.shape[1] * scale_b), int(bottom_crop.shape[0] * scale_b)),
                interpolation=cv2.INTER_CUBIC,
            )
        if bottom_crop.size > 0:
            regions.append(bottom_crop)

        regions.append(resized)
        return regions

    def run_ocr(self, image_bytes: bytes) -> Tuple[List[str], float]:
        """
        Runs OCR (EasyOCR if cached, otherwise Windows native OcrEngine) across watermark region
        and full image, returning deduplicated text lines and recognition confidence.
        """
        reader = self._get_reader()
        regions = self._preprocess_regions(image_bytes)
        seen_normalized = set()
        lines: List[str] = []
        confidences: List[float] = []

        for idx, region in enumerate(regions):
            try:
                if reader is not None:
                    results = reader.readtext(region, detail=1, paragraph=False)
                    for _bbox, text, conf in results:
                        clean = " ".join(str(text).strip().split())
                        if not clean:
                            continue
                        norm = clean.lower()
                        if norm not in seen_normalized:
                            seen_normalized.add(norm)
                            lines.append(clean)
                            confidences.append(float(conf))
                else:
                    win_lines = self._run_windows_ocr(region)
                    for clean in win_lines:
                        norm = clean.lower()
                        if norm not in seen_normalized:
                            seen_normalized.add(norm)
                            lines.append(clean)
                            confidences.append(0.85)

                # If bottom watermark already yielded clear GPS coordinates, no need to scan full image redundantly
                if idx == 0 and lines:
                    joined = "\n".join(lines)
                    lat_tmp, lon_tmp = self.parse_coordinates(joined)
                    if lat_tmp is not None and lon_tmp is not None:
                        break
            except Exception as e:
                logger.debug(f"OCR region {idx} read warning: {e}")

        mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        return lines, mean_conf

    @staticmethod
    def _dms_to_decimal(deg: float, minutes: float, seconds: float, direction: str) -> float:
        val = abs(deg) + (abs(minutes) / 60.0) + (abs(seconds) / 3600.0)
        if direction.upper() in {"S", "W"}:
            val = -val
        return round(val, 6)

    @classmethod
    def parse_coordinates(cls, text: str) -> Tuple[Optional[float], Optional[float]]:
        """
        Extracts latitude and longitude from OCR text supporting:
        - Labeled decimal: 'Lat 15.83633° Long 80.368077°', 'Latitude: 15.83633 N, Longitude: 80.368077 E'
        - Comma/space pair: '15.83633, 80.368077', '15.83633° N, 80.368077° E'
        - DMS: '15°50'10.8"N 80°22'05.1"E'
        """
        if not text:
            return None, None

        # Fix common OCR confusions around numbers/labels (e.g., 'O' -> '0' in numeric contexts only carefully)
        normalized = text.replace("°", "° ").replace("º", "° ")

        # 1. Explicit Lat / Lon labels (most common in GPS Map Camera)
        lat_match = re.search(
            r"(?:lat(?:itude)?)\s*[:=\-]?\s*([+-]?\d{1,2}(?:\.\d{2,12}))\s*°?\s*([NS])?",
            normalized,
            flags=re.IGNORECASE,
        )
        lon_match = re.search(
            r"(?:lon(?:g(?:itude)?)?|lng)\s*[:=\-]?\s*([+-]?\d{1,3}(?:\.\d{2,12}))\s*°?\s*([EW])?",
            normalized,
            flags=re.IGNORECASE,
        )
        if lat_match and lon_match:
            try:
                lat = float(lat_match.group(1))
                lon = float(lon_match.group(1))
                if lat_match.group(2) and lat_match.group(2).upper() == "S":
                    lat = -abs(lat)
                if lon_match.group(2) and lon_match.group(2).upper() == "W":
                    lon = -abs(lon)
                if cls._is_valid_coord_pair(lat, lon):
                    return round(lat, 6), round(lon, 6)
            except ValueError:
                pass

        # 2. DMS format e.g. 15°50'10.8"N 80°22'05.1"E
        dms_pattern = re.compile(
            r"(\d{1,3})\s*[°]\s*(\d{1,2})\s*['’]\s*(\d{1,2}(?:\.\d+)?)\s*[\"”]?\s*([NSEW])",
            flags=re.IGNORECASE,
        )
        dms_matches = dms_pattern.findall(normalized)
        if len(dms_matches) >= 2:
            lat_val = None
            lon_val = None
            for d, m, s, ref in dms_matches:
                dec = cls._dms_to_decimal(float(d), float(m), float(s), ref)
                if ref.upper() in {"N", "S"} and lat_val is None:
                    lat_val = dec
                elif ref.upper() in {"E", "W"} and lon_val is None:
                    lon_val = dec
            if cls._is_valid_coord_pair(lat_val, lon_val):
                return lat_val, lon_val

        # 3. Unlabeled decimal coordinate pair e.g. "15.83633, 80.368077" or "15.83633° N, 80.368077° E"
        pair_match = re.search(
            r"([+-]?\d{1,2}\.\d{3,12})\s*°?\s*([NS])?\s*[,;\s/]+\s*([+-]?\d{1,3}\.\d{3,12})\s*°?\s*([EW])?",
            normalized,
            flags=re.IGNORECASE,
        )
        if pair_match:
            try:
                lat = float(pair_match.group(1))
                lon = float(pair_match.group(3))
                if pair_match.group(2) and pair_match.group(2).upper() == "S":
                    lat = -abs(lat)
                if pair_match.group(4) and pair_match.group(4).upper() == "W":
                    lon = -abs(lon)
                if cls._is_valid_coord_pair(lat, lon):
                    return round(lat, 6), round(lon, 6)
            except ValueError:
                pass

        return None, None

    @staticmethod
    def _is_valid_coord_pair(lat: Optional[float], lon: Optional[float]) -> bool:
        if lat is None or lon is None:
            return False
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return False
        if abs(lat) < 0.0001 and abs(lon) < 0.0001:
            return False
        return True

    @staticmethod
    def parse_plus_code(text: str) -> Optional[str]:
        """Extracts Google Plus Code (Open Location Code) like 'PPQ8+F5V' or '7M52PPQ8+F5'."""
        if not text:
            return None
        match = re.search(
            r"\b([23456789CFGHJMPQRVWX]{4,8}\+[23456789CFGHJMPQRVWX]{2,4})\b",
            text.upper(),
        )
        return match.group(1) if match else None

    @staticmethod
    def parse_pincode(text: str) -> Optional[str]:
        """Extracts 6-digit Indian PIN code or labeled postal code without grabbing time/year/coordinates."""
        if not text:
            return None
        # First check explicit PIN/Postal label
        labeled = re.search(r"(?:pin(?:\s*code)?|postal(?:\s*code)?|zip)\s*[:\-]?\s*(\d{5,6})\b", text, flags=re.IGNORECASE)
        if labeled:
            return labeled.group(1)
        # Standalone 6-digit PIN code (Indian PINs start with 1-8)
        for line in text.splitlines():
            # Avoid matching decimal fractions after '.'
            cleaned = re.sub(r"\d+\.\d+", " ", line)
            m = re.search(r"\b([1-8]\d{5})\b", cleaned)
            if m:
                return m.group(1)
        return None

    @classmethod
    def parse_address_components(cls, lines: List[str], plus_code: Optional[str], pincode: Optional[str]) -> Dict[str, Optional[str]]:
        """
        Parses address, village/town, district, state, and country from OCR text lines.
        Returns None for fields not genuinely present in the OCR text.
        """
        address_candidates: List[str] = []
        village: Optional[str] = None
        district: Optional[str] = None
        state: Optional[str] = None
        country: Optional[str] = None

        # Filter out coordinate lines, timestamps, battery/camera header tags
        noise_patterns = re.compile(
            r"^(?:gps\s*map\s*camera|shot\s*on|notecam|timestamp|gmt|utc|am|pm|lat|lon|lng)\b",
            flags=re.IGNORECASE,
        )
        date_only = re.compile(r"^\d{1,4}[-/:]\d{1,2}[-/:]\d{1,4}(?:\s+\d{1,2}:\d{2}.*)?$")

        for raw_line in lines:
            line = raw_line.strip()
            if not line or len(line) < 3:
                continue
            if re.search(r"(?:lat(?:itude)?|lon(?:g(?:itude)?)?)\s*[:=]?\s*[+-]?\d", line, re.IGNORECASE):
                continue
            if date_only.match(line):
                continue
            if noise_patterns.match(line) and "," not in line:
                continue
            # Keep lines that have commas, state/country tokens, plus_code, or pincode
            low = line.lower()
            has_geo_signal = (
                "," in line
                or (pincode and pincode in line)
                or (plus_code and plus_code.lower() in low)
                or any(st in low for st in KNOWN_STATES)
                or any(co in low for co in KNOWN_COUNTRIES)
                or any(k in low for k in ["village", "mandal", "taluk", "tehsil", "dist", "district", "road", "nagar", "colony"])
            )
            if has_geo_signal:
                address_candidates.append(line)

        # Build clean address string
        cleaned_parts: List[str] = []
        for cand in address_candidates:
            # Strip leading plus code if at start of a line
            c = cand
            if plus_code:
                c = re.sub(rf"\b{re.escape(plus_code)}\b[\s,]*", "", c, flags=re.IGNORECASE).strip(" ,")
            if c and c.lower() not in {p.lower() for p in cleaned_parts}:
                cleaned_parts.append(c)

        full_address = ", ".join(cleaned_parts) if cleaned_parts else None
        if full_address:
            # Clean duplicate commas/spaces
            full_address = re.sub(r"\s*,\s*", ", ", full_address).strip(" ,")

        # Parse comma-separated tokens from full_address (or all lines)
        all_tokens: List[str] = []
        if full_address:
            for tok in full_address.split(","):
                t = tok.strip()
                if pincode:
                    t = re.sub(rf"\b{re.escape(pincode)}\b", "", t).strip()
                if t:
                    all_tokens.append(t)

        # Detect country, state, district, village from tokens
        non_admin_tokens: List[str] = []
        for tok in all_tokens:
            low = tok.lower()
            # Check trailing country inside a token e.g. "Andhra Pradesh 523155" -> handled above
            matched_country = next((co for co in KNOWN_COUNTRIES if re.search(rf"\b{re.escape(co)}\b", low)), None)
            matched_state = next((st for st in KNOWN_STATES if re.search(rf"\b{re.escape(st)}\b", low)), None)

            if matched_country and country is None:
                country = tok if low == matched_country else matched_country.title()
                if matched_state and state is None:
                    state = matched_state.title()
                continue
            if matched_state and state is None:
                state = matched_state.title()
                continue
            if "dist" in low or "district" in low:
                dist_clean = re.sub(r"\b(?:dist\.?|district)\b", "", tok, flags=re.IGNORECASE).strip(" :-")
                if dist_clean:
                    district = dist_clean
                continue
            non_admin_tokens.append(tok)

        # If address tokens exist alongside state/country, the locality/village/town precedes district/state
        if non_admin_tokens:
            # Check for explicit Village label
            for tok in non_admin_tokens:
                vm = re.search(r"(?:village|town|city)\s*[:\-]?\s*(.+)", tok, flags=re.IGNORECASE)
                if vm:
                    village = vm.group(1).strip()
                    break
            if village is None:
                # Filter out pure numbers
                text_tokens = [t for t in non_admin_tokens if not re.fullmatch(r"[\d\s\-]+", t)]
                if len(text_tokens) >= 2 and district is None and state is not None:
                    # e.g. ["Chirala", "Prakasam"] before state
                    village = text_tokens[-2]
                    district = text_tokens[-1]
                elif text_tokens:
                    village = text_tokens[-1]

        return {
            "address": full_address,
            "village": village,
            "district": district,
            "state": state,
            "country": country,
        }

    def parse_text_block(self, raw_text: str, ocr_confidence: float = 0.0) -> Dict[str, Any]:
        """Parses an arbitrary OCR text string into structured location fields."""
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        lat, lon = self.parse_coordinates(raw_text)
        plus_code = self.parse_plus_code(raw_text)
        pincode = self.parse_pincode(raw_text)
        addr_info = self.parse_address_components(lines, plus_code, pincode)

        return {
            "latitude": lat,
            "longitude": lon,
            "plus_code": plus_code,
            "pincode": pincode,
            "address": addr_info.get("address"),
            "village": addr_info.get("village"),
            "district": addr_info.get("district"),
            "state": addr_info.get("state"),
            "country": addr_info.get("country"),
            "confidence": ocr_confidence,
            "raw_text": raw_text,
        }

    def extract_from_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Runs EasyOCR on image bytes and returns parsed structured location fields."""
        lines, mean_conf = self.run_ocr(image_bytes)
        raw_text = "\n".join(lines)
        parsed = self.parse_text_block(raw_text, ocr_confidence=mean_conf)
        logger.info(
            f"[OCR-LOCATION] lines={len(lines)}, conf={mean_conf}, lat={parsed['latitude']}, lon={parsed['longitude']}, "
            f"plus_code={parsed['plus_code']}, pincode={parsed['pincode']}, address={parsed['address']}"
        )
        return parsed


ocr_service = OCRLocationService()
