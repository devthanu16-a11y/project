import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..core.config import settings

logger = logging.getLogger("plant_disease_ocr")

try:
    from rapidocr_onnxruntime import RapidOCR
    RAPIDOCR_IMPORTED = True
except Exception as _rapid_err:
    RapidOCR = None
    RAPIDOCR_IMPORTED = False
    logger.warning(f"rapidocr_onnxruntime import unavailable: {_rapid_err}")

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
    PYTESSERACT_IMPORTED = True
except Exception as _pyt_err:
    pytesseract = None
    TesseractOutput = None
    PYTESSERACT_IMPORTED = False
    logger.warning(f"pytesseract import unavailable: {_pyt_err}")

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
    Cross-platform OCR & GPS address parser (Windows & Linux/Render).
    Extracts printed GPS coordinates, Plus Codes, postal PIN codes, date/time, and
    administrative address details (village/town, district, state, country) from
    uploaded JPEG/JPG/PNG plant photographs cleanly in memory.

    Engine priority:
      1. Tesseract OCR (pytesseract + tesseract-ocr + eng traineddata) when installed
      2. Cached EasyOCR (when local ~/.EasyOCR/model weights are present)
      3. Windows native OCR (Windows.Media.Ocr via PowerShell fallback on Windows)
    """

    def __init__(self):
        self._reader = None
        self._reader_init_failed = False
        self._rapid_engine = None
        self._rapid_init_failed = False
        self._diagnostics_cache: Optional[Dict[str, Any]] = None
        self._configured_tesseract_cmd: Optional[str] = None

    @staticmethod
    def _resolve_tesseract_cmd() -> Optional[str]:
        """Environment-aware Tesseract executable lookup (never uses hardcoded OS-specific paths)."""
        env_cmd = (settings.TESSERACT_CMD or os.getenv("TESSERACT_CMD") or "").strip()
        if env_cmd and os.path.isfile(env_cmd):
            return env_cmd
        return shutil.which("tesseract")

    def get_diagnostics(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Inspects runtime availability, version, and English traineddata across OCR engines."""
        if self._diagnostics_cache is not None and not force_refresh:
            return dict(self._diagnostics_cache)

        tesseract_cmd = self._resolve_tesseract_cmd()
        tesseract_available = False
        tesseract_version = None
        eng_available = False
        languages: List[str] = []

        if tesseract_cmd and PYTESSERACT_IMPORTED:
            try:
                pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
                self._configured_tesseract_cmd = tesseract_cmd
                ver_proc = subprocess.run(
                    [tesseract_cmd, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                first_line = (ver_proc.stdout or ver_proc.stderr or "").strip().splitlines()
                if ver_proc.returncode == 0 and first_line:
                    tesseract_version = first_line[0].strip()

                langs_proc = subprocess.run(
                    [tesseract_cmd, "--list-langs"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if langs_proc.returncode == 0:
                    languages = [
                        ln.strip()
                        for ln in (langs_proc.stdout or "").splitlines()
                        if ln.strip() and not ln.strip().lower().startswith("list of available")
                    ]
                    eng_available = "eng" in languages
                tesseract_available = bool(tesseract_version and eng_available)
            except Exception as e:
                logger.warning(f"[OCR-DIAG] Tesseract binary probe failed: {e}")

        model_dir = os.path.join(os.path.expanduser("~"), ".EasyOCR", "model")
        easyocr_cached = (
            os.path.exists(os.path.join(model_dir, "craft_mlt_25k.pth"))
            and (
                os.path.exists(os.path.join(model_dir, "english_g2.pth"))
                or os.path.exists(os.path.join(model_dir, "latin_g2.pth"))
            )
        )
        win_ocr_available = (
            sys.platform.startswith("win")
            and os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_ocr.ps1"))
        )

        rapidocr_available = RAPIDOCR_IMPORTED and not self._rapid_init_failed
        any_available = rapidocr_available or tesseract_available or easyocr_cached or win_ocr_available
        primary_engine = (
            "rapidocr"
            if rapidocr_available
            else (
                "tesseract"
                if tesseract_available
                else ("easyocr" if easyocr_cached else ("windows_ocr" if win_ocr_available else "unavailable"))
            )
        )

        diag = {
            "ocr_available": any_available,
            "primary_engine": primary_engine,
            "rapidocr_available": rapidocr_available,
            "tesseract_available": tesseract_available,
            "tesseract_cmd": tesseract_cmd,
            "tesseract_version": tesseract_version,
            "eng_traineddata_available": eng_available,
            "tesseract_languages": languages,
            "easyocr_cached": easyocr_cached,
            "windows_ocr_available": win_ocr_available,
            "pytesseract_installed": PYTESSERACT_IMPORTED,
        }
        self._diagnostics_cache = diag
        logger.info(
            "[OCR-STARTUP-DIAG] available=%s, primary=%s, rapidocr=%s, tesseract=%s (version=%s, eng=%s), easyocr_cached=%s, windows_ocr=%s",
            any_available,
            primary_engine,
            rapidocr_available,
            tesseract_available,
            tesseract_version,
            eng_available,
            easyocr_cached,
            win_ocr_available,
        )
        return dict(diag)

    def _get_rapidocr_engine(self):
        if self._rapid_engine is not None:
            return self._rapid_engine
        if self._rapid_init_failed or not RAPIDOCR_IMPORTED:
            return None
        try:
            self._rapid_engine = RapidOCR()
            return self._rapid_engine
        except Exception as e:
            logger.warning(f"[OCR-ENGINE] RapidOCR initialization failed ({e})")
            self._rapid_init_failed = True
            return None

    def _get_easyocr_reader(self):
        if self._reader is not None:
            return self._reader
        if self._reader_init_failed:
            return None
        diag = self.get_diagnostics()
        if not diag.get("easyocr_cached"):
            self._reader_init_failed = True
            return None
        try:
            import easyocr
            self._reader = easyocr.Reader(["en"], gpu=False, verbose=False, download_enabled=False)
            return self._reader
        except Exception as e:
            logger.warning(f"[OCR-ENGINE] EasyOCR initialization unavailable ({e})")
            self._reader_init_failed = True
            return None

    @staticmethod
    def _run_tesseract_ocr(region: np.ndarray) -> Tuple[List[str], List[float]]:
        """Runs Tesseract OCR cleanly in memory without writing permanent disk files."""
        if not PYTESSERACT_IMPORTED:
            return [], []

        if len(region.shape) == 3:
            rgb_or_gray = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        else:
            rgb_or_gray = region

        # PSM 6 (uniform block of text) is reliable for dense GPS Map Camera overlays
        lines_out: List[str] = []
        confs_out: List[float] = []
        for psm in ("--oem 3 --psm 6", "--oem 3 --psm 11"):
            data = pytesseract.image_to_data(
                rgb_or_gray,
                lang="eng",
                config=psm,
                output_type=TesseractOutput.DICT,
            )
            grouped: Dict[Tuple[int, int, int], List[Tuple[str, float]]] = {}
            n_items = len(data.get("text", []))
            for i in range(n_items):
                word = (data["text"][i] or "").strip()
                if not word:
                    continue
                try:
                    conf = float(data["conf"][i])
                except Exception:
                    conf = -1.0
                key = (
                    int(data.get("block_num", [0] * n_items)[i]),
                    int(data.get("par_num", [0] * n_items)[i]),
                    int(data.get("line_num", [0] * n_items)[i]),
                )
                grouped.setdefault(key, []).append((word, max(0.0, conf / 100.0) if conf >= 0 else 0.5))

            for key in sorted(grouped.keys()):
                words_and_confs = grouped[key]
                line_text = " ".join(w for w, _ in words_and_confs).strip()
                if line_text:
                    lines_out.append(line_text)
                    avg_line_conf = sum(c for _, c in words_and_confs) / len(words_and_confs)
                    confs_out.append(avg_line_conf)

            # Stop early if PSM 6 already captured coordinates cleanly
            if lines_out:
                lat_tmp, lon_tmp = OCRLocationService.parse_coordinates("\n".join(lines_out))
                if lat_tmp is not None and lon_tmp is not None:
                    break

        return lines_out, confs_out

    @staticmethod
    def _run_windows_ocr(region: np.ndarray) -> List[str]:
        """Runs built-in Windows.Media.Ocr engine via PowerShell when running locally on Windows."""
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
    def _decode_image_from_bytes(image_bytes: bytes) -> Tuple[np.ndarray, str, Tuple[int, int]]:
        """
        Decodes PNG/JPEG bytes in memory using Pillow + EXIF orientation normalization
        so camera rotation and alpha channels render properly without disk writes.
        """
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            detected_format = (pil_img.format or "UNKNOWN").upper()
            pil_oriented = ImageOps.exif_transpose(pil_img)

            # Flatten RGBA/LA/P onto clean background so text contrast is preserved
            if pil_oriented.mode in ("RGBA", "LA") or (
                pil_oriented.mode == "P" and "transparency" in pil_oriented.info
            ):
                rgba = pil_oriented.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb_img = bg
            else:
                rgb_img = pil_oriented.convert("RGB")

            np_rgb = np.array(rgb_img)
            bgr_img = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2BGR)
            h, w = bgr_img.shape[:2]
            return bgr_img, detected_format, (w, h)

    @staticmethod
    def _enhance_overlay_variants(crop: np.ndarray) -> List[np.ndarray]:
        """
        Builds crisp variants for watermark overlays while preserving full readable resolution:
          - Upscaled color crop (good for light backgrounds / dark text)
          - Inverted high-contrast grayscale crop when overlay is dark with bright white/yellow text
        """
        variants: List[np.ndarray] = []
        ch, cw = crop.shape[:2]
        if ch <= 0 or cw <= 0:
            return variants

        if cw < 1500:
            scale = min(2.0, 1500.0 / max(1, cw))
            upscaled = cv2.resize(
                crop,
                (int(cw * scale), int(ch * scale)),
                interpolation=cv2.INTER_CUBIC,
            )
        elif cw > 1800:
            scale = 1800.0 / float(cw)
            upscaled = cv2.resize(
                crop,
                (int(cw * scale), int(ch * scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            upscaled = crop

        # Native color crop first (RapidOCR handles dark translucent GPS banners directly in 1 pass)
        variants.append(upscaled)

        gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        if mean_luma < 135.0:
            # Inverted grayscale fallback for low-contrast dark overlays
            inverted = cv2.bitwise_not(gray)
            _, sharp_bw = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append(cv2.cvtColor(sharp_bw, cv2.COLOR_GRAY2BGR))

        return variants

    @classmethod
    def _preprocess_regions(cls, image_bytes: bytes) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Decodes image bytes cleanly, fixes orientation, keeps readable resolution,
        and isolates overlay regions (bottom banner, top banner, full image).
        """
        img, detected_format, (w, h) = cls._decode_image_from_bytes(image_bytes)
        regions: List[np.ndarray] = []

        # 1. Bottom overlay banner (common GPS Map Camera placement)
        bh_start = int(h * 0.55)
        bottom_crop = img[bh_start:h, 0:w]
        regions.extend(cls._enhance_overlay_variants(bottom_crop))

        # 2. Top overlay banner (alternative camera timestamp apps)
        th_end = int(h * 0.30)
        top_crop = img[0:th_end, 0:w]
        regions.extend(cls._enhance_overlay_variants(top_crop))

        # 3. Full image bounded to 1100px max dimension for fast, low-memory cloud OCR
        if max(h, w) < 800:
            scale = 960.0 / max(1, max(h, w))
            full_img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
        elif max(h, w) > 1200:
            scale = 1100.0 / float(max(h, w))
            full_img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            full_img = img
        regions.append(full_img)

        decode_meta = {
            "detected_format": detected_format,
            "decoded_width": w,
            "decoded_height": h,
            "regions_prepared": len(regions),
        }
        return regions, decode_meta

    def run_ocr(self, image_bytes: bytes) -> Tuple[List[str], float, Dict[str, Any]]:
        """
        Runs cross-platform OCR across watermark regions and full image,
        returning deduplicated lines, mean confidence, and structured diagnostics.
        """
        t0 = time.perf_counter()
        diag = self.get_diagnostics()
        meta: Dict[str, Any] = {
            "ocr_available": diag["ocr_available"],
            "engine_used": diag["primary_engine"],
            "engine_version": diag.get("tesseract_version"),
            "language_available": (
                diag.get("rapidocr_available")
                or diag.get("eng_traineddata_available")
                or diag.get("easyocr_cached")
                or diag.get("windows_ocr_available")
            ),
            "ocr_error": None,
        }

        try:
            regions, decode_meta = self._preprocess_regions(image_bytes)
            meta.update(decode_meta)
        except Exception as e:
            meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["ocr_error"] = "Unable to decode uploaded image for text recognition."
            logger.exception("[OCR-DECODE-ERROR] Failed to decode/preprocess image bytes: %s", e)
            return [], 0.0, meta

        if not diag["ocr_available"]:
            meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["ocr_error"] = (
                "Text recognition engine is currently unavailable on the server. "
                "Please enter the observation location manually."
            )
            logger.error("[OCR-ENGINE-MISSING] No OCR engine available: %s", diag)
            return [], 0.0, meta

        rapid_engine = self._get_rapidocr_engine() if diag.get("rapidocr_available") else None
        reader = (
            self._get_easyocr_reader()
            if (rapid_engine is None and not diag["tesseract_available"])
            else None
        )
        seen_normalized = set()
        lines: List[str] = []
        confidences: List[float] = []

        for idx, region in enumerate(regions):
            try:
                if rapid_engine is not None:
                    results, _elapse = rapid_engine(region)
                    if results:
                        for item in results:
                            if len(item) >= 3:
                                text, conf = item[1], float(item[2])
                            elif len(item) == 2:
                                text, conf = item[1], 0.85
                            else:
                                continue
                            clean = " ".join(str(text).strip().split())
                            if not clean:
                                continue
                            norm = clean.lower()
                            if norm not in seen_normalized:
                                seen_normalized.add(norm)
                                lines.append(clean)
                                confidences.append(conf)
                elif diag["tesseract_available"]:
                    t_lines, t_confs = self._run_tesseract_ocr(region)
                    for clean, conf in zip(t_lines, t_confs):
                        norm = clean.lower()
                        if norm not in seen_normalized:
                            seen_normalized.add(norm)
                            lines.append(clean)
                            confidences.append(float(conf))
                elif reader is not None:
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

                # Once bottom overlay yields coordinates, stop immediately for fast cloud latency
                if lines:
                    joined = "\n".join(lines)
                    lat_tmp, lon_tmp = self.parse_coordinates(joined)
                    if lat_tmp is not None and lon_tmp is not None:
                        break
            except Exception as e:
                logger.warning(f"[OCR-REGION-WARN] Region {idx} failed cleanly: {e}")
                logger.debug(traceback.format_exc())

        mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        meta["lines_extracted"] = len(lines)
        logger.info(
            "[OCR-EXEC] engine=%s format=%s size=%sx%s regions=%s lines=%s conf=%s duration_ms=%s",
            meta["engine_used"],
            meta.get("detected_format"),
            meta.get("decoded_width"),
            meta.get("decoded_height"),
            meta.get("regions_prepared"),
            len(lines),
            mean_conf,
            meta["ocr_duration_ms"],
        )
        return lines, mean_conf, meta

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

        normalized = text.replace("°", "° ").replace("º", "° ")
        # Handle OCR misreading degree symbol as 'o' or '*' right after decimal digits (e.g., 15.836633o -> 15.836633°)
        normalized = re.sub(r"(\d\.\d{2,10})[oO\*](?=[\s,;]|$)", r"\1° ", normalized)
        normalized = re.sub(r"\bl[0o]ng(?:itude)?\b", "Long", normalized, flags=re.IGNORECASE)

        # 1. Explicit Lat / Lon labels (most common in GPS Map Camera)
        lat_match = re.search(
            r"(?:lat(?:itude)?)\s*[:=\.\-]?\s*([+-]?\d{1,2}(?:\.\d{2,12}))\s*°?\s*([NS])?",
            normalized,
            flags=re.IGNORECASE,
        )
        lon_match = re.search(
            r"(?:lon(?:g(?:itude)?)?|lng)\s*[:=\.\-]?\s*([+-]?\d{1,3}(?:\.\d{2,12}))\s*°?\s*([EW])?",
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

        # 3. Unlabeled decimal coordinate pair e.g. "15.83633, 80.368077"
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
        labeled = re.search(r"(?:pin(?:\s*code)?|postal(?:\s*code)?|zip)\s*[:\-]?\s*(\d{5,6})\b", text, flags=re.IGNORECASE)
        if labeled:
            return labeled.group(1)
        for line in text.splitlines():
            cleaned = re.sub(r"\d+\.\d+", " ", line)
            m = re.search(r"\b([1-8]\d{5})\b", cleaned)
            if m:
                return m.group(1)
        return None

    @staticmethod
    def parse_capture_datetime(text: str) -> Optional[str]:
        """Extracts printed capture date & time stamps such as '12/09/2024 09:45 AM' or '2024-09-12 09:45:00'."""
        if not text:
            return None
        patterns = [
            r"\b(\d{4}[-/:]\d{2}[-/:]\d{2}\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\b",
            r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?)\b",
            r"\b(\d{4}[-/:]\d{2}[-/:]\d{2})\b",
            r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{4})\b",
        ]
        for pat in patterns:
            m = re.search(pat, text, flags=re.IGNORECASE)
            if m:
                return " ".join(m.group(1).split())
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

        cleaned_parts: List[str] = []
        for cand in address_candidates:
            c = cand
            if plus_code:
                c = re.sub(rf"\b{re.escape(plus_code)}\b[\s,]*", "", c, flags=re.IGNORECASE).strip(" ,")
            if c and c.lower() not in {p.lower() for p in cleaned_parts}:
                cleaned_parts.append(c)

        full_address = ", ".join(cleaned_parts) if cleaned_parts else None
        if full_address:
            full_address = re.sub(r"\s*,\s*", ", ", full_address).strip(" ,")

        all_tokens: List[str] = []
        if full_address:
            for tok in full_address.split(","):
                t = tok.strip()
                if pincode:
                    t = re.sub(rf"\b{re.escape(pincode)}\b", "", t).strip()
                if t:
                    all_tokens.append(t)

        non_admin_tokens: List[str] = []
        for tok in all_tokens:
            low = tok.lower()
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

        if non_admin_tokens:
            for tok in non_admin_tokens:
                vm = re.search(r"(?:village|town|city)\s*[:\-]?\s*(.+)", tok, flags=re.IGNORECASE)
                if vm:
                    village = vm.group(1).strip()
                    break
            if village is None:
                text_tokens = [t for t in non_admin_tokens if not re.fullmatch(r"[\d\s\-]+", t)]
                if len(text_tokens) >= 2 and district is None and state is not None:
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
        capture_dt = self.parse_capture_datetime(raw_text)
        addr_info = self.parse_address_components(lines, plus_code, pincode)

        return {
            "latitude": lat,
            "longitude": lon,
            "plus_code": plus_code,
            "pincode": pincode,
            "capture_datetime": capture_dt,
            "address": addr_info.get("address"),
            "village": addr_info.get("village"),
            "district": addr_info.get("district"),
            "state": addr_info.get("state"),
            "country": addr_info.get("country"),
            "confidence": ocr_confidence,
            "raw_text": raw_text,
        }

    def extract_from_image_bytes(self, image_bytes: bytes) -> Dict[str, Any]:
        """Runs cross-platform OCR on image bytes and returns parsed structured location fields + diagnostics."""
        lines, mean_conf, diag_meta = self.run_ocr(image_bytes)
        raw_text = "\n".join(lines)
        parsed = self.parse_text_block(raw_text, ocr_confidence=mean_conf)
        parsed["ocr_diagnostics"] = diag_meta
        parsed["ocr_error"] = diag_meta.get("ocr_error")
        parsed["ocr_available"] = bool(diag_meta.get("ocr_available", False))
        logger.info(
            "[OCR-LOCATION] lines=%s, conf=%s, lat=%s, lon=%s, plus_code=%s, pincode=%s, capture_dt=%s, address=%s",
            len(lines),
            mean_conf,
            parsed["latitude"],
            parsed["longitude"],
            parsed["plus_code"],
            parsed["pincode"],
            parsed["capture_datetime"],
            parsed["address"],
        )
        return parsed


ocr_service = OCRLocationService()
