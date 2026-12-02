import gc
import importlib.util
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..core.config import settings

logger = logging.getLogger("plant_disease_ocr")

try:
    import pytesseract
    from pytesseract import Output as TesseractOutput
    PYTESSERACT_IMPORTED = True
except Exception as _pyt_err:
    pytesseract = None
    TesseractOutput = None
    PYTESSERACT_IMPORTED = False
    logger.warning(f"pytesseract import unavailable: {_pyt_err}")

# Check availability without eagerly importing onnxruntime (~55 MB RSS) unless needed
RAPIDOCR_SPEC_AVAILABLE = importlib.util.find_spec("rapidocr_onnxruntime") is not None

# Serialize heavy OCR execution on memory-constrained (512 MB) instances
_OCR_SEMAPHORE = threading.Semaphore(1)
_OCR_EXEC_TIMEOUT_SEC = 15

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
    Memory-efficient cross-platform OCR & GPS address parser (Windows & Linux/Render 512 MB).
    Processes one bounded crop at a time using Pillow context managers and releases
    temporary arrays immediately so peak RSS stays within Render's 512 MB container limit.

    Engine priority:
      1. Tesseract OCR (external subprocess ~35 MB peak, 0 MB resident RAM) when installed
      2. RapidOCR (lazy-imported pure-Python ONNX fallback when Tesseract is absent)
      3. Cached EasyOCR (when local ~/.EasyOCR/model weights are present)
      4. Windows native OCR (Windows.Media.Ocr fallback on local Windows)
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

        rapidocr_available = RAPIDOCR_SPEC_AVAILABLE and not self._rapid_init_failed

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

        any_available = tesseract_available or rapidocr_available or easyocr_cached or win_ocr_available
        primary_engine = (
            "tesseract"
            if tesseract_available
            else (
                "rapidocr"
                if rapidocr_available
                else ("easyocr" if easyocr_cached else ("windows_ocr" if win_ocr_available else "unavailable"))
            )
        )

        diag = {
            "ocr_available": any_available,
            "primary_engine": primary_engine,
            "tesseract_available": tesseract_available,
            "tesseract_cmd": tesseract_cmd,
            "tesseract_version": tesseract_version,
            "eng_traineddata_available": eng_available,
            "tesseract_languages": languages,
            "rapidocr_available": rapidocr_available,
            "easyocr_cached": easyocr_cached,
            "windows_ocr_available": win_ocr_available,
            "pytesseract_installed": PYTESSERACT_IMPORTED,
        }
        self._diagnostics_cache = diag
        logger.info(
            "[OCR-STARTUP-DIAG] available=%s, primary=%s, tesseract=%s (version=%s, eng=%s), rapidocr=%s, easyocr_cached=%s, windows_ocr=%s",
            any_available,
            primary_engine,
            tesseract_available,
            tesseract_version,
            eng_available,
            rapidocr_available,
            easyocr_cached,
            win_ocr_available,
        )
        return dict(diag)

    def _get_rapidocr_engine(self):
        if self._rapid_engine is not None:
            return self._rapid_engine
        if self._rapid_init_failed or not RAPIDOCR_SPEC_AVAILABLE:
            return None
        try:
            from rapidocr_onnxruntime import RapidOCR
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
        """Runs Tesseract OCR cleanly via bounded-timeout subprocess without writing permanent files."""
        if not PYTESSERACT_IMPORTED:
            return [], []

        if len(region.shape) == 3:
            rgb_or_gray = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
        else:
            rgb_or_gray = region

        lines_out: List[str] = []
        confs_out: List[float] = []
        try:
            for psm in ("--oem 3 --psm 6", "--oem 3 --psm 11"):
                data = pytesseract.image_to_data(
                    rgb_or_gray,
                    lang="eng",
                    config=psm,
                    timeout=_OCR_EXEC_TIMEOUT_SEC,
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

                if lines_out:
                    lat_tmp, lon_tmp = OCRLocationService.parse_coordinates("\n".join(lines_out))
                    if lat_tmp is not None and lon_tmp is not None:
                        break
        finally:
            del rgb_or_gray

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
    def _pil_to_bgr(pil_crop: Image.Image) -> np.ndarray:
        """Converts a small Pillow crop cleanly (handling alpha) to BGR numpy array."""
        if pil_crop.mode in ("RGBA", "LA") or (
            pil_crop.mode == "P" and "transparency" in pil_crop.info
        ):
            with pil_crop.convert("RGBA") as rgba:
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                arr = np.asarray(bg, dtype=np.uint8)
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                bg.close()
                return bgr
        if pil_crop.mode != "RGB":
            with pil_crop.convert("RGB") as rgb:
                return cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        return cv2.cvtColor(np.asarray(pil_crop, dtype=np.uint8), cv2.COLOR_RGB2BGR)

    @classmethod
    def _decode_image_from_bytes(cls, image_bytes: bytes) -> Tuple[np.ndarray, str, Tuple[int, int]]:
        """
        Decodes PNG/JPEG bytes in memory using Pillow + EXIF orientation normalization
        (bounded to max 1600px to keep RAM well under 512 MB).
        """
        with Image.open(io.BytesIO(image_bytes)) as pil_img:
            detected_format = (pil_img.format or "UNKNOWN").upper()
            pil_oriented = ImageOps.exif_transpose(pil_img)
            try:
                w, h = pil_oriented.size
                if max(w, h) > 1600:
                    scale = 1600.0 / float(max(w, h))
                    pil_oriented = pil_oriented.resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.BILINEAR,
                    )
                    w, h = pil_oriented.size
                bgr_img = cls._pil_to_bgr(pil_oriented)
                return bgr_img, detected_format, (w, h)
            finally:
                if pil_oriented is not pil_img:
                    pil_oriented.close()

    @classmethod
    def _iter_targeted_crops(
        cls,
        image_bytes: bytes,
        prefer_inverted_first: bool = False,
    ) -> Iterator[Tuple[str, np.ndarray, Dict[str, Any]]]:
        """
        Streams one small cropped numpy array at a time from a Pillow context manager:
          1. Lower GPS overlay crop (bottom 45%) upscaled cleanly to ~1400px width
          2. High-contrast inverted lower crop (for white text on dark translucent strips)
          3. Controlled fallback: top 30% banner or bounded 1024px full image
        Never holds multiple full-resolution arrays in memory simultaneously.
        """
        file_size_kb = round(len(image_bytes) / 1024.0, 1)
        with Image.open(io.BytesIO(image_bytes)) as raw_img:
            detected_format = (raw_img.format or "UNKNOWN").upper()
            orig_w, orig_h = raw_img.size
            oriented = ImageOps.exif_transpose(raw_img)
            try:
                w, h = oriented.size
                # Downscale giant phone photos (>1600px) immediately in Pillow before cropping
                if max(w, h) > 1600:
                    scale = 1600.0 / float(max(w, h))
                    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                    resized_pil = oriented.resize(new_size, Image.Resampling.BILINEAR)
                    if oriented is not raw_img:
                        oriented.close()
                    oriented = resized_pil
                    w, h = oriented.size

                base_meta = {
                    "detected_format": detected_format,
                    "file_size_kb": file_size_kb,
                    "orig_width": orig_w,
                    "orig_height": orig_h,
                    "decoded_width": w,
                    "decoded_height": h,
                }
                logger.info(
                    "[OCR-PREPROCESS] format=%s size_kb=%.1f orig=%dx%d working=%dx%d",
                    detected_format,
                    file_size_kb,
                    orig_w,
                    orig_h,
                    w,
                    h,
                )

                # Crop 1: Lower 45% GPS overlay region
                bh_start = int(h * 0.55)
                with oriented.crop((0, bh_start, w, h)) as bottom_pil:
                    cw, ch = bottom_pil.size
                    if cw < 1400:
                        scale_b = min(2.0, 1400.0 / max(1, cw))
                        up_pil = bottom_pil.resize(
                            (max(1, int(cw * scale_b)), max(1, int(ch * scale_b))),
                            Image.Resampling.BICUBIC,
                        )
                        bottom_bgr = cls._pil_to_bgr(up_pil)
                        up_pil.close()
                    else:
                        bottom_bgr = cls._pil_to_bgr(bottom_pil)

                crop_h, crop_w = bottom_bgr.shape[:2]
                gray = cv2.cvtColor(bottom_bgr, cv2.COLOR_BGR2GRAY)
                is_dark_overlay = float(np.mean(gray)) < 135.0

                if prefer_inverted_first and is_dark_overlay:
                    inverted = cv2.bitwise_not(gray)
                    _, sharp_bw = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    inv_bgr = cv2.cvtColor(sharp_bw, cv2.COLOR_GRAY2BGR)
                    del inverted, sharp_bw, gray
                    yield ("bottom_inverted", inv_bgr, {**base_meta, "crop_dims": f"{crop_w}x{crop_h}"})
                    yield ("bottom_color", bottom_bgr, {**base_meta, "crop_dims": f"{crop_w}x{crop_h}"})
                else:
                    yield ("bottom_color", bottom_bgr, {**base_meta, "crop_dims": f"{crop_w}x{crop_h}"})
                    if is_dark_overlay:
                        inverted = cv2.bitwise_not(gray)
                        _, sharp_bw = cv2.threshold(inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        inv_bgr = cv2.cvtColor(sharp_bw, cv2.COLOR_GRAY2BGR)
                        del inverted, sharp_bw, gray
                        yield ("bottom_inverted", inv_bgr, {**base_meta, "crop_dims": f"{crop_w}x{crop_h}"})
                    else:
                        del gray

                # Crop 2: Controlled fallback - top 30% banner (for top-stamped camera overlays)
                th_end = max(1, int(h * 0.30))
                with oriented.crop((0, 0, w, th_end)) as top_pil:
                    top_bgr = cls._pil_to_bgr(top_pil)
                th, tw = top_bgr.shape[:2]
                yield ("top_banner", top_bgr, {**base_meta, "crop_dims": f"{tw}x{th}"})

                # Crop 3: Controlled bounded full-image fallback (<= 1000px max dim)
                if max(w, h) > 1000:
                    f_scale = 1000.0 / float(max(w, h))
                    with oriented.resize(
                        (max(1, int(w * f_scale)), max(1, int(h * f_scale))),
                        Image.Resampling.BILINEAR,
                    ) as full_pil:
                        full_bgr = cls._pil_to_bgr(full_pil)
                else:
                    full_bgr = cls._pil_to_bgr(oriented)
                fh, fw = full_bgr.shape[:2]
                yield ("bounded_full", full_bgr, {**base_meta, "crop_dims": f"{fw}x{fh}"})
            finally:
                if oriented is not raw_img:
                    oriented.close()

    def run_ocr(self, image_bytes: bytes) -> Tuple[List[str], float, Dict[str, Any]]:
        """
        Runs memory-bounded OCR on targeted image crops one at a time,
        returning deduplicated text lines, mean confidence, and structured diagnostics.
        """
        t0 = time.perf_counter()
        diag = self.get_diagnostics()
        meta: Dict[str, Any] = {
            "ocr_available": diag["ocr_available"],
            "engine_used": diag["primary_engine"],
            "engine_version": diag.get("tesseract_version"),
            "language_available": (
                diag.get("eng_traineddata_available")
                or diag.get("rapidocr_available")
                or diag.get("easyocr_cached")
                or diag.get("windows_ocr_available")
            ),
            "ocr_error": None,
        }

        if not diag["ocr_available"]:
            meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["ocr_error"] = (
                "Text recognition engine is currently unavailable on the server. "
                "Please enter the observation location manually."
            )
            logger.error("[OCR-ENGINE-MISSING] No OCR engine available: %s", diag)
            return [], 0.0, meta

        acquired = _OCR_SEMAPHORE.acquire(timeout=20.0)
        if not acquired:
            meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            meta["ocr_error"] = "Text recognition is busy with another image. Please try again or enter location manually."
            logger.warning("[OCR-TIMEOUT] Semaphore acquisition timed out after 20s")
            return [], 0.0, meta

        seen_normalized = set()
        lines: List[str] = []
        confidences: List[float] = []
        regions_processed = 0

        try:
            rapid_engine = self._get_rapidocr_engine() if (not diag["tesseract_available"] and diag.get("rapidocr_available")) else None
            reader = self._get_easyocr_reader() if (not diag["tesseract_available"] and rapid_engine is None) else None

            for region_name, region, crop_meta in self._iter_targeted_crops(
                image_bytes,
                prefer_inverted_first=diag["tesseract_available"],
            ):
                regions_processed += 1
                meta.update(crop_meta)
                try:
                    if diag["tesseract_available"]:
                        t_lines, t_confs = self._run_tesseract_ocr(region)
                        for clean, conf in zip(t_lines, t_confs):
                            norm = clean.lower()
                            if norm not in seen_normalized:
                                seen_normalized.add(norm)
                                lines.append(clean)
                                confidences.append(float(conf))
                    elif rapid_engine is not None:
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
                except Exception as e:
                    logger.warning("[OCR-REGION-WARN] region=%s failed cleanly: %s", region_name, e)
                    logger.debug(traceback.format_exc())
                finally:
                    # Release crop array immediately before next crop
                    del region
                    gc.collect()

                # Stop immediately once coordinates are found in bottom overlay
                if lines:
                    lat_tmp, lon_tmp = self.parse_coordinates("\n".join(lines))
                    if lat_tmp is not None and lon_tmp is not None:
                        logger.info("[OCR-EARLY-EXIT] Extracted coordinates from crop=%s", region_name)
                        break

                # Enforce overall OCR wall-clock guard (25s) so Render worker never hangs
                if (time.perf_counter() - t0) > 25.0:
                    logger.warning("[OCR-TIMEOUT] Stopping fallback passes after 25s wall-clock limit")
                    break
        except Exception as e:
            meta["ocr_error"] = "Unable to decode uploaded image for text recognition."
            logger.exception("[OCR-EXEC-ERROR] Image OCR processing failed: %s", e)
        finally:
            if os.getenv("RENDER") or settings.ENVIRONMENT == "production":
                self._rapid_engine = None
                self._reader = None
            _OCR_SEMAPHORE.release()
            gc.collect()

        mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0
        meta["ocr_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        meta["regions_prepared"] = regions_processed
        meta["lines_extracted"] = len(lines)
        logger.info(
            "[OCR-EXEC] engine=%s format=%s crop=%s regions=%s lines=%s conf=%s duration_ms=%s",
            meta["engine_used"],
            meta.get("detected_format"),
            meta.get("crop_dims"),
            regions_processed,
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
        """Runs memory-bounded OCR on image bytes and returns parsed structured location fields + diagnostics."""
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
