import logging
from typing import Dict, Any, Optional, Union, Tuple
from PIL import Image, ExifTags
import io
from datetime import datetime

logger = logging.getLogger("plant_disease_exif")

class GPSMetadataMissingError(Exception):
    """Raised when an uploaded plant image lacks valid embedded GPS metadata."""
    pass

class InvalidGPSCoordinatesError(Exception):
    """Raised when GPS coordinates exist in metadata but exceed valid geographic ranges."""
    pass

class EXIFService:
    """
    Robust service for extracting and validating GPS coordinates and capture timestamps
    from image metadata, supporting JPEG, JPG, and PNG image formats across manufacturers (Android, iOS, DSLR).
    Uses Pillow and standard metadata structures (EXIF GPS IFD tag pointer 34853 / ExifTags.IFD.GPSInfo, PNG eXIf chunk).
    Supports optional GPS metadata extraction: if GPS is absent and require_gps=False, returns has_gps=False
    allowing seamless fallback to user manual location input.
    """

    GPS_IFD_TAG_POINTER = getattr(ExifTags.IFD, "GPSInfo", 34853)
    SUPPORTED_FORMATS = {"JPEG", "JPG", "MPO", "PNG"}

    @staticmethod
    def _parse_rational_value(val: Any) -> float:
        if hasattr(val, 'numerator') and hasattr(val, 'denominator'):
            den = float(val.denominator)
            return float(val.numerator) / den if den != 0.0 else float(val.numerator)
        if isinstance(val, (tuple, list)):
            if len(val) == 2:
                den = float(val[1])
                return float(val[0]) / den if den != 0.0 else float(val[0])
            elif len(val) == 1:
                return float(val[0])
        return float(val)

    @classmethod
    def _convert_gps_to_decimal(cls, coord_raw: Any, ref: Any) -> Tuple[float, str]:
        if isinstance(coord_raw, (int, float)):
            dec = float(coord_raw)
        elif isinstance(coord_raw, (tuple, list)):
            if len(coord_raw) == 3:
                deg = cls._parse_rational_value(coord_raw[0])
                minutes = cls._parse_rational_value(coord_raw[1])
                seconds = cls._parse_rational_value(coord_raw[2])
                dec = deg + (minutes / 60.0) + (seconds / 3600.0)
            elif len(coord_raw) == 2:
                deg = cls._parse_rational_value(coord_raw[0])
                minutes = cls._parse_rational_value(coord_raw[1])
                dec = deg + (minutes / 60.0)
            elif len(coord_raw) == 1:
                dec = cls._parse_rational_value(coord_raw[0])
            else:
                raise ValueError(f"Unexpected GPS coordinate elements: {coord_raw}")
        else:
            dec = cls._parse_rational_value(coord_raw)

        ref_str = ""
        if isinstance(ref, bytes):
            ref_str = ref.decode("latin1", errors="ignore").replace("\x00", "").strip().upper()
        elif ref is not None:
            ref_str = str(ref).replace("\x00", "").strip().upper()

        if ref_str in {"S", "W"}:
            dec = -abs(dec)
        elif ref_str in {"N", "E"}:
            dec = abs(dec)

        return dec, ref_str

    @classmethod
    def extract_geotag(
        cls,
        image_bytes: bytes,
        filename: str = "unknown",
        content_type: str = "image/jpeg",
        require_gps: bool = True
    ) -> Dict[str, Any]:
        """
        Validates actual image format (JPEG, JPG, PNG) and inspects embedded GPS metadata using Pillow.
        If require_gps=True and GPS is missing, raises GPSMetadataMissingError.
        If require_gps=False and GPS is missing, returns structured dict with has_gps=False,
        allowing the workflow to prompt the user for manual location confirmation.
        """
        detected_format = "UNKNOWN"
        has_exif = False
        has_gps_ifd = False
        extracted_lat: Optional[float] = None
        extracted_lon: Optional[float] = None

        # 1. Format inspection via Pillow
        try:
            img = Image.open(io.BytesIO(image_bytes))
            detected_format = (img.format or "UNKNOWN").upper()
        except Exception as e:
            logger.error(f"[GPS-DIAG] Failed to open image bytes: filename={filename}, mime={content_type}, error={e}")
            raise ValueError("Invalid image format. Supported formats are JPEG, JPG and PNG with embedded GPS metadata.")

        if detected_format not in cls.SUPPORTED_FORMATS:
            logger.warning(f"[FORMAT-REJECTED] Filename: {filename} | Detected Format: {detected_format}")
            raise ValueError("Invalid image format. Supported formats are JPEG, JPG and PNG with embedded GPS metadata.")

        # Extract capture timestamp if present in EXIF even without GPS
        capture_dt = None
        exif = img.getexif()
        if exif:
            has_exif = True
            dt_raw = exif.get(36867) or exif.get(306)
            if dt_raw:
                try:
                    clean_dt = str(dt_raw).strip()
                    parsed = datetime.strptime(clean_dt, "%Y:%m:%d %H:%M:%S")
                    capture_dt = parsed.isoformat()
                except Exception:
                    capture_dt = str(dt_raw)

        # 2. Read GPS IFD using EXIF GPS tag pointer (34853)
        gps_info: Dict[Any, Any] = {}
        if exif is not None and len(exif) > 0:
            try:
                gps_ifd = exif.get_ifd(cls.GPS_IFD_TAG_POINTER)
                if gps_ifd:
                    gps_info = dict(gps_ifd)
            except Exception as e:
                logger.debug(f"[GPS-DIAG] exif.get_ifd(34853) lookup note: {e}")

            if not gps_info:
                raw_tag = exif.get(cls.GPS_IFD_TAG_POINTER)
                if isinstance(raw_tag, dict):
                    gps_info = raw_tag

        # Fallback for PNG or encoders storing raw 'exif' chunk in img.info
        if not gps_info and hasattr(img, 'info') and 'exif' in img.info:
            try:
                e = Image.Exif()
                e.load(img.info['exif'])
                if len(e) > 0:
                    has_exif = True
                    gps_ifd = e.get_ifd(cls.GPS_IFD_TAG_POINTER)
                    if gps_ifd:
                        gps_info = dict(gps_ifd)
            except Exception as e:
                logger.debug(f"[GPS-DIAG] img.info['exif'] lookup note: {e}")

        # Fallback to legacy _getexif()
        if not gps_info and hasattr(img, '_getexif'):
            try:
                raw_legacy = img._getexif()
                if raw_legacy and isinstance(raw_legacy, dict):
                    has_exif = True
                    if cls.GPS_IFD_TAG_POINTER in raw_legacy and isinstance(raw_legacy[cls.GPS_IFD_TAG_POINTER], dict):
                        gps_info = raw_legacy[cls.GPS_IFD_TAG_POINTER]
            except Exception as e:
                logger.debug(f"[GPS-DIAG] legacy _getexif lookup note: {e}")

        has_gps_ifd = bool(gps_info)

        # Handle Missing GPS Metadata
        if not has_gps_ifd:
            next_step = "Rejecting strict EXIF request." if require_gps else "Proceeding to OCR fallback."
            logger.info(
                f"[LOCATION-INFO] GPS Metadata Absent | Filename: {filename} | Format: {detected_format} | "
                f"EXIF: {has_exif} | {next_step}"
            )
            if require_gps:
                raise GPSMetadataMissingError(
                    "GPS location metadata not found. Please upload an image containing embedded location information."
                )
            return {
                "has_gps": False,
                "latitude": None,
                "longitude": None,
                "latitude_ref": None,
                "longitude_ref": None,
                "capture_datetime": capture_dt,
                "detected_format": detected_format,
                "location_source": "user_manual",
                "is_valid": True,
                "validation_status": "missing_gps",
                "message": "GPS location metadata not found. Please confirm observation location manually."
            }

        # 3. Extract latitude, longitude and reference directions
        lat_ref = gps_info.get(1) or gps_info.get("GPSLatitudeRef") or gps_info.get(getattr(ExifTags.GPS, "GPSLatitudeRef", 1))
        lat_raw = gps_info.get(2) or gps_info.get("GPSLatitude") or gps_info.get(getattr(ExifTags.GPS, "GPSLatitude", 2))
        lon_ref = gps_info.get(3) or gps_info.get("GPSLongitudeRef") or gps_info.get(getattr(ExifTags.GPS, "GPSLongitudeRef", 3))
        lon_raw = gps_info.get(4) or gps_info.get("GPSLongitude") or gps_info.get(getattr(ExifTags.GPS, "GPSLongitude", 4))

        if lat_raw is None or lat_ref is None or lon_raw is None or lon_ref is None:
            if require_gps:
                raise GPSMetadataMissingError(
                    "GPS location metadata not found. Please upload an image containing embedded location information."
                )
            return {
                "has_gps": False,
                "latitude": None,
                "longitude": None,
                "latitude_ref": None,
                "longitude_ref": None,
                "capture_datetime": capture_dt,
                "detected_format": detected_format,
                "location_source": "user_manual",
                "is_valid": True,
                "validation_status": "missing_gps",
                "message": "GPS location metadata not found. Please confirm observation location manually."
            }

        # 4. Convert coordinates to decimal degrees
        try:
            latitude, clean_lat_ref = cls._convert_gps_to_decimal(lat_raw, lat_ref)
            longitude, clean_lon_ref = cls._convert_gps_to_decimal(lon_raw, lon_ref)
            extracted_lat = round(latitude, 6)
            extracted_lon = round(longitude, 6)
        except Exception as e:
            logger.error(f"[GPS-DIAG] Coordinate conversion failure: {e}")
            raise InvalidGPSCoordinatesError(f"Invalid GPS coordinates format: {str(e)}")

        # 5. Validate coordinate ranges (-90 to 90, -180 to 180)
        if not (-90.0 <= extracted_lat <= 90.0 and -180.0 <= extracted_lon <= 180.0):
            raise InvalidGPSCoordinatesError(
                f"Invalid GPS coordinates: Latitude must be between -90 and 90, Longitude between -180 and 180. Extracted: ({extracted_lat}, {extracted_lon})"
            )

        # Reject null coordinates (0.0, 0.0)
        if abs(extracted_lat) < 0.0001 and abs(extracted_lon) < 0.0001:
            raise InvalidGPSCoordinatesError(
                "Invalid GPS coordinates: Zero coordinates (0.0, 0.0) are not a valid agricultural location."
            )

        # GPS Datestamp fallback if capture_dt wasn't found in EXIF
        if not capture_dt:
            gps_date = gps_info.get(29) or gps_info.get("GPSDateStamp")
            if gps_date:
                capture_dt = str(gps_date)

        logger.info(
            f"[GPS-DIAGNOSTIC-SUCCESS]\n"
            f"  - Filename: {filename}\n"
            f"  - Format: {detected_format}\n"
            f"  - Latitude: {extracted_lat}° ({clean_lat_ref})\n"
            f"  - Longitude: {extracted_lon}° ({clean_lon_ref})\n"
            f"  - Location Source: image_exif\n"
            f"  - Capture DateTime: {capture_dt}"
        )

        return {
            "has_gps": True,
            "latitude": extracted_lat,
            "longitude": extracted_lon,
            "latitude_ref": clean_lat_ref,
            "longitude_ref": clean_lon_ref,
            "capture_datetime": capture_dt,
            "detected_format": detected_format,
            "location_source": "image_exif",
            "is_valid": True,
            "validation_status": "verified",
            "message": "GPS metadata verified successfully from EXIF."
        }

exif_service = EXIFService()
