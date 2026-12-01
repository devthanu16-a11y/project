import math
from typing import Dict, Any, Tuple

class GPSService:
    """
    Geo-location service for spatial analysis and coordinate mapping.
    Uses Haversine spherical distance calculation.
    """
    EARTH_RADIUS_KM = 6371.0088

    @classmethod
    def validate_coordinates(cls, lat: float, lon: float) -> bool:
        return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0

    @classmethod
    def calculate_distance_km(cls, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """
        Calculates great-circle distance between two points on Earth in kilometers.
        """
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)

        a = math.sin(delta_phi / 2.0) ** 2 + \
            math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
        c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))

        return round(cls.EARTH_RADIUS_KM * c, 2)

    @classmethod
    def get_bounding_box(cls, lat: float, lon: float, radius_km: float) -> Dict[str, float]:
        """
        Calculates bounding coordinates for spatial querying.
        """
        lat_change = radius_km / cls.EARTH_RADIUS_KM * (180.0 / math.pi)
        lon_change = (radius_km / cls.EARTH_RADIUS_KM * (180.0 / math.pi)) / math.cos(math.radians(lat))
        return {
            "min_lat": round(lat - lat_change, 6),
            "max_lat": round(lat + lat_change, 6),
            "min_lon": round(lon - lon_change, 6),
            "max_lon": round(lon + lon_change, 6)
        }

gps_service = GPSService()
