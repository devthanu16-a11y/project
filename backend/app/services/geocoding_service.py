import httpx
import logging
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

class GeocodingService:
    """
    Geocoding and Reverse Geocoding service using OpenStreetMap Nominatim.
    Converts coordinates to Village, City, District, State, Country.
    """
    NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse"
    NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
    USER_AGENT = "GeoMultimodalPlantDiseaseAI/1.0 (academic-agricultural-monitoring)"

    async def reverse_geocode(self, lat: float, lon: float) -> Dict[str, Any]:
        """
        Resolves decimal coordinates into administrative location components:
        Village, City, District, State, Country.
        """
        params = {
            "lat": lat,
            "lon": lon,
            "format": "jsonv2",
            "addressdetails": 1,
            "zoom": 14
        }
        headers = {"User-Agent": self.USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                res = await client.get(self.NOMINATIM_REVERSE_URL, params=params, headers=headers)
                if res.status_code == 200:
                    data = res.json()
                    addr = data.get("address", {})
                    
                    village = (
                        addr.get("village") or 
                        addr.get("hamlet") or 
                        addr.get("suburb") or 
                        addr.get("neighbourhood") or 
                        ""
                    )
                    city = (
                        addr.get("city") or 
                        addr.get("town") or 
                        addr.get("municipality") or 
                        ""
                    )
                    district = (
                        addr.get("state_district") or 
                        addr.get("county") or 
                        addr.get("district") or 
                        ""
                    )
                    state = addr.get("state") or addr.get("province") or addr.get("region") or ""
                    country = addr.get("country") or ""
                    pincode = addr.get("postcode") or ""
                    display_name = data.get("display_name") or f"{lat:.4f}, {lon:.4f}"

                    return {
                        "village": village,
                        "city": city,
                        "district": district,
                        "state": state,
                        "country": country,
                        "pincode": pincode,
                        "display_name": display_name,
                        "latitude": lat,
                        "longitude": lon,
                        "raw_address": addr,
                        "geocoded": True,
                    }
        except Exception as e:
            logger.warning(f"Reverse geocode remote call failed: {e}")

        # Offline fallback: return empty administrative strings rather than fabricating country/city
        return {
            "village": "",
            "city": "",
            "district": "",
            "state": "",
            "country": "",
            "pincode": "",
            "display_name": f"Coordinates: {lat:.4f}° N, {lon:.4f}° E",
            "latitude": lat,
            "longitude": lon,
            "raw_address": {},
            "geocoded": False,
        }

    async def search_location(self, query: str) -> List[Dict[str, Any]]:
        """
        Forward geocoding search for autocomplete / location lookup.
        """
        if not query or len(query.strip()) < 2:
            return []

        params = {
            "q": query.strip(),
            "format": "jsonv2",
            "addressdetails": 1,
            "limit": 5
        }
        headers = {"User-Agent": self.USER_AGENT}

        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                res = await client.get(self.NOMINATIM_SEARCH_URL, params=params, headers=headers)
                if res.status_code == 200:
                    results = []
                    for item in res.json():
                        addr = item.get("address", {})
                        results.append({
                            "display_name": item.get("display_name"),
                            "latitude": float(item.get("lat")),
                            "longitude": float(item.get("lon")),
                            "village": addr.get("village") or addr.get("hamlet") or "",
                            "city": addr.get("city") or addr.get("town") or "",
                            "district": addr.get("state_district") or addr.get("county") or "",
                            "state": addr.get("state") or "",
                            "country": addr.get("country") or "",
                            "pincode": addr.get("postcode") or "",
                        })
                    return results
        except Exception as e:
            logger.warning(f"Location search remote query failed: {e}")

        return []

geocoding_service = GeocodingService()
