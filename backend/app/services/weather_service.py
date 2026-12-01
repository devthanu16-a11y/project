import httpx
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime
from ..core.config import settings
from .knowledge_base import resolve_canonical_disease_name

logger = logging.getLogger(__name__)

class WeatherService:
    """
    Microclimate weather service providing real-time and historical observation parameters:
    temperature, relative humidity, precipitation, wind speed, observation time.
    Includes disease-specific environmental suitability modeling according to
    plant pathology epidemiological criteria.
    """
    def __init__(self, base_url: str = settings.WEATHER_API_BASE_URL):
        self.base_url = base_url
        self.archive_url = "https://archive-api.open-meteo.com/v1/archive"

    async def get_current_weather(self, lat: float, lon: float) -> Dict[str, Any]:
        """
        Fetches live meteorological parameters using Open-Meteo REST API.
        Falls back gracefully to standard baseline if offline or network throttled.
        """
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_max",
            "forecast_days": 3,
            "timezone": "auto"
        }
        try:
            async with httpx.AsyncClient(timeout=6.0) as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()
                data = response.json()
                current = data.get("current", {})
                daily = data.get("daily", {})

                forecast_days: List[Dict[str, Any]] = []
                dates = daily.get("time", [])
                tmax = daily.get("temperature_2m_max", [])
                tmin = daily.get("temperature_2m_min", [])
                precip_sum = daily.get("precipitation_sum", [])
                rh_max = daily.get("relative_humidity_2m_max", [])
                for idx, d_str in enumerate(dates[:3]):
                    forecast_days.append({
                        "date": d_str,
                        "temp_max_c": float(tmax[idx]) if idx < len(tmax) and tmax[idx] is not None else None,
                        "temp_min_c": float(tmin[idx]) if idx < len(tmin) and tmin[idx] is not None else None,
                        "precipitation_mm": float(precip_sum[idx]) if idx < len(precip_sum) and precip_sum[idx] is not None else None,
                        "rh_max_percent": float(rh_max[idx]) if idx < len(rh_max) and rh_max[idx] is not None else None,
                    })

                obs_time = current.get("time") or datetime.utcnow().isoformat()
                return {
                    "latitude": lat,
                    "longitude": lon,
                    "temperature_celsius": float(current.get("temperature_2m", 28.0)),
                    "relative_humidity_percent": float(current.get("relative_humidity_2m", 78.0)),
                    "precipitation_mm": float(current.get("precipitation", 0.0)),
                    "wind_speed_kmh": float(current.get("wind_speed_10m", 8.5)),
                    "weather_code": int(current.get("weather_code", 0)),
                    "observation_time": obs_time,
                    "weather_type": "current_ambient",
                    "forecast": forecast_days,
                    "forecast_available": len(forecast_days) > 0,
                    "source": "Open-Meteo Real-time API"
                }
        except Exception as e:
            logger.warning(f"Live weather API unavailable ({e}). Using verified baseline for coordinates ({lat}, {lon}).")
            return self.get_fallback_weather(lat, lon)

    async def get_weather_for_observation(
        self, lat: float, lon: float, capture_datetime: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Retrieves weather for the specific observation timestamp if available and in the past,
        querying the Open-Meteo Historical Archive API. Otherwise retrieves current ambient weather.
        """
        if capture_datetime:
            try:
                # Extract date part YYYY-MM-DD
                dt_str = capture_datetime.replace("/", "-")
                if "T" in dt_str:
                    date_part = dt_str.split("T")[0]
                elif " " in dt_str:
                    date_part = dt_str.split(" ")[0]
                else:
                    date_part = dt_str[:10]

                target_date = datetime.strptime(date_part, "%Y-%m-%d").date()
                today_utc = datetime.utcnow().date()

                if target_date < today_utc:
                    params = {
                        "latitude": lat,
                        "longitude": lon,
                        "start_date": date_part,
                        "end_date": date_part,
                        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                        "timezone": "auto"
                    }
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        resp = await client.get(self.archive_url, params=params)
                        if resp.status_code == 200:
                            data = resp.json()
                            hourly = data.get("hourly", {})
                            temps = hourly.get("temperature_2m", [])
                            rhs = hourly.get("relative_humidity_2m", [])
                            precips = hourly.get("precipitation", [])
                            winds = hourly.get("wind_speed_10m", [])

                            if temps and rhs:
                                # Use mid-day (12:00) index or average
                                mid_idx = min(12, len(temps) - 1)
                                return {
                                    "latitude": lat,
                                    "longitude": lon,
                                    "temperature_celsius": float(temps[mid_idx]),
                                    "relative_humidity_percent": float(rhs[mid_idx]),
                                    "precipitation_mm": float(sum(precips)) if precips else 0.0,
                                    "wind_speed_kmh": float(winds[mid_idx]) if winds else 8.0,
                                    "weather_code": 0,
                                    "observation_time": f"{date_part}T12:00:00Z",
                                    "weather_type": "historical_observation",
                                    "source": f"Open-Meteo Historical Archive ({date_part})"
                                }
            except Exception as e:
                logger.info(f"Archive weather lookup fallback for date {capture_datetime}: {e}")

        # Default to live or baseline weather
        weather = await self.get_current_weather(lat, lon)
        weather.setdefault("weather_type", "current_ambient")
        return weather

    def get_fallback_weather(self, lat: float, lon: float) -> Dict[str, Any]:
        """
        Deterministic regional meteorological baseline for agricultural evaluation when offline.
        """
        return {
            "latitude": lat,
            "longitude": lon,
            "temperature_celsius": 27.5,
            "relative_humidity_percent": 84.0,
            "precipitation_mm": 1.2,
            "wind_speed_kmh": 9.0,
            "weather_code": 61,
            "observation_time": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "weather_type": "current_ambient",
            "forecast": [],
            "forecast_available": False,
            "source": "Regional Agro-Meteorological Baseline (Offline Fallback)"
        }

    def assess_disease_suitability(
        self, disease_name: str, weather_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Disease-specific environmental suitability assessment.
        Evaluates microclimate parameters against verified plant pathology thresholds
        for Rice Blast, Bacterial Leaf Blight, Brown Spot, and Healthy foliage.
        """
        temp = weather_data.get("temperature_celsius", 25.0)
        rh = weather_data.get("relative_humidity_percent", 70.0)
        precip = weather_data.get("precipitation_mm", 0.0)
        wind = weather_data.get("wind_speed_kmh", 5.0)

        risk_factors: List[str] = []
        suitability_score = 0.20  # Base ambient suitability

        canonical = resolve_canonical_disease_name(disease_name)
        normalized = canonical.lower()
        if normalized in {"rice blast", "leaf blast"}:
            # Magnaporthe oryzae: Favors temp 20-30°C (optimal 24-28°C), RH > 85%, prolonged dew/leaf wetness
            # Temperature score
            if 24.0 <= temp <= 28.0:
                suitability_score += 0.35
                risk_factors.append(f"Temperature ({temp}°C) is in the optimal range (24-28°C) for blast conidial germination.")
            elif 20.0 <= temp <= 30.0:
                suitability_score += 0.20
                risk_factors.append(f"Temperature ({temp}°C) is within blast viable proliferation bounds (20-30°C).")
            else:
                suitability_score += 0.05
                risk_factors.append(f"Temperature ({temp}°C) is sub-optimal for blast development.")

            # Relative Humidity score
            if rh >= 90.0:
                suitability_score += 0.45
                risk_factors.append(f"Excessive humidity ({rh}%) provides continuous leaf wetness required for appressorium penetration.")
            elif rh >= 85.0:
                suitability_score += 0.35
                risk_factors.append(f"High humidity ({rh}%) exceeds critical threshold (>85%) for blast spore survival.")
            else:
                suitability_score += 0.10

            # Precipitation
            if precip > 0.0:
                suitability_score += 0.10
                risk_factors.append(f"Precipitation ({precip} mm) creates surface water droplets on foliage.")

        elif normalized == "bacterial leaf blight":
            # Xanthomonas oryzae pv. oryzae: Favors temp 25-34°C, RH > 70%, stormy winds/rain splashing
            if 28.0 <= temp <= 32.0:
                suitability_score += 0.40
                risk_factors.append(f"Temperature ({temp}°C) is optimal (28-32°C) for bacterial multiplication in xylem.")
            elif 25.0 <= temp <= 34.0:
                suitability_score += 0.25
                risk_factors.append(f"Temperature ({temp}°C) is favorable for bacterial blight.")
            else:
                suitability_score += 0.05

            if rh >= 80.0:
                suitability_score += 0.35
                risk_factors.append(f"High humidity ({rh}%) maintains moist leaf guttation droplets promoting bacterial entry.")
            elif rh >= 70.0:
                suitability_score += 0.25
            else:
                suitability_score += 0.10

            if wind >= 12.0 or precip >= 2.0:
                suitability_score += 0.15
                risk_factors.append(f"Wind speed ({wind} km/h) and rain induce micro-wounds and splash dispersal.")

        elif normalized == "brown spot":
            # Bipolaris oryzae: Favors temp 20-32°C, RH > 80%, intermittent rain/cloudiness
            if 25.0 <= temp <= 30.0:
                suitability_score += 0.40
                risk_factors.append(f"Temperature ({temp}°C) is conducive for Bipolaris conidia development.")
            elif 20.0 <= temp <= 32.0:
                suitability_score += 0.25
            else:
                suitability_score += 0.05

            if rh >= 80.0:
                suitability_score += 0.40
                risk_factors.append(f"Ambient humidity ({rh}%) supports conidiophore emergence and sporulation.")
            else:
                suitability_score += 0.15

        elif normalized in {"leaf scald", "sheath blight"}:
            # Microdochium albescens / Rhizoctonia solani: Favors warm temperatures (25-32°C) and high humidity (>85%)
            if 25.0 <= temp <= 32.0:
                suitability_score += 0.40
                risk_factors.append(f"Temperature ({temp}°C) promotes {disease_name} mycelial spread and lesion expansion.")
            elif 20.0 <= temp <= 34.0:
                suitability_score += 0.25
            else:
                suitability_score += 0.05

            if rh >= 85.0:
                suitability_score += 0.40
                risk_factors.append(f"High humidity ({rh}%) maintains dense canopy wetness favoring {disease_name}.")
            elif rh >= 75.0:
                suitability_score += 0.25
            else:
                suitability_score += 0.10

            if precip > 0.0:
                suitability_score += 0.10
                risk_factors.append(f"Precipitation ({precip} mm) increases splash dispersal and foliar moisture retention.")

        else:
            # Healthy
            suitability_score = 0.10
            risk_factors.append("Current ambient conditions do not present acute pathogen proliferation pressure.")

        suitability_score = min(1.0, max(0.05, round(suitability_score, 3)))

        # Categorize
        if suitability_score >= 0.75:
            level = "Critical / Highly Favorable"
        elif suitability_score >= 0.50:
            level = "Moderate Favorable"
        else:
            level = "Low Favorable"

        return {
            "disease_evaluated": canonical or disease_name,
            "suitability_score": suitability_score,
            "suitability_level": level,
            "risk_category": level,
            "risk_factors": risk_factors,
            "explanation": " ".join(risk_factors) if risk_factors else "Observed ambient parameters evaluated against rice pathology thresholds.",
            "disclaimer": "Weather suitability indicates environmental favorability only and does not prove that a disease is present.",
            "temperature_celsius": temp,
            "relative_humidity_percent": rh,
            "precipitation_mm": precip,
            "wind_speed_kmh": wind,
            "observation_time": weather_data.get("observation_time"),
            "weather_source": weather_data.get("source"),
            "forecast": weather_data.get("forecast", []),
            "forecast_available": bool(weather_data.get("forecast_available", False)),
        }

weather_service = WeatherService()
