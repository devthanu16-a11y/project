from typing import List, Union
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator
import json
import os

class Settings(BaseSettings):
    # App Settings
    PROJECT_NAME: str = "Geo-Aware Plant Disease Risk AI Framework"
    VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True
    PORT: int = 8000
    HOST: str = "0.0.0.0"
    CORS_ORIGINS: Union[List[str], str] = ["http://localhost:3000", "http://127.0.0.1:3000"]
    FRONTEND_URL: str = ""
    ALLOW_RENDER_ORIGINS: bool = True

    # Google Gemini API
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-1.5-flash"
    GEMINI_PROJECT_NAME: str = ""
    GEMINI_PROJECT_NUMBER: str = ""

    # Qdrant Vector Database
    QDRANT_CLUSTER_ID: str = ""
    QDRANT_URL: str = ""
    QDRANT_API_KEY: str = ""
    QDRANT_COLLECTION_NAME: str = "plant_disease_kb"

    # Cloudinary Storage
    CLOUDINARY_KEY_NAME: str = ""
    CLOUDINARY_CLOUD_NAME: str = ""
    CLOUDINARY_API_KEY: str = ""
    CLOUDINARY_API_SECRET: str = ""
    CLOUDINARY_URL: str = ""

    # Firebase
    FIREBASE_PROJECT_ID: str = "major-1cc7a"
    FIREBASE_AUTH_DOMAIN: str = "major-1cc7a.firebaseapp.com"
    FIREBASE_STORAGE_BUCKET: str = "major-1cc7a.firebasestorage.app"
    FIREBASE_MESSAGING_SENDER_ID: str = "799569229741"
    FIREBASE_APP_ID: str = "1:799569229741:web:1a98b14c3200d18d351324"
    FIREBASE_CREDENTIALS_PATH: str = ""

    # Weather
    WEATHER_API_BASE_URL: str = "https://api.open-meteo.com/v1/forecast"

    # CNN Confidence Threshold (below this threshold -> uncertain diagnosis)
    CNN_CONFIDENCE_THRESHOLD: float = 0.60

    # Optional override for Tesseract binary path (leave empty to auto-detect via PATH)
    TESSERACT_CMD: str = ""

    # Core Disease Classes
    DISEASE_CLASSES: List[str] = [
        "Healthy",
        "Rice Blast",
        "Bacterial Leaf Blight",
        "Brown Spot"
    ]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        return v

    model_config = SettingsConfigDict(
        env_file=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
