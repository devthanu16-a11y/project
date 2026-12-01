import logging
import cloudinary
import cloudinary.uploader
from typing import Dict, Any, Optional
from ..core.config import settings

logger = logging.getLogger(__name__)

class CloudinaryService:
    """
    Cloudinary media storage service for images and videos.
    """
    def __init__(self):
        self.is_configured = False
        self._configure()

    def _configure(self):
        try:
            if settings.CLOUDINARY_URL:
                cloudinary.config(cloudinary_url=settings.CLOUDINARY_URL)
                self.is_configured = True
            elif settings.CLOUDINARY_CLOUD_NAME and settings.CLOUDINARY_API_KEY:
                cloudinary.config(
                    cloud_name=settings.CLOUDINARY_CLOUD_NAME,
                    api_key=settings.CLOUDINARY_API_KEY,
                    api_secret=settings.CLOUDINARY_API_SECRET
                )
                self.is_configured = True
        except Exception as e:
            logger.error(f"Cloudinary configuration failed: {e}")
            self.is_configured = False

    def upload_image(self, file_bytes: bytes, folder: str = "plant_disease_images") -> Dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("Cloudinary is not configured. Check environment credentials.")
        
        result = cloudinary.uploader.upload(
            file_bytes,
            folder=folder,
            resource_type="image",
            timeout=10
        )
        return {
            "public_id": result.get("public_id"),
            "secure_url": result.get("secure_url"),
            "format": result.get("format"),
            "bytes": result.get("bytes"),
            "created_at": result.get("created_at"),
            "resource_type": "image"
        }

    def upload_video(self, file_path_or_bytes: Any, folder: str = "plant_disease_videos") -> Dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("Cloudinary is not configured. Check environment credentials.")
        
        result = cloudinary.uploader.upload(
            file_path_or_bytes,
            folder=folder,
            resource_type="video",
            timeout=15
        )
        return {
            "public_id": result.get("public_id"),
            "secure_url": result.get("secure_url"),
            "format": result.get("format"),
            "bytes": result.get("bytes"),
            "duration": result.get("duration"),
            "created_at": result.get("created_at"),
            "resource_type": "video"
        }

    def check_health(self) -> str:
        return "configured" if self.is_configured else "missing_credentials"

cloudinary_service = CloudinaryService()
