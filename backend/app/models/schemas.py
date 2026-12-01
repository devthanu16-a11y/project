from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class HealthCheckResponse(BaseModel):
    status: str = Field(default="ok", description="Overall API health status")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str
    environment: str
    services: Dict[str, str] = Field(
        default_factory=dict,
        description="Health and configuration status of individual subsystems"
    )

class Coordinates(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0, description="Latitude coordinate")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="Longitude coordinate")
    accuracy_meters: Optional[float] = Field(None, ge=0.0)
    source: Optional[str] = Field(default="user_manual", description="'image_exif', 'video_metadata', or 'user_manual'")

class LocationDetails(BaseModel):
    village: Optional[str] = ""
    city: Optional[str] = ""
    district: Optional[str] = ""
    state: Optional[str] = ""
    country: Optional[str] = ""
    display_name: Optional[str] = ""
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_source: Optional[str] = Field(default="user_manual", description="'image_exif', 'video_metadata', or 'user_manual'")

class ModelPrediction(BaseModel):
    predicted_class: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_probabilities: Dict[str, float]
    architecture_used: str
    model_version: Optional[str] = None

class DiseasePredictResponse(BaseModel):
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]
    architecture_used: str
    model_version: str
    model_comparison: Dict[str, Any]

class ImageUploadResponse(BaseModel):
    status: str = "success"
    has_gps: bool = True
    validation_status: str = "verified"
    message: str = "Image processed successfully."
    location_source: Optional[str] = "image_exif" # "image_exif", "video_metadata", "user_manual"
    media_url: str
    public_id: str
    media_type: str = "image"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    latitude_ref: Optional[str] = "N"
    longitude_ref: Optional[str] = "E"
    detected_format: Optional[str] = "JPEG"
    capture_datetime: Optional[str] = None
    location_details: Optional[LocationDetails] = None
    prediction: Optional[ModelPrediction] = None

class VideoUploadResponse(BaseModel):
    status: str = "success"
    has_gps: bool = False
    validation_status: Optional[str] = "verified"
    location_source: Optional[str] = "user_manual" # "video_metadata", "user_manual"
    media_url: str
    public_id: str
    media_type: str = "video"
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    capture_datetime: Optional[str] = None
    location_details: Optional[LocationDetails] = None
    duration_seconds: Optional[float] = None
    bytes: Optional[int] = None

class VideoFramePrediction(BaseModel):
    frame_index: int
    timestamp_sec: float
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]

class VideoAnalyzeResponse(BaseModel):
    status: str = "success"
    duration_seconds: float
    total_video_frames: int
    frames_analyzed: int
    frequency_ratio: float
    dominant_disease: str
    dominant_confidence: float
    aggregated_prediction: ModelPrediction
    frame_predictions: List[VideoFramePrediction]

class WeatherResponse(BaseModel):
    latitude: float
    longitude: float
    temperature_celsius: float
    relative_humidity_percent: float
    precipitation_mm: float
    wind_speed_kmh: float
    dew_point_celsius: Optional[float] = None
    weather_condition: Optional[str] = None
    observation_time: Optional[str] = None
    weather_type: str = "current_ambient" # "historical_observation" or "current_ambient"
    source: str = "Open-Meteo Real-time API"
    disease_suitability: Optional[Dict[str, Any]] = None

class HistoricalOutbreakRecord(BaseModel):
    id: str
    disease_name: str
    crop_type: str
    distance_km: float
    date_reported: str
    severity_level: str
    affected_hectares: Optional[float] = None
    confirmed_by_lab: bool = True
    source_document: Optional[str] = None
    source_url: Optional[str] = None
    village_or_district: Optional[str] = None

class NearbyHistoryResponse(BaseModel):
    latitude: float
    longitude: float
    radius_km: float
    count: int
    status: str
    message: str
    outbreaks: List[Dict[str, Any]]

class RAGQueryRequest(BaseModel):
    disease_name: str
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    weather: Optional[Dict[str, Any]] = None
    historical_cases: Optional[int] = 0
    location_name: Optional[str] = "Regional Field Site"

class RAGQueryResponse(BaseModel):
    disease_name: str
    explanation: str
    retrieved_knowledge_chunks: List[Dict[str, Any]]
    source_citations: List[str]

class RiskAssessmentRequest(BaseModel):
    crop_type: str = "Rice"
    coordinates: Coordinates
    location_source: Optional[str] = "user_manual"
    visual_prediction: Optional[ModelPrediction] = None
    image_url: Optional[str] = None
    symptoms_description: Optional[str] = None
    capture_datetime: Optional[str] = None
    alpha: Optional[float] = 0.50
    beta: Optional[float] = 0.20
    gamma: Optional[float] = 0.30

class RiskAssessmentResponse(BaseModel):
    risk_level: str = Field(..., description="Low, Moderate, High, or Severe")
    risk_score: float = Field(..., ge=0.0, le=100.0)
    primary_threat: str
    location_source: str = Field(default="user_manual", description="'image_exif', 'video_metadata', or 'user_manual'")
    formula: Optional[str] = "R = alpha * I_s + beta * H_s + gamma * W_s"
    weights_configured: Optional[Dict[str, float]] = None
    weights_effective: Optional[Dict[str, float]] = None
    component_scores: Optional[Dict[str, float]] = None
    evidence_availability: Optional[Dict[str, Any]] = None
    contributing_historical_outbreaks: Optional[List[Dict[str, Any]]] = None
    multimodal_factors: Dict[str, Any]
    preventative_guidance: List[str]
    curative_measures: List[str]
    rag_explanation: Optional[str] = None
    disclaimer: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)

class CommonDiseaseAnalysisRequest(BaseModel):
    media_type: str = Field(..., description="'image' or 'video'")
    media_url: str = Field(..., description="Cloudinary media asset URL")
    coordinates: Coordinates
    location_details: LocationDetails
    location_source: str = Field(default="user_manual", description="'image_exif', 'video_metadata', or 'user_manual'")
    capture_datetime: Optional[str] = None
    crop_type: str = Field(default="Rice")
    visual_prediction: ModelPrediction
    frame_predictions: Optional[List[Dict[str, Any]]] = None

class CommonDiseaseAnalysisResponse(BaseModel):
    analysis_id: str
    timestamp: str
    media_type: str
    media_url: str
    coordinates: Coordinates
    location_details: LocationDetails
    location_source: str = "user_manual"
    capture_datetime: Optional[str] = None
    crop_type: str
    disease_prediction: ModelPrediction
    weather: Dict[str, Any]
    weather_suitability: Optional[Dict[str, Any]] = None
    historical_evidence: List[Dict[str, Any]]
    historical_summary: Optional[Dict[str, Any]] = None
    rag_explanation: str
    risk_assessment: RiskAssessmentResponse
    storage_status: str
    video_analysis: Optional[Dict[str, Any]] = None
    advisory: Optional[Dict[str, Any]] = None

class AdvisoryGenerateRequest(BaseModel):
    predicted_disease: str = Field(..., min_length=1, description="CNN predicted rice disease class")
    confidence: float = Field(..., ge=0.0, le=1.0)
    class_probabilities: Dict[str, float] = Field(default_factory=dict)
    model_name: Optional[str] = "MobileNetV3-Large"
    model_version: Optional[str] = "v2.0-PyTorch-TransferLearning"
    media_reference: Optional[str] = "uploaded_media"
    media_type: Optional[str] = "image"
    prediction_timestamp: Optional[str] = None
    latitude: Optional[float] = Field(None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(None, ge=-180.0, le=180.0)
    district: Optional[str] = None
    state: Optional[str] = None
    location_name: Optional[str] = None
    report_date: Optional[str] = None
    crop_stage: Optional[str] = None
    soil_test_info: Optional[str] = None
    fertilizer_history: Optional[str] = None
    frame_predictions: Optional[List[Dict[str, Any]]] = None
