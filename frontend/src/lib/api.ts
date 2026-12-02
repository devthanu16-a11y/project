export interface HealthResponse {
  status: string;
  timestamp: string;
  version: string;
  environment: string;
  services: {
    ml_engine: string;
    gemini: string;
    qdrant: string;
    knowledge_base?: string;
    cloudinary: string;
    firebase: string;
    weather_api: string;
    [key: string]: string | undefined;
  };
}

export interface DiseaseClassesResponse {
  classes: string[];
  count: number;
  target_crop: string;
  supported_architectures?: string[];
}

export interface LocationDetails {
  village?: string;
  city?: string;
  district?: string;
  state?: string;
  country?: string;
  pincode?: string;
  display_name?: string;
  latitude?: number;
  longitude?: number;
  location_source?: 'image_exif' | 'image_ocr' | 'video_metadata' | 'user_manual';
}

export interface ImageLocationExtractResponse {
  success: boolean;
  source: 'image_exif' | 'image_ocr' | 'user_manual' | string;
  extraction_status: 'detected' | 'partial' | 'not_found' | 'conflict';
  reverse_geocoded?: boolean;
  address: string | null;
  plus_code: string | null;
  latitude: number | null;
  longitude: number | null;
  village: string | null;
  district: string | null;
  state: string | null;
  pincode: string | null;
  country: string | null;
  confidence: number;
  missing_fields: string[];
  has_conflict?: boolean;
  conflict_message?: string | null;
  exif_error?: string | null;
  exif_coordinates?: { latitude: number; longitude: number } | null;
  ocr_coordinates?: { latitude: number; longitude: number } | null;
  capture_datetime?: string | null;
  raw_ocr_text?: string;
  ocr_available?: boolean;
  ocr_error?: string | null;
}

export interface ModelPrediction {
  predicted_class: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  architecture_used: string;
  model_version?: string;
}

export interface ImageUploadResponse {
  status: string;
  has_gps?: boolean;
  validation_status?: string;
  message?: string;
  location_source?: 'image_exif' | 'video_metadata' | 'user_manual';
  media_url: string;
  public_id: string;
  media_type: string;
  latitude?: number | null;
  longitude?: number | null;
  latitude_ref?: string | null;
  longitude_ref?: string | null;
  detected_format?: string;
  capture_datetime?: string | null;
  location_details?: LocationDetails | null;
  prediction?: ModelPrediction;
}

export interface VideoUploadResponse {
  status: string;
  has_gps?: boolean;
  validation_status?: string;
  location_source?: 'video_metadata' | 'user_manual';
  media_url: string;
  public_id: string;
  media_type: string;
  latitude?: number | null;
  longitude?: number | null;
  location_details?: LocationDetails | null;
  duration_seconds?: number | null;
  bytes?: number | null;
}

export interface VideoFramePrediction {
  frame_index: number;
  timestamp_sec: number;
  predicted_class: string;
  confidence: number;
  class_probabilities: Record<string, number>;
}

export interface VideoAnalyzeResponse {
  status: string;
  duration_seconds: number;
  total_video_frames: number;
  frames_analyzed: number;
  frequency_ratio: number;
  dominant_disease: string;
  dominant_confidence: number;
  aggregated_prediction: ModelPrediction;
  frame_predictions: VideoFramePrediction[];
}

export interface RiskAssessmentResponse {
  risk_level: string;
  risk_score: number;
  primary_threat: string;
  formula?: string;
  weights_configured?: Record<string, number>;
  weights_effective?: Record<string, number>;
  component_scores?: {
    image_evidence_score_Is?: number;
    historical_evidence_score_Hs?: number;
    weather_suitability_score_Ws?: number;
  };
  evidence_availability?: {
    image_vision_available?: boolean;
    historical_records_available?: boolean;
    historical_records_count?: number;
    weather_data_available?: boolean;
  };
  contributing_historical_outbreaks?: any[];
  multimodal_factors?: Record<string, any>;
  preventative_guidance: string[];
  curative_measures: string[];
  rag_explanation?: string | null;
  disclaimer?: string;
  timestamp?: string;
}

export interface CommonDiseaseAnalysisRequest {
  media_type: 'image' | 'video';
  media_url: string;
  coordinates: {
    latitude: number;
    longitude: number;
  };
  location_source?: 'image_exif' | 'video_metadata' | 'user_manual';
  location_details: LocationDetails;
  capture_datetime?: string | null;
  crop_type?: string;
  visual_prediction: ModelPrediction;
  frame_predictions?: any[];
}

export interface FullAnalysisResponse {
  analysis_id: string;
  timestamp: string;
  media_type: string;
  media_url: string;
  public_id?: string;
  coordinates: {
    latitude: number;
    longitude: number;
  };
  location_details: LocationDetails;
  capture_datetime?: string | null;
  crop_type: string;
  disease_prediction: ModelPrediction;
  model_comparison?: {
    model_version: string;
    primary_prediction: {
      architecture: string;
      predicted_class: string;
      confidence: number;
      probabilities: Record<string, number>;
      weights_status?: string;
    };
    comparison_prediction: {
      architecture: string;
      predicted_class: string;
      confidence: number;
      probabilities: Record<string, number>;
      weights_status?: string;
    };
    consensus: {
      agree: boolean;
      consensus_class: string;
      confidence_gap: number;
    };
  };
  weather: Record<string, any>;
  weather_suitability?: {
    disease_evaluated: string;
    suitability_score: number;
    suitability_level: string;
    risk_factors: string[];
    temperature_celsius: number;
    relative_humidity_percent: number;
    precipitation_mm: number;
    wind_speed_kmh: number;
    observation_time?: string;
    weather_source?: string;
  };
  historical_evidence: any[];
  historical_summary?: {
    count: number;
    radius_km: number;
    message: string;
    status: string;
  };
  rag_explanation: string;
  risk_assessment: RiskAssessmentResponse;
  storage_status: string;
  video_analysis?: VideoAnalyzeResponse | null;
  advisory?: AdvisoryResponse | null;
}

export function normalizeApiBaseUrl(raw?: string): string {
  const trimmed = (raw || '').trim().replace(/\/+$/, '');
  if (!trimmed) return 'http://localhost:8000/api';
  const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `https://${trimmed}`;
  return withScheme.endsWith('/api') ? withScheme : `${withScheme}/api`;
}

export const API_BASE_URL = normalizeApiBaseUrl(process.env.NEXT_PUBLIC_API_URL);

async function fetchWithHandling(
  url: string,
  options: RequestInit = {},
  timeoutMs: number = 60000
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    return res;
  } catch (err: any) {
    if (err?.name === 'AbortError') {
      throw new Error('Request timed out while waiting for the backend server. Please try again.');
    }
    throw new Error(
      `Network error: Unable to connect to backend API (${API_BASE_URL}). Please verify FastAPI is running on port 8000.`
    );
  } finally {
    clearTimeout(timeoutId);
  }
}

async function parseJsonResponse<T>(res: Response, fallbackError: string): Promise<T> {
  const rawText = await res.text();
  let data: any = null;
  if (rawText) {
    try {
      data = JSON.parse(rawText);
    } catch {
      data = null;
    }
  }

  if (!res.ok) {
    const backendMessage =
      (data && (data.detail || data.message || data.error)) ||
      (rawText && rawText.length < 300 ? rawText : '') ||
      `${fallbackError} (HTTP ${res.status})`;
    throw new Error(backendMessage);
  }

  if (data === null) {
    throw new Error('Invalid JSON response received from backend.');
  }
  return data as T;
}

export async function checkBackendHealth(): Promise<HealthResponse> {
  const res = await fetchWithHandling(`${API_BASE_URL}/health`, { cache: 'no-store' }, 15000);
  return parseJsonResponse<HealthResponse>(res, 'Backend health check failed');
}

export async function fetchDiseaseClasses(): Promise<DiseaseClassesResponse> {
  const res = await fetchWithHandling(`${API_BASE_URL}/classes`, { cache: 'no-store' }, 15000);
  return parseJsonResponse<DiseaseClassesResponse>(res, 'Failed to fetch disease classes');
}

export async function reverseGeocode(lat: number, lon: number): Promise<LocationDetails> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/location/reverse-geocode?lat=${lat}&lon=${lon}`,
    {},
    20000
  );
  return parseJsonResponse<LocationDetails>(res, 'Reverse geocode failed');
}

export async function searchLocation(query: string): Promise<LocationDetails[]> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/location/search?q=${encodeURIComponent(query)}`,
    {},
    20000
  );
  return parseJsonResponse<LocationDetails[]>(res, 'Location search failed');
}

export async function extractLocationFromImage(file: File): Promise<ImageLocationExtractResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  // Do NOT set Content-Type manually so browser injects multipart boundary
  const res = await fetchWithHandling(
    `${API_BASE_URL}/location/extract-from-image`,
    {
      method: 'POST',
      body: formData,
    },
    120000
  );
  return parseJsonResponse<ImageLocationExtractResponse>(res, 'Failed to extract location from image');
}

export async function uploadGeotaggedImage(file: File): Promise<ImageUploadResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  // Do NOT set Content-Type manually so browser injects multipart boundary
  const res = await fetchWithHandling(
    `${API_BASE_URL}/media/image`,
    {
      method: 'POST',
      body: formData,
    },
    120000
  );

  return parseJsonResponse<ImageUploadResponse>(res, 'Image upload and GPS extraction failed');
}

export async function runAutomaticImageAnalysis(
  file: File,
  radiusKm: number = 50.0,
  manualLocation?: {
    latitude: number;
    longitude: number;
    location_source?: string;
    village?: string;
    city?: string;
    district?: string;
    state?: string;
    country?: string;
    display_name?: string;
  }
): Promise<FullAnalysisResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);
  formData.append('radius_km', radiusKm.toString());
  formData.append('crop_type', 'Rice');
  if (manualLocation) {
    formData.append('latitude', manualLocation.latitude.toString());
    formData.append('longitude', manualLocation.longitude.toString());
    formData.append('location_source', manualLocation.location_source || 'user_manual');
    if (manualLocation.village) formData.append('village', manualLocation.village);
    if (manualLocation.city) formData.append('city', manualLocation.city);
    if (manualLocation.district) formData.append('district', manualLocation.district);
    if (manualLocation.state) formData.append('state', manualLocation.state);
    if (manualLocation.country) formData.append('country', manualLocation.country);
    if (manualLocation.display_name) formData.append('display_name', manualLocation.display_name);
  }

  const res = await fetchWithHandling(
    `${API_BASE_URL}/analysis/run`,
    {
      method: 'POST',
      body: formData,
    },
    120000
  );

  return parseJsonResponse<FullAnalysisResponse>(res, 'Automatic image analysis pipeline failed');
}

export async function uploadVideoFile(file: File): Promise<VideoUploadResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  const res = await fetchWithHandling(
    `${API_BASE_URL}/media/video`,
    {
      method: 'POST',
      body: formData,
    },
    180000
  );

  return parseJsonResponse<VideoUploadResponse>(res, 'Video upload failed');
}

export async function analyzeVideoFile(file: File): Promise<VideoAnalyzeResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  const res = await fetchWithHandling(
    `${API_BASE_URL}/media/video/analyze`,
    {
      method: 'POST',
      body: formData,
    },
    180000
  );

  return parseJsonResponse<VideoAnalyzeResponse>(res, 'Video frame analysis failed');
}

export async function analyzeVideoWithMultipart(
  file: File,
  location: {
    latitude: number;
    longitude: number;
    village?: string;
    district?: string;
    state?: string;
    country?: string;
    display_name?: string;
    crop_type?: string;
    location_source?: string;
  }
): Promise<FullAnalysisResponse> {
  const formData = new FormData();
  formData.append('file', file, file.name);
  formData.append('latitude', location.latitude.toString());
  formData.append('longitude', location.longitude.toString());
  formData.append('location_source', location.location_source || 'user_manual');
  formData.append('crop_type', location.crop_type || 'Rice');
  if (location.village) formData.append('village', location.village);
  if (location.district) formData.append('district', location.district);
  if (location.state) formData.append('state', location.state);
  if (location.country) formData.append('country', location.country);
  if (location.display_name) formData.append('display_name', location.display_name);

  // Do NOT set Content-Type manually so browser sets multipart/form-data boundary
  const res = await fetchWithHandling(
    `${API_BASE_URL}/disease/analyze`,
    {
      method: 'POST',
      body: formData,
    },
    180000
  );

  return parseJsonResponse<FullAnalysisResponse>(res, 'Video upload and disease analysis failed');
}

export interface DiseasePredictionResult {
  predicted_disease: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  architecture_used?: string;
  model_name?: string;
  model_version?: string;
  media_reference?: string;
  detected_format?: string;
  inference_time_ms?: number;
  prediction_timestamp?: string;
  confidence_threshold?: number;
  is_uncertain?: boolean;
}

export interface AdvisoryChemicalOption {
  product_info: string;
  applicability: string;
  official_source: string;
  label_instructions: string;
}

export interface AdvisorySourceRef {
  title: string;
  institution: string;
  publication_date: string;
  url: string;
  type?: string;
}

export interface AdvisoryResponse {
  advisory_id: string;
  created_at: string;
  generation_engine: string;
  predicted_disease: string;
  raw_predicted_class?: string;
  confidence: number;
  confidence_threshold: number;
  is_uncertain: boolean;
  diagnosis_status: string;
  uncertain_message?: string | null;
  class_probabilities: Record<string, number>;
  model_name: string;
  model_version: string;
  media_reference: string;
  media_type: string;
  prediction_timestamp: string;
  location_name?: string;
  symptoms: string[];
  possible_causes: string[];
  weather_analysis: {
    available: boolean;
    latitude?: number;
    longitude?: number;
    current_weather?: {
      temperature_celsius?: number;
      relative_humidity_percent?: number;
      precipitation_mm?: number;
      wind_speed_kmh?: number;
      observation_time?: string;
      source?: string;
    } | null;
    forecast?: Array<{
      date: string;
      temp_max_c?: number | null;
      temp_min_c?: number | null;
      precipitation_mm?: number | null;
      rh_max_percent?: number | null;
    }>;
    forecast_available?: boolean;
    disease_suitability?: number | null;
    suitability_level?: string;
    risk_category?: string;
    risk_factors?: string[];
    explanation?: string;
    disclaimer?: string;
  };
  historical_reports: Array<{
    id?: string;
    disease_reported?: string;
    disease_name?: string;
    location?: string;
    village_or_district?: string;
    date?: string;
    reported_date?: string;
    distance_km?: number;
    severity?: string;
    severity_level?: string;
    source_institution?: string;
    source_document?: string;
    source_url?: string;
    is_confirmed_outbreak?: boolean;
  }>;
  prevention_methods: string[];
  nutrient_recommendations: string[];
  treatment_options: string[];
  monitoring_advice: string[];
  limitations: string[];
  sources: AdvisorySourceRef[];
  disease_overview: {
    disease_name: string;
    causal_pathogen: string;
    disease_type: string;
    crop_stages_affected: string[];
    farmer_summary: string;
    warning_signs: string[];
  };
  causal_analysis: {
    confirmed_information: string[];
    possible_contributing_factors: string[];
    cannot_be_determined: string[];
  };
  nutrient_advisory: {
    nitrogen_management: string;
    potassium_management: string;
    other_nutrients: string;
    balanced_npk_importance: string;
    organic_manure_soil_health: string;
    soil_test_recommended: boolean;
    soil_test_reason: string;
    missing_context_requested: string[];
    photo_prescription_warning: string;
  };
  management_plan: {
    immediate_actions: string[];
    field_management: string[];
    water_management: string[];
    nutrient_management: string[];
    biological_control: string[];
    chemical_treatment: AdvisoryChemicalOption[];
    future_prevention: string[];
    kvk_guidance: string;
  };
  cultural_management?: string[];
  biological_management?: string[];
  frame_predictions?: VideoFramePrediction[] | null;
  rag_chunks_used?: number;
  storage_status?: string;
}

export interface AdvisoryGenerateRequest {
  predicted_disease: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  model_name?: string;
  model_version?: string;
  media_reference?: string;
  media_type?: string;
  prediction_timestamp?: string;
  latitude?: number | null;
  longitude?: number | null;
  district?: string;
  state?: string;
  location_name?: string;
  report_date?: string;
  crop_stage?: string;
  soil_test_info?: string;
  fertilizer_history?: string;
  frame_predictions?: VideoFramePrediction[] | null;
}

export interface TrainingStatusResponse {
  status: string;
  dataset_image_count: number;
  num_classes: number;
  class_names: string[];
  splits?: {
    train: number;
    val: number;
    test: number;
  };
  current_model?: string;
  current_epoch?: number;
  total_epochs?: number;
  best_model_name?: string | null;
  current_metrics?: {
    model: string;
    epoch: number;
    train_loss: number;
    train_acc: number;
    val_loss: number;
    val_acc: number;
    best_val_acc: number;
  };
  final_metrics?: {
    best_model: string;
    test_accuracy: number;
    f1_score_weighted: number;
    precision_weighted: number;
    recall_weighted: number;
  };
  history?: Record<string, {
    train_loss: number[];
    train_acc: number[];
    val_loss: number[];
    val_acc: number[];
  }>;
  model_comparison?: Record<string, {
    val_accuracy: number;
    val_loss: number;
    test_accuracy: number;
    precision_weighted: number;
    recall_weighted: number;
    f1_score_weighted: number;
  }>;
  best_model_metrics?: {
    test_loss: number;
    test_accuracy: number;
    f1_score_weighted: number;
    precision_weighted: number;
    recall_weighted: number;
  };
  artifacts?: {
    confusion_matrix_url: string;
    training_history_url: string;
    confusion_matrix_exists: boolean;
    training_history_exists: boolean;
    best_model_exists: boolean;
  };
}

export async function predictDisease(file: File): Promise<DiseasePredictionResult> {
  const formData = new FormData();
  formData.append('file', file, file.name);

  // Do NOT manually set Content-Type header when sending FormData
  const res = await fetchWithHandling(
    `${API_BASE_URL}/predict/disease`,
    {
      method: 'POST',
      body: formData,
    },
    120000
  );

  return parseJsonResponse<DiseasePredictionResult>(res, 'Disease prediction failed');
}

export async function fetchTrainingStatus(): Promise<TrainingStatusResponse> {
  const res = await fetchWithHandling(`${API_BASE_URL}/training/status`, { cache: 'no-store' }, 20000);
  return parseJsonResponse<TrainingStatusResponse>(res, 'Failed to fetch training status');
}

export async function executeDiseaseAnalysis(
  payload: CommonDiseaseAnalysisRequest
): Promise<FullAnalysisResponse> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/disease/analyze`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
    120000
  );

  return parseJsonResponse<FullAnalysisResponse>(res, 'Multimodal disease analysis pipeline failed');
}

export async function generateAdvisory(
  payload: AdvisoryGenerateRequest
): Promise<AdvisoryResponse> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/advisory/generate`,
    {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    },
    60000
  );
  return parseJsonResponse<AdvisoryResponse>(res, 'Failed to generate farmer advisory');
}

export async function fetchDiseaseKnowledge(diseaseName: string): Promise<any> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/advisory/disease/${encodeURIComponent(diseaseName)}`,
    { cache: 'no-store' },
    15000
  );
  return parseJsonResponse<any>(res, 'Failed to fetch disease knowledge');
}

export async function fetchAdvisoryHistory(limit: number = 10): Promise<{ count: number; advisories: any[] }> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/advisory/history?limit=${limit}`,
    { cache: 'no-store' },
    15000
  );
  return parseJsonResponse<{ count: number; advisories: any[] }>(res, 'Failed to load advisory history');
}

export async function deleteAdvisoryHistoryItem(advisoryId: string): Promise<{ deleted: boolean; advisory_id: string }> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/advisory/history/${encodeURIComponent(advisoryId)}`,
    { method: 'DELETE' },
    15000
  );
  return parseJsonResponse<{ deleted: boolean; advisory_id: string }>(res, 'Failed to delete history record');
}

export async function fetchAdvisoryWeather(
  lat: number,
  lon: number,
  disease: string
): Promise<any> {
  const res = await fetchWithHandling(
    `${API_BASE_URL}/advisory/weather?lat=${lat}&lon=${lon}&disease=${encodeURIComponent(disease)}`,
    { cache: 'no-store' },
    20000
  );
  return parseJsonResponse<any>(res, 'Failed to fetch weather suitability');
}
