'use client';

import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import dynamic from 'next/dynamic';
import {
  AlertTriangle,
  Bell,
  BookOpen,
  CheckCircle2,
  CloudSun,
  Compass,
  History,
  Image as ImageIcon,
  Info,
  LayoutDashboard,
  Loader2,
  MapPin,
  Menu,
  Microscope,
  Play,
  RefreshCw,
  RotateCcw,
  ScanSearch,
  Search,
  ShieldCheck,
  Sprout,
  Trash2,
  Upload,
  User,
  Video,
  X,
} from 'lucide-react';
import {
  AdvisoryResponse,
  analyzeVideoFile,
  analyzeVideoWithMultipart,
  deleteAdvisoryHistoryItem,
  DiseasePredictionResult,
  fetchAdvisoryHistory,
  fetchTrainingStatus,
  FullAnalysisResponse,
  generateAdvisory,
  ImageLocationExtractResponse,
  LocationDetails,
  predictDisease,
  reverseGeocode,
  runAutomaticImageAnalysis,
  searchLocation,
  TrainingStatusResponse,
  VideoAnalyzeResponse,
  extractLocationFromImage,
} from '@/lib/api';
import DiseaseResultsDashboard from '@/components/DiseaseResultsDashboard';
import VideoAnalysisSection from '@/components/VideoAnalysisSection';
import ModelDashboardSection from '@/components/ModelDashboardSection';
import AnalysisHistorySection, {
  StoredAnalysisHistoryItem,
} from '@/components/AnalysisHistorySection';

const LeafletMap = dynamic(() => import('@/components/LeafletMap'), {
  ssr: false,
  loading: () => (
    <div className="h-64 w-full flex items-center justify-center bg-slate-50 rounded-xl border border-slate-200 text-xs text-slate-500">
      Loading interactive observation map...
    </div>
  ),
});

type NavTab = 'analyze' | 'video' | 'models' | 'history';

interface OperationalNotification {
  id: string;
  message: string;
  tone: 'info' | 'success' | 'warning' | 'error';
  time: string;
}

const IMAGE_ANALYSIS_STAGES = [
  'Processing plant image',
  'Running CNN disease classification',
  'Retrieving historical disease records',
  'Analyzing weather conditions',
  'Generating agricultural recommendations',
];

const VIDEO_ANALYSIS_STAGES = [
  'Extracting representative video frames',
  'Running frame-level disease classification',
  'Retrieving historical disease records',
  'Analyzing weather conditions',
  'Generating agricultural recommendations',
];

const LOCAL_HISTORY_KEY = 'geo_ai_analysis_history_v1';
const ALLOWED_IMAGE_EXTS = ['jpg', 'jpeg', 'png'];
const ALLOWED_VIDEO_EXTS = ['mp4', 'mov', 'webm', 'avi', 'mkv'];

async function snapshotFileInMemory(file: File): Promise<File> {
  const bytes = await file.arrayBuffer();
  return new File([bytes], file.name, {
    type: file.type,
    lastModified: file.lastModified,
  });
}

function formatFileSize(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

async function createCompactThumbnail(objectUrl: string): Promise<string | null> {
  try {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error('Failed to load image for thumbnail'));
      img.src = objectUrl;
    });
    const maxDim = 220;
    const scale = Math.min(1, maxDim / Math.max(img.width || 1, img.height || 1));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round((img.width || 1) * scale));
    canvas.height = Math.max(1, Math.round((img.height || 1) * scale));
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', 0.72);
  } catch {
    return null;
  }
}

function validateCoordinatePair(latStr: string, lonStr: string): {
  valid: boolean;
  lat: number | null;
  lon: number | null;
  error?: string;
} {
  const trimmedLat = latStr.trim();
  const trimmedLon = lonStr.trim();
  if (!trimmedLat || !trimmedLon) {
    return {
      valid: false,
      lat: null,
      lon: null,
      error: 'Please provide both latitude and longitude coordinates.',
    };
  }
  const lat = Number(trimmedLat);
  const lon = Number(trimmedLon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    return {
      valid: false,
      lat: null,
      lon: null,
      error: 'Coordinates must be valid decimal numbers.',
    };
  }
  if (lat < -90 || lat > 90) {
    return {
      valid: false,
      lat: null,
      lon: null,
      error: 'Latitude must be between -90 and 90 degrees.',
    };
  }
  if (lon < -180 || lon > 180) {
    return {
      valid: false,
      lat: null,
      lon: null,
      error: 'Longitude must be between -180 and 180 degrees.',
    };
  }
  if (lat === 0 && lon === 0) {
    return {
      valid: false,
      lat: null,
      lon: null,
      error: 'Please choose a valid agricultural field coordinate instead of (0, 0).',
    };
  }
  return { valid: true, lat, lon };
}

function parseDateTimeFields(rawDatetime?: string | null): { date: string; time: string } {
  if (!rawDatetime) return { date: '', time: '' };
  const cleaned = rawDatetime.trim();
  // Support "YYYY:MM:DD HH:MM:SS" or ISO strings
  const normalized = cleaned.replace(/^(\d{4}):(\d{2}):(\d{2})/, '$1-$2-$3');
  const match = normalized.match(/^(\d{4}-\d{2}-\d{2})[T\s](\d{2}:\d{2}(?::\d{2})?)/);
  if (match) {
    return { date: match[1], time: match[2].slice(0, 5) };
  }
  return { date: normalized, time: '' };
}

export default function PlantDiseasePlatformPage() {
  const [activeTab, setActiveTab] = useState<NavTab>('analyze');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Header Menus & Notifications
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [notifications, setNotifications] = useState<OperationalNotification[]>([
    {
      id: 'init-1',
      message: 'Ready for rice plant leaf or video upload.',
      tone: 'info',
      time: 'Just now',
    },
  ]);

  const pushNotification = useCallback(
    (message: string, tone: OperationalNotification['tone'] = 'info') => {
      const now = new Date();
      const time = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
      setNotifications((prev) => [
        { id: `${Date.now()}-${Math.random()}`, message, tone, time },
        ...prev.slice(0, 14),
      ]);
    },
    []
  );

  // ==========================================================
  // STEP 1 & 2 & 3 STATE: IMAGE ANALYSIS
  // ==========================================================
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const latestUploadIdRef = useRef<number>(0);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDraggingImage, setIsDraggingImage] = useState(false);
  const [imageStatusMsg, setImageStatusMsg] = useState<string | null>(null);
  const [imageErrorMsg, setImageErrorMsg] = useState<string | null>(null);

  // Location extraction & editable fields (NO hardcoded location defaults)
  const [extractingLocation, setExtractingLocation] = useState(false);
  const [extractionResponse, setExtractionResponse] =
    useState<ImageLocationExtractResponse | null>(null);
  const [locationSource, setLocationSource] = useState<string>('user_manual');
  const [locationStatusMsg, setLocationStatusMsg] = useState<string | null>(null);
  const [locationNoticeMsg, setLocationNoticeMsg] = useState<string | null>(null);
  const [locationErrorMsg, setLocationErrorMsg] = useState<string | null>(null);

  const [address, setAddress] = useState('');
  const [plusCode, setPlusCode] = useState('');
  const [manualLat, setManualLat] = useState('');
  const [manualLon, setManualLon] = useState('');
  const [village, setVillage] = useState('');
  const [district, setDistrict] = useState('');
  const [stateName, setStateName] = useState('');
  const [pincode, setPincode] = useState('');
  const [country, setCountry] = useState('');
  const [captureDate, setCaptureDate] = useState('');
  const [captureTime, setCaptureTime] = useState('');
  const [locationConfirmed, setLocationConfirmed] = useState(false);

  const [locSearchQuery, setLocSearchQuery] = useState('');
  const [locSearchResults, setLocSearchResults] = useState<LocationDetails[]>([]);
  const [searchingLoc, setSearchingLoc] = useState(false);

  // Image analysis pipeline state
  const [quickPredicting, setQuickPredicting] = useState(false);
  const [quickPrediction, setQuickPrediction] = useState<DiseasePredictionResult | null>(null);
  const [analyzingImage, setAnalyzingImage] = useState(false);
  const [imageStageIdx, setImageStageIdx] = useState(0);
  const [imageAnalysisError, setImageAnalysisError] = useState<string | null>(null);
  const [imageAnalysisResult, setImageAnalysisResult] = useState<FullAnalysisResponse | null>(null);
  const [imageAdvisory, setImageAdvisory] = useState<AdvisoryResponse | null>(null);

  // ==========================================================
  // VIDEO ANALYSIS STATE
  // ==========================================================
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreview, setVideoPreview] = useState<string | null>(null);
  const [videoUploading, setVideoUploading] = useState(false);
  const [videoAnalysisResult, setVideoAnalysisResult] = useState<VideoAnalyzeResponse | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);

  const [videoLat, setVideoLat] = useState('');
  const [videoLon, setVideoLon] = useState('');
  const [videoVillage, setVideoVillage] = useState('');
  const [videoDistrict, setVideoDistrict] = useState('');
  const [videoState, setVideoState] = useState('');
  const [videoCountry, setVideoCountry] = useState('');
  const [videoLocationConfirmed, setVideoLocationConfirmed] = useState(false);
  const [videoSearchQuery, setVideoSearchQuery] = useState('');
  const [videoSearchResults, setVideoSearchResults] = useState<LocationDetails[]>([]);
  const [videoSearchingLoc, setVideoSearchingLoc] = useState(false);

  const [analyzingVideoPipeline, setAnalyzingVideoPipeline] = useState(false);
  const [videoStageIdx, setVideoStageIdx] = useState(0);
  const [videoFullResult, setVideoFullResult] = useState<FullAnalysisResponse | null>(null);
  const [videoAdvisory, setVideoAdvisory] = useState<AdvisoryResponse | null>(null);

  // ==========================================================
  // MODEL DASHBOARD & HISTORY STATE
  // ==========================================================
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatusResponse | null>(null);
  const [trainingLoading, setTrainingLoading] = useState(false);
  const [trainingError, setTrainingError] = useState<string | null>(null);

  const [localHistory, setLocalHistory] = useState<StoredAnalysisHistoryItem[]>([]);
  const [backendHistory, setBackendHistory] = useState<any[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState<string | null>(null);

  // Load local history once on mount
  useEffect(() => {
    try {
      const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          setLocalHistory(parsed);
        }
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  const saveReportToLocalHistory = useCallback((item: StoredAnalysisHistoryItem) => {
    setLocalHistory((prev) => {
      const filtered = prev.filter((x) => x.id !== item.id);
      const next = [item, ...filtered].slice(0, 15);
      try {
        localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(next));
      } catch {
        // ignore quota limits
      }
      return next;
    });
  }, []);

  const loadTrainingMetrics = useCallback(async () => {
    setTrainingLoading(true);
    setTrainingError(null);
    try {
      const data = await fetchTrainingStatus();
      setTrainingStatus(data);
    } catch (err: any) {
      setTrainingError(err?.message || 'Unable to load model metrics right now.');
    } finally {
      setTrainingLoading(false);
    }
  }, []);

  const loadAnalysisHistory = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const res = await fetchAdvisoryHistory(25);
      setBackendHistory(Array.isArray(res?.advisories) ? res.advisories : []);
    } catch (err: any) {
      setHistoryError(err?.message || 'Unable to retrieve saved history from server.');
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  const handleDeleteHistoryReport = useCallback(
    async (item: StoredAnalysisHistoryItem) => {
      const idsToRemove = new Set<string>([item.id]);
      if (item.advisory?.advisory_id) {
        idsToRemove.add(item.advisory.advisory_id);
      }

      setLocalHistory((prev) => {
        const next = prev.filter((x) => !idsToRemove.has(x.id));
        try {
          localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(next));
        } catch {
          // ignore storage errors
        }
        return next;
      });

      setBackendHistory((prev) =>
        prev.filter((rec) => {
          const recId = rec.advisory_id || rec.id;
          return !recId || !idsToRemove.has(recId);
        })
      );

      for (const targetId of Array.from(idsToRemove)) {
        try {
          await deleteAdvisoryHistoryItem(targetId);
        } catch {
          // Local browser-only records may not exist in backend memory after restart
        }
      }

      pushNotification('Saved report removed from analysis history.', 'info');
    },
    [pushNotification]
  );

  // Lazy load tab data when user visits Model Dashboard or Analysis History
  useEffect(() => {
    if (activeTab === 'models' && !trainingStatus && !trainingLoading) {
      loadTrainingMetrics();
    }
    if (activeTab === 'history') {
      loadAnalysisHistory();
    }
  }, [activeTab, trainingStatus, trainingLoading, loadTrainingMetrics, loadAnalysisHistory]);

  // Smooth stage progression during long async analysis
  useEffect(() => {
    if (!analyzingImage) return;
    setImageStageIdx(0);
    const timer = setInterval(() => {
      setImageStageIdx((prev) => (prev < IMAGE_ANALYSIS_STAGES.length - 1 ? prev + 1 : prev));
    }, 2400);
    return () => clearInterval(timer);
  }, [analyzingImage]);

  useEffect(() => {
    if (!analyzingVideoPipeline) return;
    setVideoStageIdx(0);
    const timer = setInterval(() => {
      setVideoStageIdx((prev) => (prev < VIDEO_ANALYSIS_STAGES.length - 1 ? prev + 1 : prev));
    }, 2600);
    return () => clearInterval(timer);
  }, [analyzingVideoPipeline]);

  // Cleanup object URLs
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (videoPreview) URL.revokeObjectURL(videoPreview);
    };
  }, [videoPreview]);

  // ==========================================================
  // IMAGE UPLOAD & AUTO EXIF / OCR EXTRACTION
  // ==========================================================
  const resetLocationFields = useCallback(() => {
    setExtractionResponse(null);
    setLocationSource('user_manual');
    setLocationStatusMsg(null);
    setLocationNoticeMsg(null);
    setLocationErrorMsg(null);
    setAddress('');
    setPlusCode('');
    setManualLat('');
    setManualLon('');
    setVillage('');
    setDistrict('');
    setStateName('');
    setPincode('');
    setCountry('');
    setCaptureDate('');
    setCaptureTime('');
    setLocationConfirmed(false);
    setLocSearchResults([]);
  }, []);

  const handleRemoveImage = useCallback(() => {
    latestUploadIdRef.current += 1;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageStatusMsg(null);
    setImageErrorMsg(null);
    setQuickPrediction(null);
    setImageAnalysisError(null);
    setImageAnalysisResult(null);
    setImageAdvisory(null);
    setExtractingLocation(false);
    resetLocationFields();
    if (imageInputRef.current) {
      imageInputRef.current.value = '';
    }
  }, [previewUrl, resetLocationFields]);

  const applyCoordinatesAndGeocode = useCallback(
    async (lat: number, lon: number, sourceTag: string) => {
      setManualLat(lat.toFixed(6));
      setManualLon(lon.toFixed(6));
      setLocationSource(sourceTag);
      setLocationErrorMsg(null);
      setLocationConfirmed(false);
      try {
        const rev = await reverseGeocode(lat, lon);
        if (rev.display_name) setAddress(rev.display_name);
        if (rev.village || rev.city) setVillage(rev.village || rev.city || '');
        if (rev.district) setDistrict(rev.district);
        if (rev.state) setStateName(rev.state);
        if (rev.pincode) setPincode(rev.pincode);
        if (rev.country) setCountry(rev.country);
        setLocationStatusMsg('Location updated from coordinates. Please confirm observation location.');
      } catch {
        setLocationStatusMsg('Coordinates updated. You may fill in village/district details and confirm.');
      }
    },
    []
  );

  const handleImageFileSelected = useCallback(
    async (rawFile: File) => {
      const ext = rawFile.name.split('.').pop()?.toLowerCase() || '';
      if (!ALLOWED_IMAGE_EXTS.includes(ext)) {
        setImageErrorMsg('Unsupported image format. Please upload a JPG, JPEG, or PNG plant image.');
        setImageStatusMsg(null);
        return;
      }

      const uploadToken = latestUploadIdRef.current + 1;
      latestUploadIdRef.current = uploadToken;

      // Clear previous errors, analysis results, and stale location fields immediately
      setImageErrorMsg(null);
      setImageAnalysisError(null);
      setQuickPrediction(null);
      setImageAnalysisResult(null);
      setImageAdvisory(null);
      resetLocationFields();

      let safeFile: File;
      try {
        safeFile = await snapshotFileInMemory(rawFile);
      } catch {
        setImageErrorMsg('Unable to read the selected file. Please choose the image again.');
        return;
      }

      if (latestUploadIdRef.current !== uploadToken) return;

      const objectUrl = URL.createObjectURL(safeFile);
      setSelectedFile(safeFile);
      setPreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return objectUrl;
      });
      setImageStatusMsg('Image uploaded successfully.');
      pushNotification('Image uploaded successfully.', 'success');

      // Start automatic EXIF + OCR metadata extraction
      setExtractingLocation(true);
      setLocationStatusMsg('Inspecting image metadata and printed GPS details...');
      try {
        const extracted = await extractLocationFromImage(safeFile);
        if (latestUploadIdRef.current !== uploadToken) return;

        setExtractionResponse(extracted);

        if (extracted.address) setAddress(extracted.address);
        if (extracted.plus_code) setPlusCode(extracted.plus_code);
        if (extracted.village) setVillage(extracted.village);
        if (extracted.district) setDistrict(extracted.district);
        if (extracted.state) setStateName(extracted.state);
        if (extracted.pincode) setPincode(extracted.pincode);
        if (extracted.country) setCountry(extracted.country);

        const dt = parseDateTimeFields(extracted.capture_datetime);
        if (dt.date) setCaptureDate(dt.date);
        if (dt.time) setCaptureTime(dt.time);

        if (
          typeof extracted.latitude === 'number' &&
          typeof extracted.longitude === 'number' &&
          Number.isFinite(extracted.latitude) &&
          Number.isFinite(extracted.longitude)
        ) {
          setManualLat(extracted.latitude.toFixed(6));
          setManualLon(extracted.longitude.toFixed(6));
          setLocationSource(extracted.source || 'image_ocr');

          if (extracted.has_conflict) {
            setLocationNoticeMsg(
              extracted.conflict_message ||
                'Multiple coordinate sources detected. Please select preferred coordinates and confirm.'
            );
            setLocationConfirmed(false);
            pushNotification('Location confirmation required.', 'warning');
          } else {
            const successMsg =
              extracted.source === 'image_ocr'
                ? 'Location successfully extracted from image using OCR.'
                : 'Location extracted successfully.';
            setLocationErrorMsg(null);
            setLocationStatusMsg(successMsg);
            // Auto-confirm clean high-confidence extractions while keeping everything editable
            setLocationConfirmed(extracted.extraction_status === 'detected');
            if (extracted.extraction_status !== 'detected') {
              setLocationNoticeMsg('Partial location detected. Please review fields and confirm.');
              pushNotification('Location confirmation required.', 'warning');
            } else {
              pushNotification(successMsg, 'success');
            }
          }
        } else {
          setLocationSource('user_manual');
          setLocationConfirmed(false);
          setLocationStatusMsg(null);
          setLocationNoticeMsg(
            extracted.ocr_error ||
              'Automatic location extraction could not identify coordinates. Please enter the field location manually.'
          );
          pushNotification('Location confirmation required.', 'warning');
        }
      } catch (err: any) {
        if (latestUploadIdRef.current !== uploadToken) return;
        setLocationSource('user_manual');
        setLocationConfirmed(false);
        setLocationStatusMsg(null);
        setLocationNoticeMsg(
          'Automatic location extraction could not identify coordinates. Please enter the field location manually.'
        );
        setLocationErrorMsg(err?.message || null);
      } finally {
        if (latestUploadIdRef.current === uploadToken) {
          setExtractingLocation(false);
        }
      }
    },
    [pushNotification, resetLocationFields]
  );

  const handleImageSearch = async () => {
    const q = locSearchQuery.trim();
    if (!q) return;
    setSearchingLoc(true);
    setLocationErrorMsg(null);
    try {
      const results = await searchLocation(q);
      setLocSearchResults(Array.isArray(results) ? results : []);
      if (!results || results.length === 0) {
        setLocationNoticeMsg('No matching places found. Try entering coordinates or clicking the map.');
      }
    } catch (err: any) {
      setLocationErrorMsg(err?.message || 'Unable to search locations.');
    } finally {
      setSearchingLoc(false);
    }
  };

  const handleSelectImageSearchResult = (item: LocationDetails) => {
    if (typeof item.latitude === 'number') setManualLat(item.latitude.toFixed(6));
    if (typeof item.longitude === 'number') setManualLon(item.longitude.toFixed(6));
    if (item.display_name) setAddress(item.display_name);
    if (item.village || item.city) setVillage(item.village || item.city || '');
    if (item.district) setDistrict(item.district);
    if (item.state) setStateName(item.state);
    if (item.pincode) setPincode(item.pincode);
    if (item.country) setCountry(item.country);
    setLocationSource('user_manual');
    setLocationConfirmed(false);
    setLocationNoticeMsg('Location selected. Click "Confirm Observation Location" to lock it in.');
    setLocSearchResults([]);
  };

  const handleConfirmImageLocation = () => {
    const check = validateCoordinatePair(manualLat, manualLon);
    if (!check.valid) {
      setLocationErrorMsg(check.error || 'Valid observation coordinates are required.');
      setLocationConfirmed(false);
      return;
    }
    setLocationErrorMsg(null);
    setLocationNoticeMsg(null);
    setLocationConfirmed(true);
    setLocationStatusMsg('Observation location confirmed.');
    pushNotification('Observation location confirmed.', 'success');
  };

  const handleQuickLeafClassify = async () => {
    if (!selectedFile) return;
    setQuickPredicting(true);
    setImageAnalysisError(null);
    try {
      const pred = await predictDisease(selectedFile);
      setQuickPrediction(pred);
    } catch (err: any) {
      setImageAnalysisError(err?.message || 'Unable to classify leaf image.');
    } finally {
      setQuickPredicting(false);
    }
  };

  const handleRunImageAnalysis = async () => {
    if (!selectedFile) {
      setImageAnalysisError('Please upload a plant image in Step 1 first.');
      return;
    }
    const coordCheck = validateCoordinatePair(manualLat, manualLon);
    if (!coordCheck.valid || coordCheck.lat === null || coordCheck.lon === null) {
      setImageAnalysisError(
        coordCheck.error || 'Please provide valid observation coordinates in Step 2.'
      );
      return;
    }
    if (!locationConfirmed) {
      setImageAnalysisError('Please confirm the observation location in Step 2 before running analysis.');
      pushNotification('Location confirmation required.', 'warning');
      return;
    }

    setAnalyzingImage(true);
    setImageAnalysisError(null);
    pushNotification('Disease analysis in progress.', 'info');

    try {
      const manualPayload = {
        latitude: coordCheck.lat,
        longitude: coordCheck.lon,
        location_source: locationSource || 'user_manual',
        village: village.trim() || undefined,
        district: district.trim() || undefined,
        state: stateName.trim() || undefined,
        country: country.trim() || undefined,
        display_name:
          address.trim() ||
          [village, district, stateName, country]
            .map((v) => v.trim())
            .filter(Boolean)
            .join(', ') ||
          undefined,
      };

      const fullRes = await runAutomaticImageAnalysis(selectedFile, 50, manualPayload);
      setImageStageIdx(IMAGE_ANALYSIS_STAGES.length - 1);
      setImageAnalysisResult(fullRes);
      setImageAdvisory(fullRes.advisory || null);

      const weatherAvailable = Boolean(
        fullRes.weather_suitability ||
          (fullRes.weather && Object.keys(fullRes.weather).length > 0)
      );
      if (!weatherAvailable) {
        pushNotification('Unable to retrieve weather information.', 'warning');
      }
      pushNotification('Analysis completed.', 'success');

      // Persist snapshot for Analysis History
      const thumb = previewUrl ? await createCompactThumbnail(previewUrl) : null;
      const locLabel =
        fullRes.location_details?.display_name ||
        [
          fullRes.location_details?.village || village,
          fullRes.location_details?.district || district,
          fullRes.location_details?.state || stateName,
        ]
          .filter(Boolean)
          .join(', ') ||
        `${coordCheck.lat.toFixed(4)}, ${coordCheck.lon.toFixed(4)}`;

      saveReportToLocalHistory({
        id: fullRes.analysis_id || `img-${Date.now()}`,
        createdAt: fullRes.timestamp || new Date().toISOString(),
        mediaType: 'image',
        mediaName: selectedFile.name,
        thumbnailDataUrl: thumb,
        predictedDisease: fullRes.disease_prediction?.predicted_class || 'Unknown',
        confidence: fullRes.disease_prediction?.confidence ?? 0,
        locationLabel: locLabel,
        analysisResult: fullRes,
        advisory: fullRes.advisory || null,
      });
    } catch (err: any) {
      setImageAnalysisError(err?.message || 'Disease analysis failed. Please try again.');
      pushNotification('Disease analysis encountered an error.', 'error');
    } finally {
      setAnalyzingImage(false);
    }
  };

  const handleRefineImageAdvisory = async (ctx: {
    crop_stage: string;
    soil_test_info: string;
    fertilizer_history: string;
  }) => {
    if (!imageAnalysisResult) return;
    const pred = imageAnalysisResult.disease_prediction;
    const loc = imageAnalysisResult.location_details || {};
    const updated = await generateAdvisory({
      predicted_disease: pred.predicted_class,
      confidence: pred.confidence,
      class_probabilities: pred.class_probabilities,
      media_type: 'image',
      media_reference: selectedFile?.name,
      latitude: imageAnalysisResult.coordinates?.latitude,
      longitude: imageAnalysisResult.coordinates?.longitude,
      district: loc.district || district || undefined,
      state: loc.state || stateName || undefined,
      location_name: loc.display_name || address || undefined,
      crop_stage: ctx.crop_stage || undefined,
      soil_test_info: ctx.soil_test_info || undefined,
      fertilizer_history: ctx.fertilizer_history || undefined,
    });
    setImageAdvisory(updated);
    pushNotification('Agricultural recommendations updated for field context.', 'success');
  };

  // ==========================================================
  // VIDEO UPLOAD & FULL ANALYSIS HANDLERS
  // ==========================================================
  const handleSelectVideo = async (rawFile: File) => {
    const ext = rawFile.name.split('.').pop()?.toLowerCase() || '';
    if (!ALLOWED_VIDEO_EXTS.includes(ext)) {
      setVideoError('Unsupported video format. Please upload MP4, MOV, or WEBM video.');
      return;
    }

    setVideoError(null);
    setVideoAnalysisResult(null);
    setVideoFullResult(null);
    setVideoAdvisory(null);

    let safeFile: File;
    try {
      safeFile = await snapshotFileInMemory(rawFile);
    } catch {
      setVideoError('Unable to read the selected video file.');
      return;
    }

    const objUrl = URL.createObjectURL(safeFile);
    setVideoFile(safeFile);
    setVideoPreview((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return objUrl;
    });
    pushNotification('Video uploaded. Inspecting frame predictions...', 'info');

    setVideoUploading(true);
    try {
      const frameSummary = await analyzeVideoFile(safeFile);
      setVideoAnalysisResult(frameSummary);
      pushNotification('Video frame sampling completed.', 'success');
    } catch (err: any) {
      setVideoError(err?.message || 'Unable to inspect video frames.');
    } finally {
      setVideoUploading(false);
    }
  };

  const handleRemoveVideo = () => {
    if (videoPreview) URL.revokeObjectURL(videoPreview);
    setVideoFile(null);
    setVideoPreview(null);
    setVideoAnalysisResult(null);
    setVideoFullResult(null);
    setVideoAdvisory(null);
    setVideoError(null);
  };

  const handleVideoLocationSearch = async () => {
    const q = videoSearchQuery.trim();
    if (!q) return;
    setVideoSearchingLoc(true);
    setVideoError(null);
    try {
      const results = await searchLocation(q);
      setVideoSearchResults(Array.isArray(results) ? results : []);
    } catch (err: any) {
      setVideoError(err?.message || 'Location search failed.');
    } finally {
      setVideoSearchingLoc(false);
    }
  };

  const handleSelectVideoSearchResult = (item: LocationDetails) => {
    if (typeof item.latitude === 'number') setVideoLat(item.latitude.toFixed(6));
    if (typeof item.longitude === 'number') setVideoLon(item.longitude.toFixed(6));
    setVideoVillage(item.village || item.city || '');
    setVideoDistrict(item.district || '');
    setVideoState(item.state || '');
    setVideoCountry(item.country || '');
    setVideoLocationConfirmed(false);
    setVideoSearchResults([]);
  };

  const handleVideoMapPinChange = async (lat: number, lon: number) => {
    setVideoLat(lat.toFixed(6));
    setVideoLon(lon.toFixed(6));
    setVideoLocationConfirmed(false);
    try {
      const rev = await reverseGeocode(lat, lon);
      if (rev.village || rev.city) setVideoVillage(rev.village || rev.city || '');
      if (rev.district) setVideoDistrict(rev.district);
      if (rev.state) setVideoState(rev.state);
      if (rev.country) setVideoCountry(rev.country);
    } catch {
      // coordinates still updated
    }
  };

  const handleConfirmVideoLocation = () => {
    const check = validateCoordinatePair(videoLat, videoLon);
    if (!check.valid) {
      setVideoError(check.error || 'Please provide valid coordinates.');
      setVideoLocationConfirmed(false);
      return;
    }
    setVideoError(null);
    setVideoLocationConfirmed(true);
    pushNotification('Video observation location confirmed.', 'success');
  };

  const handleExecuteVideoAnalysis = async () => {
    if (!videoFile) {
      setVideoError('Please upload a plant video first.');
      return;
    }
    const check = validateCoordinatePair(videoLat, videoLon);
    if (!check.valid || check.lat === null || check.lon === null) {
      setVideoError(check.error || 'Please enter valid observation coordinates.');
      return;
    }
    if (!videoLocationConfirmed) {
      setVideoError('Please confirm the observation location before running video analysis.');
      return;
    }

    setAnalyzingVideoPipeline(true);
    setVideoError(null);
    pushNotification('Video disease analysis in progress.', 'info');

    try {
      const displayName = [videoVillage, videoDistrict, videoState, videoCountry]
        .map((v) => v.trim())
        .filter(Boolean)
        .join(', ');

      const res = await analyzeVideoWithMultipart(videoFile, {
        latitude: check.lat,
        longitude: check.lon,
        village: videoVillage.trim() || undefined,
        district: videoDistrict.trim() || undefined,
        state: videoState.trim() || undefined,
        country: videoCountry.trim() || undefined,
        display_name: displayName || undefined,
        location_source: 'user_manual',
      });

      setVideoStageIdx(VIDEO_ANALYSIS_STAGES.length - 1);
      setVideoFullResult(res);
      setVideoAdvisory(res.advisory || null);
      if (res.video_analysis) {
        setVideoAnalysisResult(res.video_analysis);
      }
      pushNotification('Video analysis completed.', 'success');

      saveReportToLocalHistory({
        id: res.analysis_id || `vid-${Date.now()}`,
        createdAt: res.timestamp || new Date().toISOString(),
        mediaType: 'video',
        mediaName: videoFile.name,
        thumbnailDataUrl: null,
        predictedDisease: res.disease_prediction?.predicted_class || 'Unknown',
        confidence: res.disease_prediction?.confidence ?? 0,
        locationLabel: displayName || `${check.lat.toFixed(4)}, ${check.lon.toFixed(4)}`,
        analysisResult: res,
        advisory: res.advisory || null,
      });
    } catch (err: any) {
      setVideoError(err?.message || 'Video disease analysis failed.');
    } finally {
      setAnalyzingVideoPipeline(false);
    }
  };

  const handleRefineVideoAdvisory = async (ctx: {
    crop_stage: string;
    soil_test_info: string;
    fertilizer_history: string;
  }) => {
    if (!videoFullResult) return;
    const pred = videoFullResult.disease_prediction;
    const loc = videoFullResult.location_details || {};
    const updated = await generateAdvisory({
      predicted_disease: pred.predicted_class,
      confidence: pred.confidence,
      class_probabilities: pred.class_probabilities,
      media_type: 'video',
      media_reference: videoFile?.name,
      latitude: videoFullResult.coordinates?.latitude,
      longitude: videoFullResult.coordinates?.longitude,
      district: loc.district || videoDistrict || undefined,
      state: loc.state || videoState || undefined,
      location_name: loc.display_name || undefined,
      crop_stage: ctx.crop_stage || undefined,
      soil_test_info: ctx.soil_test_info || undefined,
      fertilizer_history: ctx.fertilizer_history || undefined,
      frame_predictions: videoAnalysisResult?.frame_predictions || null,
    });
    setVideoAdvisory(updated);
    pushNotification('Video recommendations updated for field context.', 'success');
  };

  // Parsed coordinates for image map
  const parsedMapCoords = useMemo(() => {
    const check = validateCoordinatePair(manualLat, manualLon);
    if (check.valid && check.lat !== null && check.lon !== null) {
      return { hasPin: true, lat: check.lat, lon: check.lon };
    }
    // Neutral agricultural India view center when no coordinates entered yet
    return { hasPin: false, lat: 20.5937, lon: 78.9629 };
  }, [manualLat, manualLon]);

  const mapPopupLabel = useMemo(() => {
    return (
      address.trim() ||
      [village, district, stateName, country].map((s) => s.trim()).filter(Boolean).join(', ') ||
      'Selected Observation Site'
    );
  }, [address, village, district, stateName, country]);

  const navItems: { id: NavTab; label: string; icon: React.ReactNode }[] = [
    { id: 'analyze', label: 'Analyze', icon: <ScanSearch className="w-4 h-4" /> },
    { id: 'video', label: 'Video Analysis', icon: <Video className="w-4 h-4" /> },
    { id: 'models', label: 'Model Dashboard', icon: <LayoutDashboard className="w-4 h-4" /> },
    { id: 'history', label: 'Analysis History', icon: <History className="w-4 h-4" /> },
  ];

  const canRunImageAnalysis =
    Boolean(selectedFile) &&
    locationConfirmed &&
    !analyzingImage &&
    validateCoordinatePair(manualLat, manualLon).valid;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50/50 text-slate-900">
      {/* ========================================================== */}
      {/* STICKY NAVIGATION BAR */}
      {/* ========================================================== */}
      <header className="sticky top-0 z-40 bg-white/95 backdrop-blur border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between gap-4">
          {/* Left: Logo + Brand */}
          <button
            type="button"
            onClick={() => setActiveTab('analyze')}
            className="flex items-center gap-3 text-left focus:outline-none"
          >
            <div className="w-10 h-10 rounded-xl bg-emerald-800 text-white flex items-center justify-center shadow-sm shrink-0">
              <Sprout className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm sm:text-base font-bold text-slate-900 leading-tight">
                Geo-Aware Multimodal AI
              </div>
              <div className="text-[11px] sm:text-xs font-medium text-emerald-800 leading-tight">
                Plant Disease Prediction &amp; Advisory
              </div>
            </div>
          </button>

          {/* Center: Navigation Links */}
          <nav className="hidden md:flex items-center gap-1 bg-slate-100/80 p-1 rounded-xl border border-slate-200/80">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`relative px-3.5 py-2 rounded-lg text-xs font-semibold inline-flex items-center gap-2 transition ${
                    active
                      ? 'bg-emerald-50 text-emerald-900 border border-emerald-200 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-white/70 border border-transparent'
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                  {active && (
                    <span className="absolute -bottom-1 left-4 right-4 h-0.5 rounded-full bg-emerald-800" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right: Notifications & Profile */}
          <div className="flex items-center gap-2 relative">
            {/* Notifications Menu */}
            <div className="relative">
              <button
                type="button"
                aria-label="Notifications"
                onClick={() => {
                  setNotificationsOpen((o) => !o);
                  setProfileOpen(false);
                }}
                className="relative w-9 h-9 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 flex items-center justify-center text-slate-600 transition"
              >
                <Bell className="w-4 h-4" />
                {notifications.length > 0 && (
                  <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-emerald-700" />
                )}
              </button>

              {notificationsOpen && (
                <div className="absolute right-0 mt-2 w-80 bg-white rounded-2xl border border-slate-200 shadow-xl p-3 z-50">
                  <div className="flex items-center justify-between px-1 pb-2 border-b border-slate-100">
                    <span className="text-xs font-bold text-slate-900">Operational Updates</span>
                    <button
                      type="button"
                      onClick={() => setNotifications([])}
                      className="text-[11px] font-semibold text-emerald-800 hover:underline"
                    >
                      Clear
                    </button>
                  </div>
                  <div className="mt-2 max-h-60 overflow-y-auto space-y-2">
                    {notifications.length === 0 ? (
                      <p className="text-xs text-slate-500 py-4 text-center">No recent updates.</p>
                    ) : (
                      notifications.map((n) => (
                        <div
                          key={n.id}
                          className="rounded-xl bg-slate-50 border border-slate-100 p-2.5 flex items-start justify-between gap-2"
                        >
                          <span className="text-xs text-slate-700 leading-snug">{n.message}</span>
                          <span className="text-[10px] text-slate-400 shrink-0">{n.time}</span>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              )}
            </div>

            {/* User Profile Menu */}
            <div className="relative">
              <button
                type="button"
                aria-label="User profile menu"
                onClick={() => {
                  setProfileOpen((o) => !o);
                  setNotificationsOpen(false);
                }}
                className="h-9 pl-2 pr-3 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 flex items-center gap-2 text-xs font-semibold text-slate-700 transition"
              >
                <span className="w-6 h-6 rounded-full bg-emerald-100 text-emerald-900 flex items-center justify-center">
                  <User className="w-3.5 h-3.5" />
                </span>
                <span className="hidden sm:inline">Researcher</span>
              </button>

              {profileOpen && (
                <div className="absolute right-0 mt-2 w-60 bg-white rounded-2xl border border-slate-200 shadow-xl p-2 z-50">
                  <div className="px-3 py-2 border-b border-slate-100">
                    <div className="text-xs font-bold text-slate-900">Agricultural Field Workspace</div>
                    <div className="text-[11px] text-slate-500">Rice Disease Diagnostic Console</div>
                  </div>
                  <div className="py-1 space-y-0.5">
                    <button
                      type="button"
                      onClick={() => {
                        setActiveTab('history');
                        setProfileOpen(false);
                      }}
                      className="w-full text-left px-3 py-2 rounded-lg text-xs font-medium text-slate-700 hover:bg-emerald-50 hover:text-emerald-900 flex items-center gap-2"
                    >
                      <History className="w-3.5 h-3.5" /> Saved Analysis Reports
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        handleRemoveImage();
                        handleRemoveVideo();
                        setProfileOpen(false);
                      }}
                      className="w-full text-left px-3 py-2 rounded-lg text-xs font-medium text-slate-700 hover:bg-slate-100 flex items-center gap-2"
                    >
                      <RotateCcw className="w-3.5 h-3.5" /> Reset Current Session
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Mobile Nav Toggle */}
            <button
              type="button"
              aria-label="Toggle navigation menu"
              onClick={() => setMobileNavOpen((o) => !o)}
              className="md:hidden w-9 h-9 rounded-lg border border-slate-200 bg-white flex items-center justify-center text-slate-700"
            >
              {mobileNavOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
            </button>
          </div>
        </div>

        {/* Mobile Nav Drawer */}
        {mobileNavOpen && (
          <div className="md:hidden border-t border-slate-200 bg-white px-4 py-3 grid grid-cols-2 gap-2">
            {navItems.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(item.id);
                    setMobileNavOpen(false);
                  }}
                  className={`px-3 py-2.5 rounded-xl text-xs font-semibold flex items-center gap-2 border ${
                    active
                      ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                      : 'bg-white border-slate-200 text-slate-700'
                  }`}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </header>

      {/* ========================================================== */}
      {/* HERO SECTION */}
      {/* ========================================================== */}
      <section className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-7 sm:py-9">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
            <div className="lg:col-span-8 space-y-4">
              <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
                Rice Plant Disease Analysis
              </h1>
              <p className="text-sm sm:text-base text-slate-600 max-w-2xl leading-relaxed">
                Upload a leaf photograph or field video to detect rice diseases, evaluate local
                weather and nearby disease risk, and receive practical agricultural
                recommendations.
              </p>

              {/* Three compact feature indicators */}
              <div className="flex flex-wrap gap-2.5 pt-1">
                <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-50 border border-emerald-200 text-xs font-semibold text-emerald-900">
                  <Microscope className="w-3.5 h-3.5 text-emerald-800" />
                  AI Disease Detection
                </span>
                <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-50 border border-emerald-200 text-xs font-semibold text-emerald-900">
                  <CloudSun className="w-3.5 h-3.5 text-emerald-800" />
                  Location &amp; Weather Analysis
                </span>
                <span className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-50 border border-emerald-200 text-xs font-semibold text-emerald-900">
                  <ShieldCheck className="w-3.5 h-3.5 text-emerald-800" />
                  Evidence-Based Agricultural Advisory
                </span>
              </div>
            </div>

            {/* Right-side subtle rice-field image */}
            <div className="lg:col-span-4">
              <div className="relative h-40 sm:h-48 w-full rounded-2xl overflow-hidden border border-slate-200 shadow-sm bg-emerald-950/5">
                <img
                  src="/images/rice-field-hero.jpg"
                  alt="Healthy green rice paddy field at sunrise"
                  className="w-full h-full object-cover"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-slate-900/35 via-transparent to-transparent" />
                <div className="absolute bottom-3 left-3 right-3 flex items-center justify-between text-white">
                  <span className="text-xs font-semibold drop-shadow">
                    Field Decision Support
                  </span>
                  <span className="text-[11px] bg-emerald-900/80 backdrop-blur px-2.5 py-0.5 rounded-full border border-white/20">
                    Rice Crop Health
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ========================================================== */}
      {/* MAIN CONTENT */}
      {/* ========================================================== */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {/* ======================================================== */}
        {/* TAB 1: ANALYZE (3-STEP GUIDED WORKFLOW) */}
        {/* ======================================================== */}
        {activeTab === 'analyze' && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
              {/* LEFT COLUMN: STEP 1 & STEP 3 */}
              <div className="lg:col-span-5 space-y-6">
                {/* STEP 1 – Upload Plant Image */}
                <section className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-800">
                        Step 1
                      </span>
                      <h2 className="text-lg font-bold text-slate-900">Upload Plant Image</h2>
                    </div>
                    <ImageIcon className="w-5 h-5 text-emerald-800" />
                  </div>

                  <p className="text-xs text-slate-600">
                    Drag and drop a clear close-up rice leaf image or select a file (JPG, JPEG, PNG).
                  </p>

                  <input
                    ref={imageInputRef}
                    type="file"
                    accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) handleImageFileSelected(file);
                    }}
                  />

                  {!previewUrl ? (
                    <div
                      onDragOver={(e) => {
                        e.preventDefault();
                        setIsDraggingImage(true);
                      }}
                      onDragLeave={() => setIsDraggingImage(false)}
                      onDrop={(e) => {
                        e.preventDefault();
                        setIsDraggingImage(false);
                        const file = e.dataTransfer.files?.[0];
                        if (file) handleImageFileSelected(file);
                      }}
                      className={`border-2 border-dashed rounded-2xl p-7 text-center transition ${
                        isDraggingImage
                          ? 'border-emerald-700 bg-emerald-50/70'
                          : 'border-slate-300 bg-slate-50/60 hover:border-emerald-600'
                      }`}
                    >
                      <div className="w-12 h-12 mx-auto rounded-full bg-emerald-50 border border-emerald-200 flex items-center justify-center text-emerald-800 mb-3">
                        <Upload className="w-5 h-5" />
                      </div>
                      <p className="text-sm font-semibold text-slate-800">
                        Drop your rice leaf photograph here
                      </p>
                      <p className="text-xs text-slate-500 mt-1 mb-4">
                        Supports JPG, JPEG, and PNG with or without embedded GPS details
                      </p>
                      <button
                        type="button"
                        onClick={() => imageInputRef.current?.click()}
                        className="px-4 py-2.5 rounded-xl bg-emerald-800 hover:bg-emerald-900 text-white text-xs font-semibold inline-flex items-center gap-2 shadow-sm transition"
                      >
                        <Upload className="w-3.5 h-3.5" />
                        Browse Image
                      </button>
                    </div>
                  ) : (
                    <div className="space-y-3">
                      <div className="relative rounded-2xl overflow-hidden border border-slate-200 bg-slate-900/5">
                        <img
                          src={previewUrl}
                          alt="Uploaded rice plant leaf specimen"
                          className="w-full max-h-72 object-contain bg-slate-900/5"
                        />
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5">
                        <div className="min-w-0">
                          <div className="text-xs font-semibold text-slate-900 truncate">
                            {selectedFile?.name}
                          </div>
                          <div className="text-[11px] text-slate-500">
                            {selectedFile ? formatFileSize(selectedFile.size) : ''}
                          </div>
                        </div>
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => imageInputRef.current?.click()}
                            className="px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 inline-flex items-center gap-1.5"
                          >
                            <RefreshCw className="w-3.5 h-3.5" />
                            Replace
                          </button>
                          <button
                            type="button"
                            onClick={handleRemoveImage}
                            className="px-3 py-1.5 rounded-lg border border-rose-200 bg-rose-50 hover:bg-rose-100 text-xs font-semibold text-rose-700 inline-flex items-center gap-1.5"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                            Remove
                          </button>
                        </div>
                      </div>
                    </div>
                  )}

                  {imageStatusMsg && (
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-3.5 py-2.5 text-xs font-medium text-emerald-900 flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
                      <span>{imageStatusMsg}</span>
                    </div>
                  )}

                  {imageErrorMsg && (
                    <div className="rounded-xl bg-rose-50 border border-rose-200 px-3.5 py-2.5 text-xs font-medium text-rose-800 flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
                      <span>{imageErrorMsg}</span>
                    </div>
                  )}
                </section>

                {/* STEP 3 – Disease Analysis */}
                <section className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 space-y-4">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-800">
                        Step 3
                      </span>
                      <h2 className="text-lg font-bold text-slate-900">Disease Analysis</h2>
                    </div>
                    <Microscope className="w-5 h-5 text-emerald-800" />
                  </div>

                  <p className="text-xs text-slate-600 leading-relaxed">
                    Runs visual leaf diagnosis, searches nearby historical outbreaks, evaluates
                    current weather suitability, and prepares tailored agricultural guidance.
                  </p>

                  {/* Readiness summary */}
                  <div className="grid grid-cols-2 gap-2.5 text-xs">
                    <div
                      className={`rounded-xl border px-3 py-2.5 flex items-center gap-2 ${
                        selectedFile
                          ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                          : 'bg-slate-50 border-slate-200 text-slate-500'
                      }`}
                    >
                      <CheckCircle2 className="w-4 h-4 shrink-0" />
                      <span className="font-semibold truncate">
                        {selectedFile ? 'Image Ready' : 'Image Pending'}
                      </span>
                    </div>
                    <div
                      className={`rounded-xl border px-3 py-2.5 flex items-center gap-2 ${
                        locationConfirmed
                          ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                          : 'bg-amber-50 border-amber-200 text-amber-900'
                      }`}
                    >
                      <MapPin className="w-4 h-4 shrink-0" />
                      <span className="font-semibold truncate">
                        {locationConfirmed ? 'Location Confirmed' : 'Confirm Location'}
                      </span>
                    </div>
                  </div>

                  {/* Primary & Secondary CTAs */}
                  <div className="flex flex-col sm:flex-row gap-2.5">
                    <button
                      type="button"
                      onClick={handleRunImageAnalysis}
                      disabled={!canRunImageAnalysis}
                      className="flex-1 py-3 px-4 rounded-xl bg-emerald-800 hover:bg-emerald-900 disabled:bg-slate-300 text-white text-sm font-bold inline-flex items-center justify-center gap-2 shadow-sm transition"
                    >
                      {analyzingImage ? (
                        <>
                          <Loader2 className="w-4 h-4 animate-spin" />
                          Running Disease Analysis...
                        </>
                      ) : (
                        <>
                          <Play className="w-4 h-4" />
                          Run Disease Analysis
                        </>
                      )}
                    </button>

                    {selectedFile && !analyzingImage && (
                      <button
                        type="button"
                        onClick={handleQuickLeafClassify}
                        disabled={quickPredicting}
                        className="px-3.5 py-3 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 inline-flex items-center justify-center gap-1.5 transition"
                      >
                        {quickPredicting ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <ScanSearch className="w-3.5 h-3.5 text-emerald-800" />
                        )}
                        Quick Leaf Scan
                      </button>
                    )}
                  </div>

                  {/* Quick Leaf Scan summary if clicked */}
                  {quickPrediction && !imageAnalysisResult && (
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3.5 space-y-1">
                      <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-800">
                        Quick Visual Scan
                      </div>
                      <div className="text-sm font-bold text-slate-900">
                        {quickPrediction.predicted_disease} (
                        {(quickPrediction.confidence * 100).toFixed(1)}%)
                      </div>
                      <p className="text-xs text-slate-600">
                        Confirm the observation location and select &ldquo;Run Disease Analysis&rdquo;
                        for full weather, historical risk, and farmer recommendations.
                      </p>
                    </div>
                  )}

                  {/* 5-Stage Progress Indicator */}
                  {analyzingImage && (
                    <div className="rounded-2xl bg-emerald-50/70 border border-emerald-200 p-4 space-y-2.5">
                      <div className="text-xs font-bold text-emerald-900">
                        Disease analysis in progress...
                      </div>
                      <div className="space-y-2">
                        {IMAGE_ANALYSIS_STAGES.map((stage, idx) => {
                          const completed = idx < imageStageIdx;
                          const current = idx === imageStageIdx;
                          return (
                            <div
                              key={stage}
                              className={`flex items-center gap-2.5 text-xs ${
                                completed
                                  ? 'text-emerald-900 font-semibold'
                                  : current
                                    ? 'text-slate-900 font-bold'
                                    : 'text-slate-400'
                              }`}
                            >
                              {completed ? (
                                <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
                              ) : current ? (
                                <Loader2 className="w-4 h-4 text-emerald-800 animate-spin shrink-0" />
                              ) : (
                                <span className="w-4 h-4 rounded-full border border-slate-300 shrink-0" />
                              )}
                              <span>{stage}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {imageAnalysisError && (
                    <div className="rounded-xl bg-rose-50 border border-rose-200 px-3.5 py-2.5 text-xs font-medium text-rose-800 flex items-start gap-2">
                      <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                      <span>{imageAnalysisError}</span>
                    </div>
                  )}
                </section>
              </div>

              {/* RIGHT COLUMN: STEP 2 – OBSERVATION LOCATION */}
              <div className="lg:col-span-7">
                <section className="bg-white rounded-2xl border border-slate-200 shadow-sm p-6 space-y-5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <span className="text-[11px] font-bold uppercase tracking-wider text-emerald-800">
                        Step 2
                      </span>
                      <h2 className="text-lg font-bold text-slate-900">Observation Location</h2>
                    </div>

                    <div className="flex items-center gap-2">
                      {extractingLocation && (
                        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-xs font-semibold text-emerald-900">
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                          Detecting Location...
                        </span>
                      )}
                      {!extractingLocation && selectedFile && (
                        <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-slate-100 border border-slate-200 text-xs font-semibold text-slate-700">
                          <Compass className="w-3.5 h-3.5 text-emerald-800" />
                          {locationSource === 'image_exif'
                            ? 'Source: EXIF'
                            : locationSource === 'image_ocr'
                              ? 'Source: OCR'
                              : 'Source: MANUAL'}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* Operational Location Banners */}
                  {locationStatusMsg && !locationErrorMsg && (
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-3.5 py-2.5 text-xs font-medium text-emerald-900 flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
                      <span>{locationStatusMsg}</span>
                    </div>
                  )}

                  {locationNoticeMsg && (
                    <div className="rounded-xl bg-amber-50 border border-amber-200 px-3.5 py-2.5 text-xs font-medium text-amber-900 flex items-start gap-2">
                      <Info className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                      <div className="space-y-2 flex-1">
                        <p>{locationNoticeMsg}</p>

                        {/* Conflict selector when EXIF & OCR coordinates disagree */}
                        {extractionResponse?.has_conflict &&
                          (extractionResponse.exif_coordinates ||
                            extractionResponse.ocr_coordinates) && (
                            <div className="flex flex-wrap gap-2 pt-1">
                              {extractionResponse.exif_coordinates && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    applyCoordinatesAndGeocode(
                                      extractionResponse.exif_coordinates!.latitude,
                                      extractionResponse.exif_coordinates!.longitude,
                                      'image_exif'
                                    )
                                  }
                                  className="px-3 py-1.5 rounded-lg bg-white border border-amber-300 text-xs font-semibold text-amber-900 hover:bg-amber-100"
                                >
                                  Use Photo GPS (
                                  {extractionResponse.exif_coordinates.latitude.toFixed(4)},{' '}
                                  {extractionResponse.exif_coordinates.longitude.toFixed(4)})
                                </button>
                              )}
                              {extractionResponse.ocr_coordinates && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    applyCoordinatesAndGeocode(
                                      extractionResponse.ocr_coordinates!.latitude,
                                      extractionResponse.ocr_coordinates!.longitude,
                                      'image_ocr'
                                    )
                                  }
                                  className="px-3 py-1.5 rounded-lg bg-white border border-amber-300 text-xs font-semibold text-amber-900 hover:bg-amber-100"
                                >
                                  Use Printed Text (
                                  {extractionResponse.ocr_coordinates.latitude.toFixed(4)},{' '}
                                  {extractionResponse.ocr_coordinates.longitude.toFixed(4)})
                                </button>
                              )}
                            </div>
                          )}
                      </div>
                    </div>
                  )}

                  {locationErrorMsg && (
                    <div className="rounded-xl bg-rose-50 border border-rose-200 px-3.5 py-2.5 text-xs font-medium text-rose-800 flex items-center gap-2">
                      <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0" />
                      <span>{locationErrorMsg}</span>
                    </div>
                  )}

                  {/* Location Search */}
                  <div className="space-y-1.5">
                    <label className="block text-xs font-semibold text-slate-700">
                      Search Village, District, City, or Address
                    </label>
                    <div className="flex gap-2">
                      <input
                        type="text"
                        value={locSearchQuery}
                        onChange={(e) => setLocSearchQuery(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') handleImageSearch();
                        }}
                        placeholder="Type location name (e.g., Thanjavur, Tamil Nadu or Cuttack, Odisha)"
                        className="flex-1 rounded-xl border border-slate-200 px-3.5 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-emerald-700/20 focus:border-emerald-700"
                      />
                      <button
                        type="button"
                        onClick={handleImageSearch}
                        disabled={searchingLoc}
                        className="px-4 py-2 rounded-xl bg-emerald-800 hover:bg-emerald-900 text-white text-xs font-semibold inline-flex items-center gap-1.5 disabled:opacity-60 transition"
                      >
                        {searchingLoc ? (
                          <Loader2 className="w-3.5 h-3.5 animate-spin" />
                        ) : (
                          <Search className="w-3.5 h-3.5" />
                        )}
                        Search
                      </button>
                    </div>

                    {locSearchResults.length > 0 && (
                      <div className="rounded-xl border border-slate-200 bg-white shadow-md divide-y divide-slate-100 max-h-48 overflow-y-auto">
                        {locSearchResults.map((item, idx) => (
                          <button
                            key={idx}
                            type="button"
                            onClick={() => handleSelectImageSearchResult(item)}
                            className="w-full text-left px-3.5 py-2.5 text-xs text-slate-800 hover:bg-emerald-50 flex items-start gap-2"
                          >
                            <MapPin className="w-3.5 h-3.5 text-emerald-700 shrink-0 mt-0.5" />
                            <span>
                              {item.display_name ||
                                [item.village, item.district, item.state, item.country]
                                  .filter(Boolean)
                                  .join(', ')}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}
                  </div>

                  {/* Structured Address & Coordinate Inputs */}
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                    <div className="sm:col-span-2">
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Address
                      </label>
                      <input
                        type="text"
                        value={address}
                        onChange={(e) => {
                          setAddress(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="Field address or locality"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Plus Code (if available)
                      </label>
                      <input
                        type="text"
                        value={plusCode}
                        onChange={(e) => setPlusCode(e.target.value)}
                        placeholder="e.g. 7M42..."
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>

                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Latitude *
                      </label>
                      <input
                        type="text"
                        value={manualLat}
                        onChange={(e) => {
                          setManualLat(e.target.value);
                          setLocationSource('user_manual');
                          setLocationConfirmed(false);
                        }}
                        placeholder="e.g. 15.828126"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs font-mono text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Longitude *
                      </label>
                      <input
                        type="text"
                        value={manualLon}
                        onChange={(e) => {
                          setManualLon(e.target.value);
                          setLocationSource('user_manual');
                          setLocationConfirmed(false);
                        }}
                        placeholder="e.g. 80.352241"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs font-mono text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Village / Town
                      </label>
                      <input
                        type="text"
                        value={village}
                        onChange={(e) => {
                          setVillage(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="Village or Town"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>

                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        District
                      </label>
                      <input
                        type="text"
                        value={district}
                        onChange={(e) => {
                          setDistrict(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="District"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        State
                      </label>
                      <input
                        type="text"
                        value={stateName}
                        onChange={(e) => {
                          setStateName(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="State"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        PIN Code
                      </label>
                      <input
                        type="text"
                        value={pincode}
                        onChange={(e) => {
                          setPincode(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="Postal / PIN code"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>

                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Country
                      </label>
                      <input
                        type="text"
                        value={country}
                        onChange={(e) => {
                          setCountry(e.target.value);
                          setLocationConfirmed(false);
                        }}
                        placeholder="Country"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Capture Date
                      </label>
                      <input
                        type="text"
                        value={captureDate}
                        onChange={(e) => setCaptureDate(e.target.value)}
                        placeholder="YYYY-MM-DD"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                    <div>
                      <label className="block text-[11px] font-semibold text-slate-600 mb-1">
                        Capture Time
                      </label>
                      <input
                        type="text"
                        value={captureTime}
                        onChange={(e) => setCaptureTime(e.target.value)}
                        placeholder="HH:MM"
                        className="w-full rounded-xl border border-slate-200 px-3 py-2 text-xs text-slate-900"
                      />
                    </div>
                  </div>

                  {/* Interactive Map */}
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs text-slate-600">
                      <span className="font-semibold">
                        Interactive Field Map (click or drag marker to refine site)
                      </span>
                      {parsedMapCoords.hasPin && (
                        <span className="font-mono text-[11px] text-emerald-800">
                          {parsedMapCoords.lat.toFixed(5)}, {parsedMapCoords.lon.toFixed(5)}
                        </span>
                      )}
                    </div>

                    <div className="h-64 w-full rounded-2xl overflow-hidden border border-slate-200">
                      <LeafletMap
                        latitude={parsedMapCoords.lat}
                        longitude={parsedMapCoords.lon}
                        hasMarker={parsedMapCoords.hasPin}
                        zoom={parsedMapCoords.hasPin ? 13 : 5}
                        interactive={true}
                        locationName={mapPopupLabel}
                        onLocationChange={(lat, lon) =>
                          applyCoordinatesAndGeocode(lat, lon, 'user_manual')
                        }
                      />
                    </div>
                  </div>

                  {/* Confirm Observation Location Button */}
                  <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                    <p className="text-xs text-slate-500">
                      Verify the coordinates on the map before starting disease analysis.
                    </p>
                    <button
                      type="button"
                      onClick={handleConfirmImageLocation}
                      className={`px-5 py-2.5 rounded-xl text-xs font-bold inline-flex items-center gap-2 transition shadow-sm ${
                        locationConfirmed
                          ? 'bg-emerald-50 text-emerald-900 border border-emerald-300'
                          : 'bg-emerald-800 hover:bg-emerald-900 text-white'
                      }`}
                    >
                      <CheckCircle2 className="w-4 h-4" />
                      {locationConfirmed
                        ? 'Observation Location Confirmed'
                        : 'Confirm Observation Location'}
                    </button>
                  </div>
                </section>
              </div>
            </div>

            {/* FULL ANALYSIS DASHBOARD (SECTIONS A – G) */}
            {(imageAnalysisResult || imageAdvisory) && (
              <DiseaseResultsDashboard
                analysisResult={imageAnalysisResult}
                advisory={imageAdvisory}
                mediaPreviewUrl={previewUrl}
                mediaType="image"
                loading={analyzingImage}
                onRefineWithContext={handleRefineImageAdvisory}
              />
            )}
          </div>
        )}

        {/* ======================================================== */}
        {/* TAB 2: VIDEO ANALYSIS */}
        {/* ======================================================== */}
        {activeTab === 'video' && (
          <div className="space-y-6">
            <VideoAnalysisSection
              videoFile={videoFile}
              videoPreview={videoPreview}
              videoUploading={videoUploading}
              videoAnalysisResult={videoAnalysisResult}
              videoError={videoError}
              manualLat={videoLat}
              manualLon={videoLon}
              village={videoVillage}
              district={videoDistrict}
              state={videoState}
              country={videoCountry}
              locationConfirmed={videoLocationConfirmed}
              searchQuery={videoSearchQuery}
              searchResults={videoSearchResults}
              searchingLocation={videoSearchingLoc}
              analyzing={analyzingVideoPipeline}
              analysisStages={VIDEO_ANALYSIS_STAGES}
              currentStageIdx={videoStageIdx}
              onSelectVideo={handleSelectVideo}
              onRemoveVideo={handleRemoveVideo}
              onSearchQueryChange={setVideoSearchQuery}
              onLocationSearch={handleVideoLocationSearch}
              onSelectSearchResult={handleSelectVideoSearchResult}
              onManualLatChange={(v) => {
                setVideoLat(v);
                setVideoLocationConfirmed(false);
              }}
              onManualLonChange={(v) => {
                setVideoLon(v);
                setVideoLocationConfirmed(false);
              }}
              onVillageChange={(v) => {
                setVideoVillage(v);
                setVideoLocationConfirmed(false);
              }}
              onDistrictChange={(v) => {
                setVideoDistrict(v);
                setVideoLocationConfirmed(false);
              }}
              onStateChange={(v) => {
                setVideoState(v);
                setVideoLocationConfirmed(false);
              }}
              onCountryChange={(v) => {
                setVideoCountry(v);
                setVideoLocationConfirmed(false);
              }}
              onMapPinChange={handleVideoMapPinChange}
              onConfirmLocation={handleConfirmVideoLocation}
              onExecuteVideoAnalysis={handleExecuteVideoAnalysis}
            />

            {(videoFullResult || videoAdvisory) && (
              <DiseaseResultsDashboard
                analysisResult={videoFullResult}
                advisory={videoAdvisory}
                mediaPreviewUrl={videoPreview}
                mediaType="video"
                videoFrames={videoAnalysisResult?.frame_predictions || null}
                loading={analyzingVideoPipeline}
                onRefineWithContext={handleRefineVideoAdvisory}
              />
            )}
          </div>
        )}

        {/* ======================================================== */}
        {/* TAB 3: MODEL DASHBOARD */}
        {/* ======================================================== */}
        {activeTab === 'models' && (
          <ModelDashboardSection
            trainingStatus={trainingStatus}
            loading={trainingLoading}
            error={trainingError}
            onRefresh={loadTrainingMetrics}
          />
        )}

        {/* ======================================================== */}
        {/* TAB 4: ANALYSIS HISTORY */}
        {/* ======================================================== */}
        {activeTab === 'history' && (
          <AnalysisHistorySection
            localHistory={localHistory}
            backendHistory={backendHistory}
            loading={historyLoading}
            error={historyError}
            onRefresh={loadAnalysisHistory}
            onDeleteReport={handleDeleteHistoryReport}
          />
        )}
      </main>

      {/* Clean Minimal Footer */}
      <footer className="bg-white border-t border-slate-200 py-5">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-slate-500">
          <div className="flex items-center gap-2">
            <Sprout className="w-4 h-4 text-emerald-800" />
            <span className="font-semibold text-slate-700">Geo-Aware Multimodal AI</span>
            <span>&bull; Rice Plant Disease Prediction &amp; Agricultural Advisory</span>
          </div>
          <div className="flex items-center gap-1.5 text-slate-500">
            <BookOpen className="w-3.5 h-3.5 text-emerald-800" />
            <span>For field advisory support &bull; Consult local KVK agronomists for critical interventions</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
