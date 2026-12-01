'use client';

import React, { useRef, useState } from 'react';
import dynamic from 'next/dynamic';
import {
  CheckCircle2,
  Film,
  Loader2,
  MapPin,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import { LocationDetails, VideoAnalyzeResponse } from '@/lib/api';

const LeafletMap = dynamic(() => import('@/components/LeafletMap'), {
  ssr: false,
  loading: () => (
    <div className="h-64 w-full flex items-center justify-center bg-slate-50 rounded-xl border border-slate-200 text-xs text-slate-500">
      Loading interactive map...
    </div>
  ),
});

interface VideoAnalysisSectionProps {
  videoFile: File | null;
  videoPreview: string | null;
  videoUploading: boolean;
  videoAnalysisResult: VideoAnalyzeResponse | null;
  videoError: string | null;
  manualLat: string;
  manualLon: string;
  village: string;
  district: string;
  state: string;
  country: string;
  locationConfirmed: boolean;
  searchQuery: string;
  searchResults: LocationDetails[];
  searchingLocation: boolean;
  analyzing: boolean;
  analysisStages: string[];
  currentStageIdx: number;
  onSelectVideo: (file: File) => void;
  onRemoveVideo: () => void;
  onSearchQueryChange: (val: string) => void;
  onLocationSearch: () => void;
  onSelectSearchResult: (item: LocationDetails) => void;
  onManualLatChange: (val: string) => void;
  onManualLonChange: (val: string) => void;
  onVillageChange: (val: string) => void;
  onDistrictChange: (val: string) => void;
  onStateChange: (val: string) => void;
  onCountryChange: (val: string) => void;
  onMapPinChange: (lat: number, lon: number) => void;
  onConfirmLocation: () => void;
  onExecuteVideoAnalysis: () => void;
}

export default function VideoAnalysisSection({
  videoFile,
  videoPreview,
  videoUploading,
  videoAnalysisResult,
  videoError,
  manualLat,
  manualLon,
  village,
  district,
  state,
  country,
  locationConfirmed,
  searchQuery,
  searchResults,
  searchingLocation,
  analyzing,
  analysisStages,
  currentStageIdx,
  onSelectVideo,
  onRemoveVideo,
  onSearchQueryChange,
  onLocationSearch,
  onSelectSearchResult,
  onManualLatChange,
  onManualLonChange,
  onVillageChange,
  onDistrictChange,
  onStateChange,
  onCountryChange,
  onMapPinChange,
  onConfirmLocation,
  onExecuteVideoAnalysis,
}: VideoAnalysisSectionProps) {
  const videoInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const pLat = parseFloat(manualLat);
  const pLon = parseFloat(manualLon);
  const hasValidCoords =
    !isNaN(pLat) &&
    !isNaN(pLon) &&
    pLat >= -90 &&
    pLat <= 90 &&
    pLon >= -180 &&
    pLon <= 180 &&
    !(Math.abs(pLat) < 0.0001 && Math.abs(pLon) < 0.0001);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Step 1: Upload Plant Video */}
        <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-800">
                Step 1
              </span>
              <h3 className="text-base font-bold text-slate-900">Upload Plant Video</h3>
            </div>
            {videoFile && (
              <span className="text-[11px] font-semibold text-emerald-800 bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 rounded-full">
                Video Ready
              </span>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              if (!videoUploading && !analyzing) setIsDragging(true);
            }}
            onDragLeave={(e) => {
              e.preventDefault();
              setIsDragging(false);
            }}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              if (videoUploading || analyzing) return;
              const file = e.dataTransfer.files?.[0];
              if (file) onSelectVideo(file);
            }}
            className={`rounded-xl border-2 border-dashed p-5 text-center transition-colors ${
              videoUploading || analyzing
                ? 'border-slate-200 bg-slate-50 opacity-80'
                : isDragging
                ? 'border-emerald-600 bg-emerald-50/70'
                : 'border-slate-300 bg-slate-50/60 hover:bg-slate-50'
            }`}
          >
            <input
              ref={videoInputRef}
              type="file"
              accept="video/mp4,video/quicktime,video/webm"
              disabled={videoUploading || analyzing}
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onSelectVideo(file);
              }}
              className="hidden"
            />

            {videoPreview ? (
              <div className="space-y-3">
                <video
                  src={videoPreview}
                  controls
                  className="mx-auto h-48 w-full rounded-lg bg-slate-900 border border-slate-200"
                />
                <div className="flex items-center justify-between text-xs text-slate-600">
                  <span className="font-medium truncate max-w-[200px]">{videoFile?.name}</span>
                  <span className="font-mono">
                    {videoFile ? `${(videoFile.size / (1024 * 1024)).toFixed(2)} MB` : ''}
                  </span>
                </div>
                <div className="flex items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    disabled={videoUploading || analyzing}
                    onClick={() => videoInputRef.current?.click()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 disabled:opacity-50"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>Replace Video</span>
                  </button>
                  <button
                    type="button"
                    disabled={videoUploading || analyzing}
                    onClick={onRemoveVideo}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-red-50 hover:bg-red-100 px-3 py-1.5 text-xs font-semibold text-red-700 disabled:opacity-50"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    <span>Remove</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="py-6 space-y-3">
                <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-emerald-50 text-emerald-800 border border-emerald-200">
                  <Film className="h-6 w-6" />
                </div>
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-slate-900">Drag and drop field video here</p>
                  <p className="text-xs text-slate-500">Supports MP4, MOV, and WEBM up to 50 MB</p>
                </div>
                <button
                  type="button"
                  onClick={() => videoInputRef.current?.click()}
                  className="inline-flex items-center gap-2 rounded-lg bg-emerald-800 hover:bg-emerald-900 px-4 py-2 text-xs font-semibold text-white transition"
                >
                  <Upload className="h-3.5 w-3.5" />
                  <span>Browse Video</span>
                </button>
              </div>
            )}
          </div>

          {videoUploading && (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-700 flex items-center gap-2.5">
              <Loader2 className="h-4 w-4 text-emerald-700 animate-spin shrink-0" />
              <span>Extracting representative frames and running frame-level CNN classification...</span>
            </div>
          )}

          {!videoUploading && videoAnalysisResult && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 text-xs text-emerald-950 space-y-1">
              <div className="font-semibold flex items-center justify-between">
                <span>
                  {videoAnalysisResult.frames_analyzed} representative frames analyzed
                </span>
                <span className="font-mono font-bold">
                  {(videoAnalysisResult.dominant_confidence * 100).toFixed(1)}%
                </span>
              </div>
              <p className="text-[11px] text-emerald-900">
                Aggregated Video Consensus: <strong>{videoAnalysisResult.dominant_disease}</strong> ({videoAnalysisResult.duration_seconds}s)
              </p>
            </div>
          )}

          {videoError && (
            <div className="rounded-xl border border-red-200 bg-red-50 p-3.5 text-xs text-red-800">
              {videoError}
            </div>
          )}
        </div>

        {/* Step 2 & Step 3: Observation Location + Run Video Analysis */}
        <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-emerald-800">
                Step 2 &amp; Step 3
              </span>
              <h3 className="text-base font-bold text-slate-900">
                Observation Location &amp; Video Disease Analysis
              </h3>
            </div>
            {locationConfirmed ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800 border border-emerald-200">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>Location confirmed</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-3 py-1 text-xs font-semibold text-amber-800 border border-amber-200">
                <MapPin className="h-3.5 w-3.5" />
                <span>Location confirmation required</span>
              </span>
            )}
          </div>

          {/* Search Place */}
          <div className="space-y-1">
            <label className="text-xs font-medium text-slate-700">Search Observation Location</label>
            <div className="flex gap-2">
              <input
                type="text"
                placeholder="Search village, town, district, or city..."
                value={searchQuery}
                onChange={(e) => onSearchQueryChange(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') onLocationSearch();
                }}
                className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-emerald-700 focus:outline-none"
              />
              <button
                type="button"
                onClick={onLocationSearch}
                disabled={searchingLocation || !searchQuery.trim()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 px-3.5 py-2 text-xs font-semibold text-white disabled:opacity-50"
              >
                <Search className="h-3.5 w-3.5" />
                <span>{searchingLocation ? 'Searching...' : 'Search'}</span>
              </button>
            </div>
            {searchResults.length > 0 && (
              <div className="border border-slate-200 rounded-lg bg-white shadow-sm max-h-32 overflow-y-auto divide-y divide-slate-100 mt-1">
                {searchResults.map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => onSelectSearchResult(item)}
                    className="w-full text-left px-3 py-2 hover:bg-emerald-50/60 text-xs text-slate-700 flex justify-between"
                  >
                    <span className="truncate">{item.display_name}</span>
                    <span className="text-[11px] font-mono text-slate-400">
                      {item.latitude?.toFixed(3)}, {item.longitude?.toFixed(3)}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Coordinates */}
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs font-medium text-slate-700">Latitude</label>
              <input
                type="number"
                step="0.000001"
                placeholder="e.g. 11.0168"
                value={manualLat}
                onChange={(e) => onManualLatChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono"
              />
            </div>
            <div>
              <label className="text-xs font-medium text-slate-700">Longitude</label>
              <input
                type="number"
                step="0.000001"
                placeholder="e.g. 79.4832"
                value={manualLon}
                onChange={(e) => onManualLonChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono"
              />
            </div>
          </div>

          {/* Administrative Fields */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            <div>
              <label className="text-[11px] font-medium text-slate-600">Village / Town</label>
              <input
                type="text"
                placeholder="Village"
                value={village}
                onChange={(e) => onVillageChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
            </div>
            <div>
              <label className="text-[11px] font-medium text-slate-600">District</label>
              <input
                type="text"
                placeholder="District"
                value={district}
                onChange={(e) => onDistrictChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
            </div>
            <div>
              <label className="text-[11px] font-medium text-slate-600">State</label>
              <input
                type="text"
                placeholder="State"
                value={state}
                onChange={(e) => onStateChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
            </div>
            <div>
              <label className="text-[11px] font-medium text-slate-600">Country</label>
              <input
                type="text"
                placeholder="Country"
                value={country}
                onChange={(e) => onCountryChange(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
              />
            </div>
          </div>

          {/* Map Picker */}
          <div className="overflow-hidden rounded-xl border border-slate-200">
            <LeafletMap
              latitude={hasValidCoords ? pLat : 20.5937}
              longitude={hasValidCoords ? pLon : 78.9629}
              locationName={village || district || 'Observation Location'}
              interactive={true}
              hasMarker={hasValidCoords}
              zoom={hasValidCoords ? 13 : 4}
              onLocationChange={onMapPinChange}
            />
          </div>

          {/* Stage Progress Indicator */}
          {analyzing && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/70 p-4 space-y-2">
              <div className="flex items-center gap-2 text-xs font-semibold text-emerald-950">
                <Loader2 className="h-4 w-4 text-emerald-700 animate-spin" />
                <span>Disease analysis in progress...</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-5 gap-1.5">
                {analysisStages.map((stageLabel, idx) => (
                  <div
                    key={idx}
                    className={`rounded-md px-2 py-1 text-[11px] border ${
                      idx <= currentStageIdx
                        ? 'bg-white border-emerald-300 text-emerald-900 font-semibold'
                        : 'bg-emerald-50/40 border-emerald-100 text-slate-500'
                    }`}
                  >
                    {idx + 1}. {stageLabel}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Action Buttons */}
          <div className="flex flex-col sm:flex-row gap-3 pt-1">
            <button
              type="button"
              onClick={onConfirmLocation}
              disabled={!hasValidCoords || analyzing}
              className="sm:w-52 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 px-4 py-2.5 text-xs font-bold text-slate-800 transition disabled:opacity-40"
            >
              Confirm Observation Location
            </button>
            <button
              type="button"
              onClick={onExecuteVideoAnalysis}
              disabled={analyzing || videoUploading || !videoFile || !locationConfirmed}
              className="flex-1 rounded-xl bg-emerald-800 hover:bg-emerald-900 px-5 py-2.5 text-sm font-bold text-white shadow-sm transition disabled:opacity-40 disabled:cursor-not-allowed flex items-center justify-center gap-2"
            >
              {analyzing ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Running Disease Analysis...</span>
                </>
              ) : (
                <span>Run Disease Analysis</span>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
