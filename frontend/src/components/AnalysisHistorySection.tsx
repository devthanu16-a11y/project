'use client';

import React, { useState } from 'react';
import {
  Calendar,
  Download,
  Eye,
  FileImage,
  History,
  MapPin,
  RefreshCw,
  Video,
  X,
} from 'lucide-react';
import { AdvisoryResponse, FullAnalysisResponse } from '@/lib/api';
import DiseaseResultsDashboard from './DiseaseResultsDashboard';

export interface StoredAnalysisHistoryItem {
  id: string;
  createdAt: string;
  mediaType: 'image' | 'video';
  mediaName: string;
  thumbnailDataUrl?: string | null;
  predictedDisease: string;
  confidence: number;
  locationLabel: string;
  analysisResult?: FullAnalysisResponse | null;
  advisory?: AdvisoryResponse | null;
}

interface AnalysisHistorySectionProps {
  localHistory: StoredAnalysisHistoryItem[];
  backendHistory: any[];
  loading: boolean;
  error?: string | null;
  onRefresh: () => void;
}

export default function AnalysisHistorySection({
  localHistory,
  backendHistory,
  loading,
  error,
  onRefresh,
}: AnalysisHistorySectionProps) {
  const [selectedItem, setSelectedItem] = useState<StoredAnalysisHistoryItem | null>(null);

  // Merge local rich history with backend persisted history records (deduped by advisory_id / id)
  const mergedItems: StoredAnalysisHistoryItem[] = [...localHistory];
  const existingIds = new Set(localHistory.map((item) => item.id));

  for (const rec of backendHistory || []) {
    const recId = rec.advisory_id || rec.id;
    if (!recId || existingIds.has(recId)) continue;
    existingIds.add(recId);
    mergedItems.push({
      id: recId,
      createdAt: rec.created_at || rec.timestamp || new Date().toISOString(),
      mediaType: rec.media_type === 'video' ? 'video' : 'image',
      mediaName: rec.media_reference || 'Field Specimen',
      thumbnailDataUrl: null,
      predictedDisease: rec.predicted_disease || 'Rice Assessment',
      confidence: typeof rec.confidence === 'number' ? rec.confidence : 0,
      locationLabel:
        rec.location_name ||
        (rec.latitude != null && rec.longitude != null
          ? `${Number(rec.latitude).toFixed(4)}, ${Number(rec.longitude).toFixed(4)}`
          : 'Location not specified'),
      analysisResult: null,
      advisory: null,
    });
  }

  const handleDownloadReport = (item: StoredAnalysisHistoryItem) => {
    const reportPayload = {
      report_id: item.id,
      date: item.createdAt,
      media_type: item.mediaType,
      specimen: item.mediaName,
      predicted_disease: item.predictedDisease,
      confidence_percent: Number((item.confidence * 100).toFixed(2)),
      observation_location: item.locationLabel,
      weather: item.advisory?.weather_analysis || item.analysisResult?.weather || null,
      historical_reports:
        item.advisory?.historical_reports || item.analysisResult?.historical_evidence || [],
      prevention_methods: item.advisory?.prevention_methods || [],
      nutrient_recommendations: item.advisory?.nutrient_recommendations || [],
      treatment_options: item.advisory?.treatment_options || [],
      sources: item.advisory?.sources || [],
    };
    const blob = new Blob([JSON.stringify(reportPayload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rice-disease-report-${item.predictedDisease.toLowerCase().replace(/\s+/g, '-')}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-800 border border-emerald-200">
              <History className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-slate-900">Analysis History</h3>
              <p className="text-xs text-slate-500">
                Review previously analyzed leaf images and videos, inspect full reports, or download structured summaries.
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 px-3.5 py-2 text-xs font-semibold text-slate-800 transition disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>{loading ? 'Refreshing...' : 'Refresh History'}</span>
          </button>
        </div>

        {error && (
          <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
            {error}
          </div>
        )}

        {mergedItems.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-10 text-center space-y-2">
            <History className="h-8 w-8 text-slate-400 mx-auto" />
            <p className="text-sm font-semibold text-slate-700">No analysis records available yet</p>
            <p className="text-xs text-slate-500 max-w-md mx-auto">
              Upload a rice leaf image or video in the Analyze or Video Analysis tab to generate your first diagnosis and store it in history.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto rounded-xl border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                  <th className="py-3 px-4">Specimen</th>
                  <th className="py-3 px-4">Predicted Disease</th>
                  <th className="py-3 px-4">Confidence</th>
                  <th className="py-3 px-4">Observation Location</th>
                  <th className="py-3 px-4">Analysis Date</th>
                  <th className="py-3 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {mergedItems.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50/80">
                    <td className="py-3 px-4">
                      <div className="flex items-center gap-3">
                        <div className="h-11 w-11 rounded-lg border border-slate-200 bg-slate-100 overflow-hidden flex items-center justify-center shrink-0">
                          {item.thumbnailDataUrl ? (
                            <img
                              src={item.thumbnailDataUrl}
                              alt={item.mediaName}
                              className="h-full w-full object-cover"
                            />
                          ) : item.mediaType === 'video' ? (
                            <Video className="h-5 w-5 text-slate-500" />
                          ) : (
                            <FileImage className="h-5 w-5 text-slate-500" />
                          )}
                        </div>
                        <div className="min-w-0">
                          <div className="font-medium text-slate-900 truncate max-w-[160px]">
                            {item.mediaName}
                          </div>
                          <div className="text-[11px] text-slate-500 capitalize">
                            {item.mediaType}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-4 font-bold text-slate-900">{item.predictedDisease}</td>
                    <td className="py-3 px-4 font-mono text-emerald-800 font-semibold">
                      {(item.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-4 text-slate-700">
                      <span className="inline-flex items-center gap-1 max-w-[220px] truncate">
                        <MapPin className="h-3.5 w-3.5 text-emerald-700 shrink-0" />
                        <span className="truncate">{item.locationLabel}</span>
                      </span>
                    </td>
                    <td className="py-3 px-4 text-slate-600 font-mono">
                      <span className="inline-flex items-center gap-1">
                        <Calendar className="h-3.5 w-3.5 text-slate-400" />
                        <span>{new Date(item.createdAt).toLocaleString()}</span>
                      </span>
                    </td>
                    <td className="py-3 px-4 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => setSelectedItem(item)}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-900 transition"
                        >
                          <Eye className="h-3.5 w-3.5" />
                          <span>View Report</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDownloadReport(item)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 transition"
                        >
                          <Download className="h-3.5 w-3.5" />
                          <span>Download</span>
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Report Detail Modal */}
      {selectedItem && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 backdrop-blur-xs p-4 overflow-y-auto"
          role="dialog"
          aria-modal="true"
        >
          <div className="relative w-full max-w-5xl max-h-[90vh] overflow-y-auto rounded-2xl bg-white p-6 shadow-2xl border border-slate-200 space-y-5">
            <div className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-200 bg-white pb-3">
              <div>
                <h4 className="text-base font-bold text-slate-900">
                  Saved Diagnosis Report — {selectedItem.predictedDisease}
                </h4>
                <p className="text-xs text-slate-500">
                  {selectedItem.locationLabel} • {new Date(selectedItem.createdAt).toLocaleString()}
                </p>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => handleDownloadReport(selectedItem)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-800 hover:bg-emerald-900 px-3 py-1.5 text-xs font-semibold text-white"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download Report</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSelectedItem(null)}
                  className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-800"
                  aria-label="Close report modal"
                >
                  <X className="h-5 w-5" />
                </button>
              </div>
            </div>

            {selectedItem.analysisResult || selectedItem.advisory ? (
              <DiseaseResultsDashboard
                analysisResult={selectedItem.analysisResult || null}
                advisory={selectedItem.advisory || null}
                mediaPreviewUrl={selectedItem.thumbnailDataUrl}
                mediaType={selectedItem.mediaType}
              />
            ) : (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-6 space-y-2 text-xs text-slate-700">
                <p>
                  <strong>Predicted Disease:</strong> {selectedItem.predictedDisease} (
                  {(selectedItem.confidence * 100).toFixed(1)}% confidence)
                </p>
                <p>
                  <strong>Observation Location:</strong> {selectedItem.locationLabel}
                </p>
                <p>
                  <strong>Recorded Specimen:</strong> {selectedItem.mediaName} ({selectedItem.mediaType})
                </p>
                <p className="text-slate-500 pt-2">
                  Summary metadata loaded from backend history store. Full interactive breakdown is available for analyses completed in this browser session or stored with complete payloads.
                </p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
