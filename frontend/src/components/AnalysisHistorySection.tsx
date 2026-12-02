'use client';

import React, { useState } from 'react';
import { jsPDF } from 'jspdf';
import {
  Calendar,
  Download,
  Eye,
  FileImage,
  History,
  MapPin,
  RefreshCw,
  Trash2,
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
  onDeleteReport: (item: StoredAnalysisHistoryItem) => Promise<void> | void;
}

function buildPdfReport(item: StoredAnalysisHistoryItem) {
  const doc = new jsPDF({ unit: 'pt', format: 'a4' });
  const pageW = doc.internal.pageSize.getWidth();
  const pageH = doc.internal.pageSize.getHeight();
  const margin = 42;
  const maxTextW = pageW - margin * 2;
  let y = 44;

  const ensureSpace = (needed: number = 40) => {
    if (y + needed > pageH - 48) {
      doc.addPage();
      y = 48;
    }
  };

  const addSectionHeader = (title: string) => {
    ensureSpace(34);
    y += 8;
    doc.setFillColor(236, 253, 245); // light emerald
    doc.rect(margin, y - 13, maxTextW, 20, 'F');
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(11);
    doc.setTextColor(6, 78, 59); // emerald-900
    doc.text(title, margin + 6, y);
    y += 18;
    doc.setTextColor(15, 23, 42);
  };

  const addParagraph = (label: string, value: string) => {
    const clean = (value || '').trim();
    if (!clean) return;
    doc.setFontSize(9.5);
    const fullText = label ? `${label}: ${clean}` : clean;
    const wrapped = doc.splitTextToSize(fullText, maxTextW);
    ensureSpace(wrapped.length * 13 + 6);
    doc.setFont('helvetica', 'normal');
    doc.text(wrapped, margin, y);
    y += wrapped.length * 13 + 4;
  };

  const addBulletList = (items: string[] | undefined) => {
    if (!items || items.length === 0) return;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9.5);
    for (const entry of items) {
      const clean = (entry || '').trim();
      if (!clean) continue;
      const wrapped = doc.splitTextToSize(`• ${clean}`, maxTextW - 10);
      ensureSpace(wrapped.length * 13 + 4);
      doc.text(wrapped, margin + 6, y);
      y += wrapped.length * 13 + 3;
    }
  };

  // Top Header Banner
  doc.setFillColor(6, 95, 70); // emerald-800
  doc.rect(0, 0, pageW, 74, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(15);
  doc.text('Geo-Aware Multimodal AI — Rice Plant Disease Report', margin, 32);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9.5);
  doc.text(
    `Report ID: ${item.id}   |   Generated: ${new Date(item.createdAt).toLocaleString()}`,
    margin,
    52
  );
  doc.setTextColor(15, 23, 42);
  y = 96;

  // Specimen Thumbnail if captured cleanly
  if (item.thumbnailDataUrl && item.thumbnailDataUrl.startsWith('data:image/')) {
    try {
      ensureSpace(125);
      const fmt = item.thumbnailDataUrl.includes('image/png') ? 'PNG' : 'JPEG';
      doc.addImage(item.thumbnailDataUrl, fmt, margin, y, 120, 90);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(12);
      doc.text(`Diagnosis: ${item.predictedDisease}`, margin + 136, y + 20);
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(10);
      doc.text(
        `Confidence: ${(item.confidence * 100).toFixed(1)}%   (${item.mediaType.toUpperCase()})`,
        margin + 136,
        y + 38
      );
      doc.text(`Specimen: ${item.mediaName}`, margin + 136, y + 55);
      const locLines = doc.splitTextToSize(`Location: ${item.locationLabel}`, maxTextW - 136);
      doc.text(locLines, margin + 136, y + 72);
      y += Math.max(106, 72 + locLines.length * 13);
    } catch {
      // Fallback to text summary if image encoding isn't supported
    }
  }

  // Section A: Disease Identification & Overview
  addSectionHeader('A. Disease Identification');
  addParagraph('Predicted Disease', item.predictedDisease);
  addParagraph('Classification Confidence', `${(item.confidence * 100).toFixed(1)}%`);
  addParagraph('Observation Location', item.locationLabel);
  addParagraph('Media Specimen', `${item.mediaName} (${item.mediaType})`);
  if (item.analysisResult?.risk_assessment) {
    addParagraph(
      'Overall Disease Risk Score',
      `${item.analysisResult.risk_assessment.risk_level} (${item.analysisResult.risk_assessment.risk_score})`
    );
  }
  if (item.advisory?.disease_overview) {
    addParagraph('Causal Pathogen', item.advisory.disease_overview.causal_pathogen);
    addParagraph('Farmer Summary', item.advisory.disease_overview.farmer_summary);
  }

  // Section B: Why This Disease Occurred
  if (item.advisory?.causal_analysis || item.analysisResult?.rag_explanation) {
    addSectionHeader('B. Why This Disease Occurred');
    if (item.analysisResult?.rag_explanation) {
      addParagraph('Analysis Summary', item.analysisResult.rag_explanation);
    }
    addBulletList(item.advisory?.causal_analysis?.confirmed_information);
    addBulletList(item.advisory?.causal_analysis?.possible_contributing_factors);
  }

  // Section C: Historical Disease Records
  const histReports =
    item.advisory?.historical_reports || item.analysisResult?.historical_evidence || [];
  addSectionHeader('C. Historical Disease Records Nearby');
  if (histReports.length > 0) {
    addBulletList(
      histReports.slice(0, 8).map((h: any) => {
        const name = h.disease_reported || h.disease_name || 'Rice Disease';
        const loc = h.village_or_district || h.location || 'Nearby site';
        const dt = h.reported_date || h.date || '';
        const dist = h.distance_km != null ? `${Number(h.distance_km).toFixed(1)} km` : '';
        return [name, loc, dist, dt].filter(Boolean).join(' • ');
      })
    );
  } else {
    addParagraph('Nearby Outbreaks', 'No confirmed regional outbreak records found within the search radius.');
  }

  // Section D: Weather Conditions
  const weather: any =
    item.advisory?.weather_analysis?.current_weather ||
    item.analysisResult?.weather_suitability ||
    item.analysisResult?.weather;
  if (weather) {
    addSectionHeader('D. Weather Conditions & Suitability');
    const temp = weather.temperature_celsius ?? weather.temperature;
    const rh = weather.relative_humidity_percent ?? weather.humidity;
    const rain = weather.precipitation_mm ?? weather.precipitation;
    const wind = weather.wind_speed_kmh ?? weather.wind_speed;
    const metrics = [
      temp != null ? `Temp: ${temp}°C` : null,
      rh != null ? `Humidity: ${rh}%` : null,
      rain != null ? `Rainfall: ${rain} mm` : null,
      wind != null ? `Wind: ${wind} km/h` : null,
    ]
      .filter(Boolean)
      .join('   |   ');
    if (metrics) addParagraph('Observed Weather', metrics);
    if (item.advisory?.weather_analysis?.suitability_level) {
      addParagraph('Disease Suitability', item.advisory.weather_analysis.suitability_level);
    }
    if (item.advisory?.weather_analysis?.explanation) {
      addParagraph('Impact', item.advisory.weather_analysis.explanation);
    }
  }

  // Section E: Prevention & Control
  const prevention =
    item.advisory?.prevention_methods ||
    item.analysisResult?.risk_assessment?.preventative_guidance ||
    [];
  if (prevention.length > 0) {
    addSectionHeader('E. Prevention and Field Control');
    addBulletList(prevention);
  }

  // Section F: Nutrient vs. Treatment Recommendations
  const nutrients = item.advisory?.nutrient_recommendations || [];
  const treatments =
    item.advisory?.treatment_options ||
    item.analysisResult?.risk_assessment?.curative_measures ||
    [];
  if (nutrients.length > 0 || treatments.length > 0) {
    addSectionHeader('F. Fertilizer & Treatment Recommendations');
    if (nutrients.length > 0) {
      addParagraph('Nutrient Management', '');
      addBulletList(nutrients);
    }
    if (treatments.length > 0) {
      addParagraph('Disease Treatment Options', '');
      addBulletList(treatments);
    }
  }

  // Section G: Monitoring, Limitations & References
  if (
    (item.advisory?.monitoring_advice && item.advisory.monitoring_advice.length > 0) ||
    (item.advisory?.sources && item.advisory.sources.length > 0)
  ) {
    addSectionHeader('G. Monitoring & References');
    addBulletList(item.advisory?.monitoring_advice);
    if (item.advisory?.sources && item.advisory.sources.length > 0) {
      addBulletList(
        item.advisory.sources.map(
          (s) => `${s.title} (${s.institution}${s.publication_date ? `, ${s.publication_date}` : ''})`
        )
      );
    }
  }

  // Footer Disclaimer
  ensureSpace(32);
  y += 10;
  doc.setDrawColor(203, 213, 225);
  doc.line(margin, y, pageW - margin, y);
  y += 14;
  doc.setFont('helvetica', 'italic');
  doc.setFontSize(8.5);
  doc.setTextColor(100, 116, 139);
  const disclaimer =
    'Advisory notice: This automated assessment supports agricultural field screening. Consult a certified local agronomist or KVK specialist before applying chemical treatments.';
  doc.text(doc.splitTextToSize(disclaimer, maxTextW), margin, y);

  const slug = item.predictedDisease.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
  doc.save(`rice-disease-report-${slug || 'analysis'}.pdf`);
}

export default function AnalysisHistorySection({
  localHistory,
  backendHistory,
  loading,
  error,
  onRefresh,
  onDeleteReport,
}: AnalysisHistorySectionProps) {
  const [selectedItem, setSelectedItem] = useState<StoredAnalysisHistoryItem | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  // Merge local rich history with backend persisted history records (deduped by advisory_id / id)
  const mergedItems: StoredAnalysisHistoryItem[] = [...localHistory];
  const existingIds = new Set<string>();
  for (const item of localHistory) {
    existingIds.add(item.id);
    if (item.advisory?.advisory_id) {
      existingIds.add(item.advisory.advisory_id);
    }
  }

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

  const handleConfirmDelete = async (item: StoredAnalysisHistoryItem) => {
    setDeletingId(item.id);
    try {
      await onDeleteReport(item);
      if (selectedItem?.id === item.id) {
        setSelectedItem(null);
      }
      setConfirmDeleteId(null);
    } finally {
      setDeletingId(null);
    }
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
                Review previously analyzed leaf images and videos, inspect full reports, download PDF summaries, or remove entries.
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
                {mergedItems.map((item) => {
                  const isConfirming = confirmDeleteId === item.id;
                  const isDeleting = deletingId === item.id;
                  return (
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
                        <span className="inline-flex items-center gap-1 max-w-[200px] truncate">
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
                        <div className="inline-flex items-center justify-end gap-1.5 flex-wrap">
                          <button
                            type="button"
                            onClick={() => setSelectedItem(item)}
                            className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-900 transition"
                          >
                            <Eye className="h-3.5 w-3.5" />
                            <span>View</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => buildPdfReport(item)}
                            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 px-2.5 py-1.5 text-[11px] font-semibold text-slate-700 transition"
                          >
                            <Download className="h-3.5 w-3.5" />
                            <span>PDF</span>
                          </button>

                          {!isConfirming ? (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(item.id)}
                              className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 hover:bg-rose-100 px-2.5 py-1.5 text-[11px] font-semibold text-rose-700 transition"
                              aria-label={`Delete report ${item.predictedDisease}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              <span>Delete</span>
                            </button>
                          ) : (
                            <div className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => handleConfirmDelete(item)}
                                className="rounded-lg bg-rose-600 hover:bg-rose-700 px-2.5 py-1.5 text-[11px] font-bold text-white transition disabled:opacity-50"
                              >
                                {isDeleting ? 'Deleting...' : 'Confirm'}
                              </button>
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded-lg border border-slate-200 bg-white hover:bg-slate-100 px-2 py-1.5 text-[11px] font-semibold text-slate-600 transition"
                              >
                                Cancel
                              </button>
                            </div>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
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
            <div className="sticky top-0 z-10 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white pb-3">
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
                  onClick={() => buildPdfReport(selectedItem)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-800 hover:bg-emerald-900 px-3 py-1.5 text-xs font-semibold text-white"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Download PDF</span>
                </button>
                <button
                  type="button"
                  onClick={() => handleConfirmDelete(selectedItem)}
                  disabled={deletingId === selectedItem.id}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 hover:bg-rose-100 px-3 py-1.5 text-xs font-semibold text-rose-700 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>{deletingId === selectedItem.id ? 'Deleting...' : 'Delete Report'}</span>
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
