'use client';

import React, { useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  CloudRain,
  Compass,
  Droplets,
  ExternalLink,
  FlaskConical,
  HelpCircle,
  History,
  Info,
  Leaf,
  MapPin,
  ShieldCheck,
  Sprout,
  Thermometer,
  Wind,
} from 'lucide-react';
import { AdvisoryResponse, FullAnalysisResponse, VideoFramePrediction } from '@/lib/api';

interface DiseaseResultsDashboardProps {
  analysisResult: FullAnalysisResponse | null;
  advisory: AdvisoryResponse | null;
  mediaPreviewUrl?: string | null;
  mediaType?: 'image' | 'video';
  videoFrames?: VideoFramePrediction[] | null;
  loading?: boolean;
  onRefineWithContext?: (context: {
    crop_stage: string;
    soil_test_info: string;
    fertilizer_history: string;
  }) => Promise<void> | void;
}

export default function DiseaseResultsDashboard({
  analysisResult,
  advisory,
  mediaPreviewUrl,
  mediaType = 'image',
  videoFrames,
  loading = false,
  onRefineWithContext,
}: DiseaseResultsDashboardProps) {
  const [cropStage, setCropStage] = useState<string>('');
  const [soilTestInfo, setSoilTestInfo] = useState<string>('');
  const [fertilizerHistory, setFertilizerHistory] = useState<string>('');

  if (!analysisResult && !advisory) return null;

  const diseaseName =
    advisory?.predicted_disease ||
    analysisResult?.disease_prediction?.predicted_class ||
    'Rice Leaf Assessment';
  const confidence =
    advisory?.confidence ?? analysisResult?.disease_prediction?.confidence ?? 0;
  const probabilities =
    advisory?.class_probabilities && Object.keys(advisory.class_probabilities).length > 0
      ? advisory.class_probabilities
      : analysisResult?.disease_prediction?.class_probabilities || {};
  const modelName =
    advisory?.model_name ||
    analysisResult?.disease_prediction?.architecture_used ||
    'MobileNetV3-Large';
  const isUncertain = Boolean(advisory?.is_uncertain) || confidence < 0.6;

  const weatherAnalysis = advisory?.weather_analysis;
  const currentWeather =
    weatherAnalysis?.current_weather ||
    (analysisResult?.weather && Object.keys(analysisResult.weather).length > 0
      ? {
          temperature_celsius: analysisResult.weather.temperature_celsius,
          relative_humidity_percent: analysisResult.weather.relative_humidity_percent,
          precipitation_mm: analysisResult.weather.precipitation_mm,
          wind_speed_kmh: analysisResult.weather.wind_speed_kmh,
          observation_time: analysisResult.weather.observation_time,
          source: analysisResult.weather.source,
        }
      : null);

  const weatherSuitabilityScore =
    weatherAnalysis?.disease_suitability ??
    analysisResult?.weather_suitability?.suitability_score ??
    null;
  const weatherSuitabilityLevel =
    weatherAnalysis?.risk_category ||
    weatherAnalysis?.suitability_level ||
    analysisResult?.weather_suitability?.suitability_level ||
    'Pending location';
  const weatherExplanation =
    weatherAnalysis?.explanation ||
    (analysisResult?.weather_suitability?.risk_factors || []).join(' ') ||
    'Weather suitability could not be evaluated.';

  const historicalReports =
    advisory?.historical_reports || analysisResult?.historical_evidence || [];
  const framesList =
    videoFrames && videoFrames.length > 0
      ? videoFrames
      : advisory?.frame_predictions || [];

  const sortedProbabilities = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);

  const locationDisplay =
    analysisResult?.location_details?.display_name ||
    advisory?.location_name ||
    'Observation Site';

  const friendlyLocationSource = (src?: string | null) => {
    if (src === 'image_exif') return 'Camera GPS Metadata (EXIF)';
    if (src === 'image_ocr') return 'Printed Image Location (OCR)';
    if (src === 'video_metadata') return 'Embedded Video GPS Metadata';
    return 'Confirmed Manual Location';
  };

  return (
    <section className="space-y-6 pt-2" aria-label="Disease Prediction Results">
      {/* Operational Completion Banner */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50/70 px-5 py-3.5">
        <div className="flex items-center gap-2.5 text-sm font-semibold text-emerald-950">
          <CheckCircle2 className="h-5 w-5 text-emerald-700 shrink-0" />
          <span>Analysis completed.</span>
          <span className="text-slate-600 font-normal hidden sm:inline">
            • {locationDisplay} ({friendlyLocationSource(analysisResult?.location_details?.location_source)})
          </span>
        </div>
        {analysisResult?.risk_assessment && (
          <div className="inline-flex items-center gap-2 rounded-lg bg-white px-3 py-1.5 border border-emerald-200 shadow-xs text-xs">
            <span className="text-slate-500 font-medium">Overall Risk:</span>
            <span
              className={`font-bold ${
                analysisResult.risk_assessment.risk_level === 'Low'
                  ? 'text-emerald-800'
                  : analysisResult.risk_assessment.risk_level === 'Moderate'
                  ? 'text-amber-700'
                  : 'text-red-700'
              }`}
            >
              {analysisResult.risk_assessment.risk_level} ({analysisResult.risk_assessment.risk_score.toFixed(0)}/100)
            </span>
          </div>
        )}
      </div>

      {/* Low Confidence Warning */}
      {isUncertain && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-amber-950 flex items-start gap-3">
          <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-1 text-xs">
            <p className="font-bold text-sm text-amber-900">Uncertain Diagnosis — Clearer Image Requested</p>
            <p className="leading-relaxed">
              {advisory?.uncertain_message ||
                `Model confidence (${(confidence * 100).toFixed(1)}%) is below the recommended certainty threshold. Please upload another well-lit, focused leaf photograph before applying treatments.`}
            </p>
          </div>
        </div>
      )}

      {/* Video Frame Consensus Summary (only for video workflow) */}
      {framesList && framesList.length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-sm font-bold text-slate-900 flex items-center gap-2">
              <Activity className="h-4 w-4 text-emerald-700" />
              <span>Aggregated Video Frame Classification ({framesList.length} Representative Frames)</span>
            </h4>
            <span className="text-xs text-slate-500">
              Frames are aggregated into a single field-level diagnosis.
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {framesList.map((fp) => (
              <div
                key={fp.frame_index}
                className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs"
              >
                <span className="text-slate-500 font-mono">
                  Frame {fp.frame_index} ({fp.timestamp_sec}s):
                </span>{' '}
                <span className="font-semibold text-slate-900">{fp.predicted_class}</span>{' '}
                <span className="text-emerald-700 font-mono font-semibold">
                  {(fp.confidence * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* A. Disease Identification */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-emerald-50 text-emerald-800 border border-emerald-200">
              <Leaf className="h-5 w-5" />
            </div>
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section A • Disease Identification
              </span>
              <h3 className="text-xl font-bold text-slate-900">{diseaseName}</h3>
            </div>
          </div>
          <div className="flex items-center gap-2.5">
            <span className="rounded-lg bg-emerald-900 px-3.5 py-1.5 text-xs font-bold text-white">
              Confidence: {(confidence * 100).toFixed(1)}%
            </span>
            <span className="rounded-lg bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-200">
              Model: {modelName}
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Specimen Preview */}
          <div className="lg:col-span-4 space-y-2">
            <div className="overflow-hidden rounded-xl border border-slate-200 bg-slate-900 h-56 flex items-center justify-center">
              {mediaType === 'video' && mediaPreviewUrl ? (
                <video src={mediaPreviewUrl} controls className="h-full w-full object-contain" />
              ) : mediaPreviewUrl ? (
                <img
                  src={mediaPreviewUrl}
                  alt={`Uploaded specimen classified as ${diseaseName}`}
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="text-xs text-slate-400">Field Specimen</div>
              )}
            </div>
            {advisory?.disease_overview?.causal_pathogen && (
              <p className="text-xs text-slate-600">
                <span className="font-semibold text-slate-800">Pathogen:</span>{' '}
                <span className="italic">{advisory.disease_overview.causal_pathogen}</span>
              </p>
            )}
          </div>

          {/* Overview + Class Probabilities */}
          <div className="lg:col-span-8 space-y-4">
            {advisory?.disease_overview?.farmer_summary && (
              <p className="text-sm text-slate-700 leading-relaxed bg-slate-50 p-4 rounded-xl border border-slate-200">
                {advisory.disease_overview.farmer_summary}
              </p>
            )}

            <div className="space-y-2.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Class Probability Distribution
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2.5">
                {sortedProbabilities.map(([clsName, prob]) => {
                  const isPredicted = clsName.toLowerCase() === diseaseName.toLowerCase();
                  return (
                    <div key={clsName} className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className={isPredicted ? 'font-bold text-emerald-900' : 'text-slate-600'}>
                          {clsName}
                        </span>
                        <span className={`font-mono ${isPredicted ? 'font-bold text-emerald-800' : 'text-slate-500'}`}>
                          {(prob * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${
                            isPredicted ? 'bg-emerald-700' : 'bg-slate-300'
                          }`}
                          style={{ width: `${Math.max(2, prob * 100)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Sections B & C Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* B. Why This Disease Occurred */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center gap-2.5 border-b border-slate-100 pb-3">
            <HelpCircle className="h-5 w-5 text-emerald-800" />
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section B
              </span>
              <h4 className="text-base font-bold text-slate-900">Why This Disease Occurred</h4>
            </div>
          </div>

          {advisory?.symptoms && advisory.symptoms.length > 0 && (
            <div className="space-y-1.5">
              <div className="text-xs font-semibold text-slate-800">Observed Symptoms &amp; Trait Alignment</div>
              <ul className="list-disc pl-4 space-y-1 text-xs text-slate-700">
                {advisory.symptoms.slice(0, 4).map((s, idx) => (
                  <li key={idx}>{s}</li>
                ))}
              </ul>
            </div>
          )}

          {advisory?.causal_analysis ? (
            <div className="space-y-3 text-xs">
              <div className="rounded-lg bg-emerald-50/70 border border-emerald-200 p-3 space-y-1">
                <div className="font-semibold text-emerald-950">Confirmed Findings</div>
                <ul className="list-disc pl-4 space-y-0.5 text-emerald-900">
                  {advisory.causal_analysis.confirmed_information.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-200 p-3 space-y-1">
                <div className="font-semibold text-slate-900">Common Causes &amp; Environmental Factors</div>
                <ul className="list-disc pl-4 space-y-0.5 text-slate-700">
                  {advisory.causal_analysis.possible_contributing_factors.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="rounded-lg bg-amber-50/60 border border-amber-200 p-3 space-y-1">
                <div className="font-semibold text-amber-900">Cannot Be Determined From Available Data</div>
                <ul className="list-disc pl-4 space-y-0.5 text-amber-900">
                  {advisory.causal_analysis.cannot_be_determined.map((item, idx) => (
                    <li key={idx}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-600">
              Causal evidence summary is generated once disease classification and location context are available.
            </p>
          )}
        </div>

        {/* C. Historical Disease Information */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <div className="flex items-center gap-2.5">
              <History className="h-5 w-5 text-emerald-800" />
              <div>
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                  Section C
                </span>
                <h4 className="text-base font-bold text-slate-900">Historical Disease Information</h4>
              </div>
            </div>
            <span className="text-xs font-semibold text-emerald-800 bg-emerald-50 px-2.5 py-1 rounded-md border border-emerald-200">
              {historicalReports.length} Confirmed Report{historicalReports.length === 1 ? '' : 's'}
            </span>
          </div>

          {historicalReports.length > 0 ? (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 text-[11px] uppercase">
                    <th className="py-2 px-3">Disease</th>
                    <th className="py-2 px-3">Location</th>
                    <th className="py-2 px-3">Date</th>
                    <th className="py-2 px-3">Distance</th>
                    <th className="py-2 px-3">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {historicalReports.map((hr: any, idx: number) => (
                    <tr key={idx} className="hover:bg-slate-50">
                      <td className="py-2 px-3 font-semibold text-slate-900">
                        {hr.disease_reported || hr.disease_name}
                      </td>
                      <td className="py-2 px-3 text-slate-700">
                        {hr.location || hr.village_or_district}
                      </td>
                      <td className="py-2 px-3 font-mono text-slate-600">
                        {hr.date || hr.reported_date}
                      </td>
                      <td className="py-2 px-3 font-mono text-emerald-800 font-semibold">
                        {hr.distance_km} km
                      </td>
                      <td className="py-2 px-3">
                        {hr.source_url ? (
                          <a
                            href={hr.source_url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-emerald-800 hover:underline font-medium"
                          >
                            <span>{hr.source_institution || 'Report'}</span>
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        ) : (
                          <span className="text-slate-600">
                            {hr.source_institution || hr.source_document}
                          </span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 text-xs text-slate-600 space-y-1.5">
              <p className="font-semibold text-slate-800">
                No confirmed historical disease reports found near this observation location.
              </p>
              <p>
                Only verified regional records from agricultural institutions are displayed here. General disease prevention guidance continues to apply.
              </p>
            </div>
          )}
        </div>
      </div>

      {/* D. Weather Conditions */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <CloudRain className="h-5 w-5 text-emerald-800" />
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section D
              </span>
              <h4 className="text-base font-bold text-slate-900">Weather Conditions &amp; Disease Suitability</h4>
            </div>
          </div>
          <span className="rounded-md bg-emerald-50 border border-emerald-200 px-3 py-1 text-xs font-semibold text-emerald-900">
            Suitability: {weatherSuitabilityScore != null ? `${(weatherSuitabilityScore * 100).toFixed(0)}% • ` : ''}
            {weatherSuitabilityLevel}
          </span>
        </div>

        {currentWeather ? (
          <div className="space-y-4">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-center gap-3">
                <Thermometer className="h-5 w-5 text-emerald-800 shrink-0" />
                <div>
                  <div className="text-[11px] text-slate-500 font-medium">Temperature</div>
                  <div className="text-base font-bold text-slate-900">
                    {currentWeather.temperature_celsius ?? '—'}°C
                  </div>
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-center gap-3">
                <Droplets className="h-5 w-5 text-emerald-800 shrink-0" />
                <div>
                  <div className="text-[11px] text-slate-500 font-medium">Relative Humidity</div>
                  <div className="text-base font-bold text-slate-900">
                    {currentWeather.relative_humidity_percent ?? '—'}%
                  </div>
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-center gap-3">
                <CloudRain className="h-5 w-5 text-emerald-800 shrink-0" />
                <div>
                  <div className="text-[11px] text-slate-500 font-medium">Rainfall</div>
                  <div className="text-base font-bold text-slate-900">
                    {currentWeather.precipitation_mm ?? '—'} mm
                  </div>
                </div>
              </div>
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 flex items-center gap-3">
                <Wind className="h-5 w-5 text-emerald-800 shrink-0" />
                <div>
                  <div className="text-[11px] text-slate-500 font-medium">Wind Speed</div>
                  <div className="text-base font-bold text-slate-900">
                    {currentWeather.wind_speed_kmh ?? '—'} km/h
                  </div>
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-700 space-y-1.5">
              <p className="leading-relaxed text-slate-800">{weatherExplanation}</p>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 pt-1">
                <span>
                  Source: {currentWeather.source || 'Regional Meteorological Service'} • Observed:{' '}
                  {currentWeather.observation_time || 'Recent'}
                </span>
                <span className="italic">
                  Weather suitability reflects environmental favorability, not proof of infection.
                </span>
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-600">
            Unable to retrieve weather information without confirmed observation coordinates.
          </div>
        )}
      </div>

      {/* Sections E & F Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* E. Prevention and Control */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center gap-2.5 border-b border-slate-100 pb-3">
            <ShieldCheck className="h-5 w-5 text-emerald-800" />
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section E
              </span>
              <h4 className="text-base font-bold text-slate-900">Prevention and Control</h4>
            </div>
          </div>

          {advisory?.management_plan ? (
            <div className="space-y-3 text-xs text-slate-700">
              {advisory.management_plan.immediate_actions.length > 0 && (
                <div className="rounded-lg border border-emerald-200 bg-emerald-50/60 p-3 space-y-1">
                  <div className="font-semibold text-emerald-950">Immediate Field Actions</div>
                  <ul className="list-disc pl-4 space-y-0.5 text-emerald-900">
                    {advisory.management_plan.immediate_actions.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
              {advisory.management_plan.field_management.length > 0 && (
                <div className="space-y-1">
                  <div className="font-semibold text-slate-900">Field &amp; Spread Management</div>
                  <ul className="list-disc pl-4 space-y-0.5">
                    {advisory.management_plan.field_management.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
              {advisory.management_plan.water_management.length > 0 && (
                <div className="space-y-1">
                  <div className="font-semibold text-slate-900">Irrigation &amp; Water Management</div>
                  <ul className="list-disc pl-4 space-y-0.5">
                    {advisory.management_plan.water_management.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
              {advisory.prevention_methods.length > 0 && (
                <div className="space-y-1">
                  <div className="font-semibold text-slate-900">Preventive Measures</div>
                  <ul className="list-disc pl-4 space-y-0.5">
                    {advisory.prevention_methods.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ) : (
            <ul className="list-disc pl-4 space-y-1.5 text-xs text-slate-700">
              {(analysisResult?.risk_assessment?.preventative_guidance || []).map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          )}
        </div>

        {/* F. Fertilizer and Treatment Recommendations */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <div className="flex items-center gap-2.5 border-b border-slate-100 pb-3">
            <FlaskConical className="h-5 w-5 text-emerald-800" />
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section F
              </span>
              <h4 className="text-base font-bold text-slate-900">
                Fertilizer &amp; Treatment Recommendations
              </h4>
            </div>
          </div>

          {/* Distinct Nutritional Management Box */}
          <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 space-y-2 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-bold text-emerald-950 flex items-center gap-1.5">
                <Sprout className="h-4 w-4 text-emerald-700" />
                <span>1. Nutritional &amp; Fertilizer Management</span>
              </span>
              <span className="text-[10px] font-semibold px-2 py-0.5 rounded bg-white border border-emerald-200 text-emerald-900">
                Soil Test Advised
              </span>
            </div>
            {advisory?.nutrient_advisory ? (
              <div className="space-y-1.5 text-slate-700">
                <p>
                  <strong className="text-slate-900">Nitrogen:</strong>{' '}
                  {advisory.nutrient_advisory.nitrogen_management}
                </p>
                <p>
                  <strong className="text-slate-900">Potassium:</strong>{' '}
                  {advisory.nutrient_advisory.potassium_management}
                </p>
                <p>
                  <strong className="text-slate-900">Balanced NPK &amp; Soil Health:</strong>{' '}
                  {advisory.nutrient_advisory.balanced_npk_importance}
                </p>
                <p className="text-[11px] font-medium text-amber-900 bg-amber-50 border border-amber-200 rounded-md p-2">
                  {advisory.nutrient_advisory.photo_prescription_warning}
                </p>
              </div>
            ) : (
              <p className="text-slate-600">
                Follow balanced NPK guidelines based on soil test results before adjusting fertilizer applications.
              </p>
            )}
          </div>

          {/* Distinct Disease Treatment Options Box */}
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2 text-xs">
            <div className="font-bold text-slate-900">2. Disease Treatment &amp; Biological Options</div>
            {advisory?.management_plan ? (
              <div className="space-y-2 text-slate-700">
                {advisory.management_plan.biological_control.length > 0 && (
                  <p>
                    <strong className="text-slate-900">Biological Options:</strong>{' '}
                    {advisory.management_plan.biological_control.join(' • ')}
                  </p>
                )}
                {advisory.management_plan.chemical_treatment.length > 0 ? (
                  advisory.management_plan.chemical_treatment.map((chem, idx) => (
                    <div key={idx} className="bg-white rounded-lg border border-slate-200 p-2.5 space-y-1">
                      <div className="font-semibold text-slate-900">{chem.product_info}</div>
                      <div className="text-[11px] text-slate-500">
                        {chem.applicability} • Source: {chem.official_source}
                      </div>
                      <p className="text-slate-700 leading-relaxed">{chem.label_instructions}</p>
                    </div>
                  ))
                ) : (
                  <p>No chemical spray is indicated for healthy or unconfirmed foliage.</p>
                )}
                <p className="text-[11px] text-slate-600 italic">
                  {advisory.management_plan.kvk_guidance}
                </p>
              </div>
            ) : (
              <ul className="list-disc pl-4 space-y-1 text-slate-700">
                {(analysisResult?.risk_assessment?.curative_measures || []).map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            )}
          </div>

          {/* Optional Crop Context Refiner */}
          {onRefineWithContext && (
            <div className="rounded-xl border border-slate-200 bg-white p-3.5 space-y-2.5">
              <div className="text-[11px] font-semibold text-slate-700">
                Refine Nutrient Guidance With Your Field Details (Optional)
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                <select
                  value={cropStage}
                  onChange={(e) => setCropStage(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs text-slate-800 bg-white"
                  aria-label="Crop growth stage"
                >
                  <option value="">Crop stage...</option>
                  <option value="Nursery / Seedling">Nursery / Seedling</option>
                  <option value="Active Tillering">Active Tillering</option>
                  <option value="Panicle Initiation">Panicle Initiation</option>
                  <option value="Heading / Flowering">Heading / Flowering</option>
                  <option value="Grain Filling">Grain Filling</option>
                </select>
                <input
                  type="text"
                  placeholder="Soil test notes"
                  value={soilTestInfo}
                  onChange={(e) => setSoilTestInfo(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs"
                />
                <input
                  type="text"
                  placeholder="Recent fertilizer"
                  value={fertilizerHistory}
                  onChange={(e) => setFertilizerHistory(e.target.value)}
                  className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs"
                />
              </div>
              <button
                type="button"
                disabled={loading}
                onClick={() =>
                  onRefineWithContext({
                    crop_stage: cropStage,
                    soil_test_info: soilTestInfo,
                    fertilizer_history: fertilizerHistory,
                  })
                }
                className="w-full sm:w-auto px-3.5 py-1.5 rounded-lg bg-emerald-800 hover:bg-emerald-900 text-white text-xs font-semibold transition disabled:opacity-50"
              >
                {loading ? 'Updating Advisory...' : 'Update Recommendations'}
              </button>
            </div>
          )}
        </div>
      </div>

      {/* G. AI Agricultural Advisory */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <BookOpen className="h-5 w-5 text-emerald-800" />
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                Section G
              </span>
              <h4 className="text-base font-bold text-slate-900">AI Agricultural Advisory &amp; References</h4>
            </div>
          </div>
          {advisory?.monitoring_advice && advisory.monitoring_advice.length > 0 && (
            <span className="text-xs text-slate-500 flex items-center gap-1">
              <Compass className="h-3.5 w-3.5 text-emerald-700" />
              <span>Follow-up scouting recommended</span>
            </span>
          )}
        </div>

        {analysisResult?.rag_explanation && (
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs text-slate-800 whitespace-pre-line leading-relaxed">
            {analysisResult.rag_explanation}
          </div>
        )}

        {advisory?.monitoring_advice && advisory.monitoring_advice.length > 0 && (
          <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-1.5 text-xs">
            <div className="font-semibold text-slate-900 flex items-center gap-1.5">
              <Info className="h-4 w-4 text-emerald-700" />
              <span>Follow-Up Field Monitoring</span>
            </div>
            <ul className="list-disc pl-4 space-y-1 text-slate-700">
              {advisory.monitoring_advice.map((m, idx) => (
                <li key={idx}>{m}</li>
              ))}
            </ul>
          </div>
        )}

        {/* Supporting Official Agricultural Sources */}
        <div className="space-y-2">
          <div className="text-xs font-semibold text-slate-800">
            Supporting Agricultural Sources &amp; References
          </div>
          {advisory?.sources && advisory.sources.length > 0 ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {advisory.sources.map((src, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1"
                >
                  <div className="font-semibold text-slate-900">{src.title}</div>
                  <div className="text-[11px] text-slate-600">
                    {src.institution}
                    {src.publication_date ? ` • Published ${src.publication_date}` : ''}
                  </div>
                  {src.url && (
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-800 hover:underline"
                    >
                      <span>View Reference Document</span>
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              ))}
            </div>
          ) : (
            <p className="text-xs text-slate-500">
              Official source links appear here when matched from the agricultural knowledge repository.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
