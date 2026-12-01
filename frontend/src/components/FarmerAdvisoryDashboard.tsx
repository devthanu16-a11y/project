'use client';

import React, { useState } from 'react';
import { AdvisoryResponse, VideoFramePrediction } from '@/lib/api';

interface FarmerAdvisoryDashboardProps {
  advisory: AdvisoryResponse | null;
  loading: boolean;
  error: string | null;
  videoFrames?: VideoFramePrediction[] | null;
  onRegenerateWithContext?: (context: {
    crop_stage: string;
    soil_test_info: string;
    fertilizer_history: string;
  }) => Promise<void> | void;
}

export default function FarmerAdvisoryDashboard({
  advisory,
  loading,
  error,
  videoFrames,
  onRegenerateWithContext,
}: FarmerAdvisoryDashboardProps) {
  const [cropStage, setCropStage] = useState<string>('');
  const [soilTestInfo, setSoilTestInfo] = useState<string>('');
  const [fertilizerHistory, setFertilizerHistory] = useState<string>('');

  if (loading && !advisory) {
    return (
      <section className="rounded-2xl border border-emerald-200 bg-white p-6 shadow-md space-y-4">
        <div className="flex items-center gap-3">
          <div className="h-5 w-5 border-2 border-emerald-600 border-t-transparent animate-spin rounded-full" />
          <div>
            <h3 className="text-lg font-black tracking-tight text-slate-900">
              AI DISEASE DIAGNOSIS &amp; FARMER ADVISORY
            </h3>
            <p className="text-xs text-slate-500">
              Retrieving Qdrant/ICAR knowledge, live weather suitability, historical outbreaks, and Gemini advisory...
            </p>
          </div>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <div key={i} className="h-28 rounded-xl bg-slate-100 animate-pulse border border-slate-200" />
          ))}
        </div>
      </section>
    );
  }

  if (error && !advisory) {
    return (
      <section className="rounded-2xl border border-red-200 bg-red-50 p-6 shadow-sm space-y-2">
        <h3 className="text-base font-black text-red-900">
          AI DISEASE DIAGNOSIS &amp; FARMER ADVISORY
        </h3>
        <p className="text-xs text-red-800">{error}</p>
      </section>
    );
  }

  if (!advisory) {
    return (
      <section className="rounded-2xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center space-y-1.5">
        <h3 className="text-sm font-black uppercase tracking-wider text-slate-700">
          AI DISEASE DIAGNOSIS &amp; FARMER ADVISORY
        </h3>
        <p className="text-xs text-slate-500">
          Upload an image or video and run CNN prediction to generate grounded diagnosis, weather suitability, historical outbreaks, and farmer advisory.
        </p>
      </section>
    );
  }

  const framesList = videoFrames && videoFrames.length > 0 ? videoFrames : advisory.frame_predictions;
  const wa = advisory.weather_analysis;
  const cw = wa?.current_weather;

  return (
    <section className="rounded-2xl border-2 border-emerald-600/80 bg-white p-6 sm:p-8 shadow-xl space-y-6">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 border-b border-slate-200 pb-5">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 rounded-md bg-emerald-50 px-2.5 py-1 text-[11px] font-black uppercase tracking-wider text-emerald-800 border border-emerald-200">
            <span>🌾</span>
            <span>Grounded Agronomic Decision Support</span>
          </div>
          <h3 className="text-xl sm:text-2xl font-black tracking-tight text-slate-900">
            AI DISEASE DIAGNOSIS &amp; FARMER ADVISORY
          </h3>
          <p className="text-xs text-slate-500">
            Engine: <span className="font-semibold text-slate-700">{advisory.generation_engine}</span> •
            Model: <span className="font-mono text-slate-700">{advisory.model_name}</span> ({advisory.model_version}) •
            Predicted: <span className="font-mono text-slate-600">{advisory.prediction_timestamp}</span>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`px-3 py-1.5 rounded-xl text-xs font-black border ${
              advisory.is_uncertain
                ? 'bg-amber-100 text-amber-900 border-amber-300'
                : advisory.predicted_disease === 'Healthy Rice Leaf'
                ? 'bg-emerald-100 text-emerald-900 border-emerald-300'
                : 'bg-sky-100 text-sky-900 border-sky-300'
            }`}
          >
            {advisory.is_uncertain ? '⚠️ Uncertain Diagnosis' : `✓ ${advisory.predicted_disease}`} (
            {(advisory.confidence * 100).toFixed(1)}%)
          </span>
          <span className="px-2.5 py-1.5 rounded-xl bg-slate-100 border border-slate-200 text-[11px] font-mono text-slate-600">
            Media: {advisory.media_type}
          </span>
        </div>
      </div>

      {/* Uncertain Diagnosis Warning Banner */}
      {advisory.is_uncertain && (
        <div className="rounded-xl border-2 border-amber-400 bg-amber-50 p-4 text-amber-950 space-y-1">
          <div className="font-black text-sm flex items-center gap-2">
            <span>⚠️</span>
            <span>Low CNN Confidence — Uncertain Diagnosis</span>
          </div>
          <p className="text-xs leading-relaxed">
            {advisory.uncertain_message ||
              `Confidence (${(advisory.confidence * 100).toFixed(1)}%) is below the ${(advisory.confidence_threshold * 100).toFixed(0)}% threshold. Please capture and upload another clear, close-up, well-lit leaf photograph before taking chemical action.`}
          </p>
        </div>
      )}

      {/* Optional Farmer Crop Context Refiner */}
      {onRegenerateWithContext && (
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h4 className="text-xs font-extrabold uppercase tracking-wider text-slate-700">
                Optional Field Context (Improves Nutrient &amp; Causal Accuracy)
              </h4>
              <p className="text-[11px] text-slate-500">
                Share crop stage, soil test status, or recent fertilizer applications to refine advisory without guessing.
              </p>
            </div>
            <button
              type="button"
              disabled={loading}
              onClick={() =>
                onRegenerateWithContext({
                  crop_stage: cropStage,
                  soil_test_info: soilTestInfo,
                  fertilizer_history: fertilizerHistory,
                })
              }
              className="px-3.5 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-bold shadow-sm transition disabled:opacity-50 shrink-0"
            >
              {loading ? 'Updating Advisory...' : 'Update Advisory with Field Details'}
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div>
              <label className="text-[10px] font-bold uppercase text-slate-500">Crop Stage</label>
              <select
                value={cropStage}
                onChange={(e) => setCropStage(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              >
                <option value="">Not specified</option>
                <option value="Nursery / Seedling">Nursery / Seedling</option>
                <option value="Active Tillering">Active Tillering</option>
                <option value="Panicle Initiation / Booting">Panicle Initiation / Booting</option>
                <option value="Heading / Flowering">Heading / Flowering</option>
                <option value="Grain Filling / Ripening">Grain Filling / Ripening</option>
              </select>
            </div>
            <div>
              <label className="text-[10px] font-bold uppercase text-slate-500">Soil Test Status</label>
              <input
                type="text"
                placeholder="e.g., Low K, Soil Health Card available..."
                value={soilTestInfo}
                onChange={(e) => setSoilTestInfo(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              />
            </div>
            <div>
              <label className="text-[10px] font-bold uppercase text-slate-500">Current Fertilizer Details</label>
              <input
                type="text"
                placeholder="e.g., Urea applied 10 days ago..."
                value={fertilizerHistory}
                onChange={(e) => setFertilizerHistory(e.target.value)}
                className="w-full mt-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
              />
            </div>
          </div>
        </div>
      )}

      {/* Video Frame-Wise Aggregation Summary (when media_type is video) */}
      {framesList && framesList.length > 0 && (
        <div className="rounded-xl border border-sky-200 bg-sky-50/60 p-4 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h4 className="text-xs font-extrabold uppercase tracking-wider text-sky-900">
              🎥 Video Frame Aggregation ({framesList.length} Sampled Frames → Single Diagnosis: {advisory.predicted_disease})
            </h4>
            <span className="text-[11px] text-sky-800 font-medium">
              Frames are aggregated into one consensus diagnosis, not treated as separate outbreaks.
            </span>
          </div>
          <div className="flex flex-wrap gap-2">
            {framesList.map((fp) => (
              <div
                key={fp.frame_index}
                className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-[11px] shadow-xs"
              >
                <span className="font-mono text-slate-400">#{fp.frame_index} ({fp.timestamp_sec}s):</span>{' '}
                <strong className="text-slate-800">{fp.predicted_class}</strong>{' '}
                <span className="font-mono text-emerald-700">{(fp.confidence * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 10-CARD ADVISORY GRID */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Card 1: Disease Overview */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>1.</span>
              <span>Disease Overview</span>
            </h4>
            <span className="text-[10px] font-bold uppercase px-2 py-0.5 rounded bg-emerald-100 text-emerald-800">
              {advisory.disease_overview.disease_type}
            </span>
          </div>
          <div className="text-xs space-y-2 text-slate-700">
            <div>
              <span className="font-bold text-slate-900">Predicted Class:</span>{' '}
              <span>{advisory.disease_overview.disease_name}</span>{' '}
              <span className="font-mono text-emerald-700 font-bold">
                ({(advisory.confidence * 100).toFixed(1)}%)
              </span>
            </div>
            <div>
              <span className="font-bold text-slate-900">Causal Pathogen:</span>{' '}
              <span className="italic">{advisory.disease_overview.causal_pathogen}</span>
            </div>
            <p className="leading-relaxed bg-white p-3 rounded-lg border border-slate-200 text-slate-800">
              {advisory.disease_overview.farmer_summary}
            </p>
            {advisory.disease_overview.crop_stages_affected.length > 0 && (
              <div>
                <span className="font-bold text-slate-900 block mb-1">Stages Commonly Affected:</span>
                <div className="flex flex-wrap gap-1.5">
                  {advisory.disease_overview.crop_stages_affected.map((st, idx) => (
                    <span
                      key={idx}
                      className="text-[11px] bg-white border border-slate-200 px-2 py-0.5 rounded-md text-slate-700"
                    >
                      {st}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Card 2: Symptoms and Identification */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>2.</span>
              <span>Symptoms and Identification</span>
            </h4>
            <span className="text-[10px] font-mono text-slate-500">Field Visual Traits</span>
          </div>
          {advisory.symptoms.length > 0 ? (
            <ul className="list-disc pl-4 space-y-1.5 text-xs text-slate-700">
              {advisory.symptoms.map((sym, idx) => (
                <li key={idx} className="leading-relaxed">{sym}</li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-500">No symptom records available for this classification.</p>
          )}
          {advisory.disease_overview.warning_signs.length > 0 && (
            <div className="bg-amber-50 border border-amber-200 rounded-lg p-3 space-y-1">
              <div className="text-[11px] font-bold text-amber-900">Key Escalation Warning Signs:</div>
              <ul className="list-disc pl-4 text-[11px] text-amber-900 space-y-0.5">
                {advisory.disease_overview.warning_signs.map((ws, i) => (
                  <li key={i}>{ws}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Card 3: Why This Disease May Have Occurred */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>3.</span>
              <span>Why This Disease May Have Occurred</span>
            </h4>
            <span className="text-[10px] font-mono text-slate-500">Evidence Separation</span>
          </div>
          <div className="space-y-2.5 text-xs">
            <div className="bg-emerald-50/80 border border-emerald-200 rounded-lg p-3 space-y-1">
              <div className="font-bold text-emerald-900">Confirmed Information</div>
              <ul className="list-disc pl-4 text-emerald-950 space-y-0.5">
                {advisory.causal_analysis.confirmed_information.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-1">
              <div className="font-bold text-slate-800">Possible Contributing Factors</div>
              <ul className="list-disc pl-4 text-slate-700 space-y-0.5">
                {advisory.causal_analysis.possible_contributing_factors.map((p, idx) => (
                  <li key={idx}>{p}</li>
                ))}
              </ul>
            </div>
            <div className="bg-amber-50/70 border border-amber-200 rounded-lg p-3 space-y-1">
              <div className="font-bold text-amber-900">Cannot Be Determined From Available Data</div>
              <ul className="list-disc pl-4 text-amber-950 space-y-0.5">
                {advisory.causal_analysis.cannot_be_determined.map((u, idx) => (
                  <li key={idx}>{u}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        {/* Card 4: Weather and Environmental Analysis */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>4.</span>
              <span>Weather and Environmental Analysis</span>
            </h4>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-sky-100 text-sky-900">
              {wa.risk_category || 'Pending Location'}
            </span>
          </div>
          {wa.available && cw ? (
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                <div className="bg-white p-2 rounded-lg border border-slate-200 text-center">
                  <div className="text-[10px] text-slate-400 font-bold uppercase">Temp</div>
                  <div className="font-black text-slate-800">{cw.temperature_celsius}°C</div>
                </div>
                <div className="bg-white p-2 rounded-lg border border-slate-200 text-center">
                  <div className="text-[10px] text-slate-400 font-bold uppercase">Humidity</div>
                  <div className="font-black text-slate-800">{cw.relative_humidity_percent}%</div>
                </div>
                <div className="bg-white p-2 rounded-lg border border-slate-200 text-center">
                  <div className="text-[10px] text-slate-400 font-bold uppercase">Rain</div>
                  <div className="font-black text-slate-800">{cw.precipitation_mm} mm</div>
                </div>
                <div className="bg-white p-2 rounded-lg border border-slate-200 text-center">
                  <div className="text-[10px] text-slate-400 font-bold uppercase">Wind</div>
                  <div className="font-black text-slate-800">{cw.wind_speed_kmh} km/h</div>
                </div>
              </div>
              <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-1">
                <div className="flex justify-between font-bold text-slate-800">
                  <span>Suitability Index</span>
                  <span className="font-mono text-emerald-800">
                    {wa.disease_suitability != null ? `${(wa.disease_suitability * 100).toFixed(0)}%` : 'N/A'} ({wa.suitability_level})
                  </span>
                </div>
                <p className="text-slate-700 leading-relaxed">{wa.explanation}</p>
                <p className="text-[10px] text-slate-400">Source: {cw.source}</p>
              </div>
              {wa.forecast_available && wa.forecast && wa.forecast.length > 0 && (
                <div className="space-y-1">
                  <div className="text-[10px] font-bold uppercase text-slate-500">3-Day Weather Forecast</div>
                  <div className="grid grid-cols-3 gap-2">
                    {wa.forecast.map((f, idx) => (
                      <div key={idx} className="bg-white p-2 rounded border border-slate-200 text-[10px]">
                        <div className="font-mono font-bold text-slate-700">{f.date}</div>
                        <div className="text-slate-600">{f.temp_min_c ?? '—'}–{f.temp_max_c ?? '—'}°C</div>
                        <div className="text-sky-700">Rain: {f.precipitation_mm ?? 0} mm</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              <p className="text-[11px] italic text-slate-500">{wa.disclaimer}</p>
            </div>
          ) : (
            <div className="bg-white p-4 rounded-lg border border-slate-200 text-xs text-slate-600 space-y-1">
              <p className="font-semibold text-slate-800">Location coordinates needed for weather analysis.</p>
              <p>{wa.explanation}</p>
            </div>
          )}
        </div>

        {/* Card 5: Historical Disease Reports Near This Location */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>5.</span>
              <span>Historical Disease Reports Near This Location</span>
            </h4>
            <span className="text-[10px] font-mono font-bold text-emerald-700">
              {advisory.historical_reports.length} Confirmed Records
            </span>
          </div>
          {advisory.historical_reports.length > 0 ? (
            <div className="space-y-2">
              <p className="text-[11px] text-emerald-800 font-medium">
                Verified historical outbreak bulletins retrieved from Qdrant/ICAR records (distinct from general management advice):
              </p>
              <div className="overflow-x-auto bg-white rounded-lg border border-slate-200">
                <table className="w-full text-left text-[11px]">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-100 text-slate-600 uppercase text-[10px]">
                      <th className="py-1.5 px-2">Disease</th>
                      <th className="py-1.5 px-2">Location</th>
                      <th className="py-1.5 px-2">Date</th>
                      <th className="py-1.5 px-2">Dist</th>
                      <th className="py-1.5 px-2">Severity</th>
                      <th className="py-1.5 px-2">Source</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {advisory.historical_reports.map((hr, idx) => (
                      <tr key={idx} className="hover:bg-slate-50">
                        <td className="py-1.5 px-2 font-bold text-slate-800">{hr.disease_reported || hr.disease_name}</td>
                        <td className="py-1.5 px-2 text-slate-700">{hr.location || hr.village_or_district}</td>
                        <td className="py-1.5 px-2 font-mono text-slate-600">{hr.date || hr.reported_date}</td>
                        <td className="py-1.5 px-2 font-mono text-emerald-700">{hr.distance_km} km</td>
                        <td className="py-1.5 px-2">{hr.severity || hr.severity_level || 'N/A'}</td>
                        <td className="py-1.5 px-2">
                          {hr.source_url ? (
                            <a
                              href={hr.source_url}
                              target="_blank"
                              rel="noreferrer"
                              className="text-emerald-700 hover:underline font-semibold"
                            >
                              {hr.source_institution || 'Bulletin ↗'}
                            </a>
                          ) : (
                            <span>{hr.source_institution || hr.source_document}</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="bg-white p-4 rounded-lg border border-slate-200 text-xs text-slate-600 space-y-1">
              <p className="font-semibold text-slate-800">
                No confirmed historical outbreak reports found for this location.
              </p>
              <p className="text-[11px] text-slate-500">
                Historical reports are never fabricated when zero regional records match your coordinates.
              </p>
            </div>
          )}
        </div>

        {/* Card 6: Prevention Methods */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>6.</span>
              <span>Prevention Methods</span>
            </h4>
            <span className="text-[10px] font-mono text-slate-500">Cultural &amp; Preventive</span>
          </div>
          <ul className="list-disc pl-4 space-y-1.5 text-xs text-slate-700">
            {advisory.prevention_methods.map((pm, idx) => (
              <li key={idx} className="leading-relaxed">{pm}</li>
            ))}
          </ul>
          {advisory.cultural_management && advisory.cultural_management.length > 0 && (
            <div className="bg-white p-3 rounded-lg border border-slate-200 space-y-1">
              <div className="text-[11px] font-bold text-slate-800">Cultural Field Practices:</div>
              <ul className="list-disc pl-4 text-[11px] text-slate-700 space-y-0.5">
                {advisory.cultural_management.map((cm, idx) => (
                  <li key={idx}>{cm}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Card 7: Fertilizer and Nutrient Recommendations */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>7.</span>
              <span>Fertilizer and Nutrient Recommendations</span>
            </h4>
            <span className="text-[10px] font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-900">
              {advisory.nutrient_advisory.soil_test_recommended ? 'Soil Test Recommended' : 'Balanced NPK'}
            </span>
          </div>
          <div className="space-y-2 text-xs text-slate-700">
            <div className="bg-white p-2.5 rounded-lg border border-slate-200">
              <strong className="text-slate-900">Nitrogen Attention:</strong>{' '}
              {advisory.nutrient_advisory.nitrogen_management}
            </div>
            <div className="bg-white p-2.5 rounded-lg border border-slate-200">
              <strong className="text-slate-900">Potassium Management:</strong>{' '}
              {advisory.nutrient_advisory.potassium_management}
            </div>
            <div className="bg-white p-2.5 rounded-lg border border-slate-200">
              <strong className="text-slate-900">Balanced NPK &amp; Soil Health:</strong>{' '}
              {advisory.nutrient_advisory.balanced_npk_importance}{' '}
              {advisory.nutrient_advisory.organic_manure_soil_health}
            </div>
            <div className="bg-amber-50 border border-amber-200 p-2.5 rounded-lg text-[11px] text-amber-950">
              <strong>Advisory Safeguard:</strong> {advisory.nutrient_advisory.photo_prescription_warning}
              {advisory.nutrient_advisory.missing_context_requested.length > 0 && (
                <div className="mt-1">
                  Needed for exact doses: {advisory.nutrient_advisory.missing_context_requested.join(', ')}.
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Card 8: Treatment and Management (Structured A-G) */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>8.</span>
              <span>Treatment and Management</span>
            </h4>
            <span className="text-[10px] font-mono text-slate-500">Structured A–G Plan</span>
          </div>
          <div className="space-y-2 text-[11px] text-slate-700">
            <div><strong className="text-slate-900">A. Immediate Actions:</strong> {advisory.management_plan.immediate_actions.join(' • ')}</div>
            {advisory.management_plan.field_management.length > 0 && (
              <div><strong className="text-slate-900">B. Field Management:</strong> {advisory.management_plan.field_management.join(' • ')}</div>
            )}
            {advisory.management_plan.water_management.length > 0 && (
              <div><strong className="text-slate-900">C. Water Management:</strong> {advisory.management_plan.water_management.join(' • ')}</div>
            )}
            {advisory.management_plan.nutrient_management.length > 0 && (
              <div><strong className="text-slate-900">D. Nutrient Management:</strong> {advisory.management_plan.nutrient_management.join(' • ')}</div>
            )}
            {advisory.management_plan.biological_control.length > 0 && (
              <div><strong className="text-slate-900">E. Biological Control:</strong> {advisory.management_plan.biological_control.join(' • ')}</div>
            )}
            {advisory.management_plan.chemical_treatment.length > 0 ? (
              <div className="bg-white p-2.5 rounded-lg border border-slate-200 space-y-1">
                <div className="font-bold text-slate-900">F. Official Chemical Options (Label-Based Only):</div>
                {advisory.management_plan.chemical_treatment.map((chem, idx) => (
                  <div key={idx} className="space-y-0.5">
                    <div className="font-semibold text-emerald-900">{chem.product_info}</div>
                    <div className="text-slate-600">{chem.applicability} • Source: {chem.official_source}</div>
                    <div className="text-slate-700">{chem.label_instructions}</div>
                  </div>
                ))}
              </div>
            ) : (
              <div><strong className="text-slate-900">F. Chemical Treatment:</strong> None required / not applicable.</div>
            )}
            {advisory.management_plan.future_prevention.length > 0 && (
              <div><strong className="text-slate-900">G. Future Prevention:</strong> {advisory.management_plan.future_prevention.join(' • ')}</div>
            )}
            <p className="text-[11px] bg-emerald-50 border border-emerald-200 p-2 rounded text-emerald-900">
              {advisory.management_plan.kvk_guidance}
            </p>
          </div>
        </div>

        {/* Card 9: Follow-up Monitoring */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>9.</span>
              <span>Follow-up Monitoring</span>
            </h4>
            <span className="text-[10px] font-mono text-slate-500">Field Scouting &amp; Limits</span>
          </div>
          <ul className="list-disc pl-4 space-y-1.5 text-xs text-slate-700">
            {advisory.monitoring_advice.map((ma, idx) => (
              <li key={idx}>{ma}</li>
            ))}
          </ul>
          {advisory.limitations.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-lg p-3 space-y-1">
              <div className="text-[11px] font-bold text-slate-800">Diagnostic Limitations:</div>
              <ul className="list-disc pl-4 text-[11px] text-slate-600 space-y-0.5">
                {advisory.limitations.map((lim, idx) => (
                  <li key={idx}>{lim}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* Card 10: Agricultural Sources and References */}
        <div className="rounded-xl border border-slate-200 bg-slate-50 p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-slate-200 pb-2">
            <h4 className="text-sm font-black text-slate-900 flex items-center gap-2">
              <span>10.</span>
              <span>Agricultural Sources and References</span>
            </h4>
            <span className="text-[10px] font-mono text-emerald-700 font-bold">
              {advisory.sources.length} Verified Sources
            </span>
          </div>
          {advisory.sources.length > 0 ? (
            <ul className="space-y-2 text-xs">
              {advisory.sources.map((src, idx) => (
                <li key={idx} className="bg-white p-2.5 rounded-lg border border-slate-200 space-y-0.5">
                  <div className="font-bold text-slate-800">{src.title}</div>
                  <div className="text-[11px] text-slate-600">
                    {src.institution} {src.publication_date ? `• Published: ${src.publication_date}` : ''}
                  </div>
                  {src.url && (
                    <a
                      href={src.url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[11px] text-emerald-700 hover:underline font-mono break-all"
                    >
                      {src.url} ↗
                    </a>
                  )}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-slate-500">
              No external reference URLs stored for this entry. Consult your local ICAR KVK extension office.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
