'use client';

import React from 'react';
import {
  Award,
  BarChart3,
  CheckCircle2,
  Database,
  ExternalLink,
  Layers,
  RefreshCw,
  TrendingUp,
} from 'lucide-react';
import { TrainingStatusResponse } from '@/lib/api';

interface ModelDashboardSectionProps {
  trainingStatus: TrainingStatusResponse | null;
  loading: boolean;
  error?: string | null;
  onRefresh: () => void;
}

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api';

export default function ModelDashboardSection({
  trainingStatus,
  loading,
  error,
  onRefresh,
}: ModelDashboardSectionProps) {
  const datasetTotal = trainingStatus?.dataset_image_count ?? null;
  const numClasses = trainingStatus?.num_classes ?? trainingStatus?.class_names?.length ?? null;
  const splits = trainingStatus?.splits;
  const bestModel =
    trainingStatus?.best_model_name || trainingStatus?.final_metrics?.best_model || null;
  const testAcc = trainingStatus?.final_metrics?.test_accuracy;
  const comparison = trainingStatus?.model_comparison;
  const history = trainingStatus?.history;

  const confusionUrl = `${API_BASE_URL}/training/artifacts/confusion_matrix.png`;
  const historyUrl = `${API_BASE_URL}/training/artifacts/training_history.png`;

  return (
    <div className="space-y-6">
      {/* Header Card */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-emerald-50 text-emerald-800 border border-emerald-200">
              <BarChart3 className="h-5 w-5" />
            </div>
            <div>
              <h3 className="text-lg font-bold text-slate-900">
                CNN Model Training &amp; Evaluation Dashboard
              </h3>
              <p className="text-xs text-slate-500">
                Verified transfer learning metrics and held-out test benchmarks across rice foliar disease classes.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {trainingStatus?.status && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-semibold text-emerald-800 border border-emerald-200 capitalize">
                <CheckCircle2 className="h-3.5 w-3.5" />
                <span>{trainingStatus.status}</span>
              </span>
            )}
            <button
              type="button"
              onClick={onRefresh}
              disabled={loading}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-800 hover:bg-emerald-900 px-3.5 py-2 text-xs font-semibold text-white transition disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span>{loading ? 'Refreshing...' : 'Refresh Metrics'}</span>
            </button>
          </div>
        </div>

        {error && (
          <div className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
            {error}
          </div>
        )}

        {/* KPI Cards (Actual Backend Values Only) */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-5">
          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <Database className="h-3.5 w-3.5 text-emerald-700" />
              <span>Dataset Images</span>
            </div>
            <div className="text-2xl font-bold text-slate-900 mt-1">
              {datasetTotal != null ? datasetTotal.toLocaleString() : loading ? 'Loading...' : '—'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Verified rice leaf images</div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <Layers className="h-3.5 w-3.5 text-emerald-700" />
              <span>Disease Classes</span>
            </div>
            <div className="text-2xl font-bold text-emerald-900 mt-1">
              {numClasses != null ? numClasses : loading ? '...' : '—'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Supported rice foliar categories</div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <Award className="h-3.5 w-3.5 text-emerald-700" />
              <span>Selected Model</span>
            </div>
            <div className="text-lg font-bold text-slate-900 mt-1.5 truncate">
              {bestModel || (loading ? 'Loading...' : '—')}
            </div>
            <div className="text-[11px] text-emerald-800 font-medium mt-0.5">
              Active production classifier
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
            <div className="flex items-center gap-1.5 text-xs font-medium text-slate-500">
              <TrendingUp className="h-3.5 w-3.5 text-emerald-700" />
              <span>Test Accuracy</span>
            </div>
            <div className="text-2xl font-bold text-emerald-800 mt-1">
              {testAcc != null ? `${(testAcc * 100).toFixed(2)}%` : loading ? '...' : '—'}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5">Held-out test evaluation</div>
          </div>
        </div>
      </div>

      {/* Dataset Split & Classes */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <h4 className="text-sm font-bold text-slate-900">
          Training, Validation &amp; Test Split
        </h4>
        {splits ? (
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div className="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4">
              <div className="text-xs font-semibold text-emerald-900">Training Set (70%)</div>
              <div className="text-2xl font-bold text-slate-900 mt-1">
                {splits.train.toLocaleString()} Images
              </div>
              <p className="text-[11px] text-slate-600 mt-1">Augmented foliar training partition</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-semibold text-slate-800">Validation Set (15%)</div>
              <div className="text-2xl font-bold text-slate-900 mt-1">
                {splits.val.toLocaleString()} Images
              </div>
              <p className="text-[11px] text-slate-600 mt-1">Checkpoint &amp; hyperparameter selection</p>
            </div>
            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
              <div className="text-xs font-semibold text-slate-800">Held-Out Test Set (15%)</div>
              <div className="text-2xl font-bold text-slate-900 mt-1">
                {splits.test.toLocaleString()} Images
              </div>
              <p className="text-[11px] text-slate-600 mt-1">Unseen evaluation benchmark</p>
            </div>
          </div>
        ) : (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-500">
            Dataset split metrics will appear once loaded from the evaluation summary.
          </div>
        )}

        {trainingStatus?.class_names && trainingStatus.class_names.length > 0 && (
          <div className="pt-1">
            <div className="text-xs font-semibold text-slate-700 mb-2">Evaluated Classes:</div>
            <div className="flex flex-wrap gap-2">
              {trainingStatus.class_names.map((cls) => (
                <span
                  key={cls}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-800"
                >
                  <span className="h-2 w-2 rounded-full bg-emerald-600" />
                  <span>{cls}</span>
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Model Comparison Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <h4 className="text-sm font-bold text-slate-900">
            Model Architecture Comparison (Held-Out Test Set)
          </h4>
          <span className="text-xs text-slate-500">Actual evaluation metrics</span>
        </div>

        {comparison && Object.keys(comparison).length > 0 ? (
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600 font-semibold">
                  <th className="py-2.5 px-3">Architecture</th>
                  <th className="py-2.5 px-3">Val Accuracy</th>
                  <th className="py-2.5 px-3">Val Loss</th>
                  <th className="py-2.5 px-3">Test Accuracy</th>
                  <th className="py-2.5 px-3">Precision</th>
                  <th className="py-2.5 px-3">Recall</th>
                  <th className="py-2.5 px-3">F1-Score</th>
                  <th className="py-2.5 px-3">Selection</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {Object.entries(comparison).map(([archName, metrics]) => {
                  const isSelected = bestModel === archName;
                  return (
                    <tr key={archName} className={isSelected ? 'bg-emerald-50/40' : 'hover:bg-slate-50'}>
                      <td className="py-3 px-3 font-bold text-slate-900">{archName}</td>
                      <td className="py-3 px-3 font-mono">{(metrics.val_accuracy * 100).toFixed(2)}%</td>
                      <td className="py-3 px-3 font-mono">{metrics.val_loss.toFixed(4)}</td>
                      <td className="py-3 px-3 font-mono font-bold text-emerald-800">
                        {(metrics.test_accuracy * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-3 font-mono">
                        {(metrics.precision_weighted * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-3 font-mono">
                        {(metrics.recall_weighted * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-3 font-mono font-semibold">
                        {(metrics.f1_score_weighted * 100).toFixed(2)}%
                      </td>
                      <td className="py-3 px-3">
                        {isSelected ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-900 border border-emerald-300">
                            Selected Model
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-500">Evaluated</span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-xs text-slate-500">
            Model comparison results are not yet available.
          </div>
        )}
      </div>

      {/* Per-Epoch Training & Validation Accuracy/Loss Summary */}
      {history && Object.keys(history).length > 0 && (
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm space-y-4">
          <h4 className="text-sm font-bold text-slate-900">
            Epoch-Wise Training &amp; Validation Metrics
          </h4>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {Object.entries(history).map(([archName, hData]) => (
              <div key={archName} className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2">
                <div className="text-xs font-bold text-slate-900">{archName}</div>
                <div className="overflow-x-auto bg-white rounded-lg border border-slate-200">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="py-1.5 px-2.5">Epoch</th>
                        <th className="py-1.5 px-2.5">Train Loss</th>
                        <th className="py-1.5 px-2.5">Train Acc</th>
                        <th className="py-1.5 px-2.5">Val Loss</th>
                        <th className="py-1.5 px-2.5">Val Acc</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {(hData.train_loss || []).map((tLoss, idx) => (
                        <tr key={idx}>
                          <td className="py-1.5 px-2.5 font-semibold">{idx + 1}</td>
                          <td className="py-1.5 px-2.5">{tLoss.toFixed(4)}</td>
                          <td className="py-1.5 px-2.5">
                            {((hData.train_acc?.[idx] ?? 0) * 100).toFixed(2)}%
                          </td>
                          <td className="py-1.5 px-2.5">{(hData.val_loss?.[idx] ?? 0).toFixed(4)}</td>
                          <td className="py-1.5 px-2.5 font-semibold text-emerald-800">
                            {((hData.val_acc?.[idx] ?? 0) * 100).toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Visual Plots: Confusion Matrix & Training Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
              Confusion Matrix (Test Split)
            </h4>
            <a
              href={confusionUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs font-medium text-emerald-800 hover:underline"
            >
              <span>Open Full Image</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 flex items-center justify-center min-h-[280px]">
            <img
              src={confusionUrl}
              alt="Model Confusion Matrix"
              className="max-h-96 w-auto object-contain rounded"
            />
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
          <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700">
              Training &amp; Validation Accuracy / Loss
            </h4>
            <a
              href={historyUrl}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs font-medium text-emerald-800 hover:underline"
            >
              <span>Open Full Image</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 flex items-center justify-center min-h-[280px]">
            <img
              src={historyUrl}
              alt="Training and Validation Curves"
              className="max-h-96 w-auto object-contain rounded"
            />
          </div>
        </div>
      </div>
    </div>
  );
}
