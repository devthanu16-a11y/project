'use client';

import { useEffect } from 'react';

export default function ErrorBoundary({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  useEffect(() => {
    console.error('Application Runtime Error:', error);
  }, [error]);

  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center px-4">
      <div className="rounded-full bg-red-100 p-4 mb-4 text-red-600 text-3xl">
        ⚠️
      </div>
      <h2 className="text-xl font-bold text-slate-900 mb-2">Something went wrong</h2>
      <p className="text-xs text-slate-600 mb-4 max-w-md font-mono bg-slate-50 p-3 rounded-lg border border-slate-200">
        {error.message || 'An unexpected application error occurred.'}
      </p>
      <button
        onClick={() => reset()}
        className="rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800 transition"
      >
        Try Again
      </button>
    </div>
  );
}
