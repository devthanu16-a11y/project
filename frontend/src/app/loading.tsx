export default function Loading() {
  return (
    <div className="flex flex-col items-center justify-center min-h-[60vh] text-center px-4 space-y-3">
      <div className="h-8 w-8 animate-spin rounded-full border-3 border-emerald-600 border-t-transparent" />
      <p className="text-xs font-medium text-slate-500">Loading Agronomic Framework...</p>
    </div>
  );
}
