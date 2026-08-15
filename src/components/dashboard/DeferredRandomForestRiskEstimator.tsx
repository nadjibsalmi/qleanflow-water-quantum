"use client";

import dynamic from "next/dynamic";

const RandomForestRiskEstimator = dynamic(
  () =>
    import("@/components/dashboard/RandomForestRiskEstimator").then(
      (module) => module.RandomForestRiskEstimator
    ),
  {
    ssr: false,
    loading: () => <EstimatorLoadingState />,
  }
);

export function DeferredRandomForestRiskEstimator() {
  return <RandomForestRiskEstimator />;
}

function EstimatorLoadingState() {
  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-2" aria-busy="true">
      <div className="space-y-5">
        {Array.from({ length: 6 }, (_, index) => (
          <div key={index} className="space-y-2">
            <div className="h-4 w-2/5 animate-pulse rounded bg-surface-border" />
            <div className="h-2 w-full animate-pulse rounded-full bg-surface-border" />
          </div>
        ))}
      </div>
      <div className="flex min-h-64 items-center justify-center rounded-xl border border-surface-border bg-surface/40 p-6 text-center">
        <p className="text-sm text-muted">Loading validated model…</p>
      </div>
    </div>
  );
}
