"use client";

import { useMemo, useState } from "react";
import { AlertTriangle, TreePine } from "lucide-react";
import {
  estimateRandomForestRisk,
  type RandomForestRiskLevel,
} from "@/algorithms/randomForestEstimator";

/**
 * Keep the risk-color map aligned with the `RiskLevel` union so every level
 * has exactly one style and misspelled or missing keys fail during type
 * checking instead of rendering an undefined class at runtime.
 */
const RISK_COLORS: Record<RandomForestRiskLevel, string> = {
  low: "text-success",
  moderate: "text-accent",
  high: "text-warning",
  critical: "text-danger",
};

/**
 * The flagship interactive feature: the validated random-forest artifact
 * (scripts/random_forest_artifact.json) runs entirely in the browser as the
 * user adjusts inputs. The same exported preprocessing, tree parameters, and
 * validation-selected risk threshold are used here and in Python fixtures.
 */
export function RandomForestRiskEstimator() {
  const [distanceToRiverKm, setDistanceToRiverKm] = useState(10);
  const [isMiningZone, setIsMiningZone] = useState(false);
  const [contaminationLevel, setContaminationLevel] = useState(3);
  const [waterAccessScore, setWaterAccessScore] = useState(5);
  const [avgHouseholdIncomeGHS, setAvgHouseholdIncomeGHS] = useState(2700);
  const [educationYears, setEducationYears] = useState(7);

  const result = useMemo(
    () =>
      estimateRandomForestRisk({
        distanceToRiverKm,
        isMiningZone,
        contaminationLevel,
        waterAccessScore,
        avgHouseholdIncomeGHS,
        educationYears,
      }),
    [
      distanceToRiverKm,
      isMiningZone,
      contaminationLevel,
      waterAccessScore,
      avgHouseholdIncomeGHS,
      educationYears,
    ]
  );

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
      <div className="space-y-5">
        <SliderInput
          label="Distance to nearest river"
          value={distanceToRiverKm}
          onChange={setDistanceToRiverKm}
          min={0}
          max={30}
          step={0.5}
          unit="km"
        />
        <SliderInput
          label="Contamination level (measured)"
          value={contaminationLevel}
          onChange={setContaminationLevel}
          min={0}
          max={10}
          step={0.1}
        />
        <SliderInput
          label="Water access score"
          value={waterAccessScore}
          onChange={setWaterAccessScore}
          min={0}
          max={10}
          step={0.1}
        />
        <SliderInput
          label="Avg. household income"
          value={avgHouseholdIncomeGHS}
          onChange={setAvgHouseholdIncomeGHS}
          min={200}
          max={6000}
          step={50}
          unit="GHS"
        />
        <SliderInput
          label="Avg. education level"
          value={educationYears}
          onChange={setEducationYears}
          min={0}
          max={16}
          step={0.5}
          unit="years"
        />
        <label
          htmlFor="mining-zone"
          className="flex items-center gap-3 text-sm cursor-pointer"
        >
          <input
            id="mining-zone"
            type="checkbox"
            checked={isMiningZone}
            onChange={(e) => setIsMiningZone(e.target.checked)}
            className="w-4 h-4 rounded accent-accent"
          />
          Located in an active mining zone
        </label>
      </div>

      <div className="flex flex-col justify-center">
        <div
          className="rounded-xl border border-surface-border bg-surface/40 p-6 text-center space-y-4"
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          <div className="flex items-center justify-center gap-2 text-xs text-muted uppercase tracking-wide">
            <TreePine className="w-3.5 h-3.5 text-accent" />
            Validated Random Forest model score
          </div>
          <div>
            <div className="text-4xl font-semibold tracking-tight">
              {(result.riskScore * 100).toFixed(1)}
            </div>
            <p className="text-sm text-muted mt-1">
              risk score / 100 · not a probability
            </p>
          </div>
          <div
            className={`text-sm font-medium uppercase tracking-wide ${RISK_COLORS[result.riskLevel]}`}
          >
            Risk classification: {result.riskLevel}
          </div>
          <div className="text-xs text-muted">
            Out-of-distribution status:{" "}
            <span className="font-mono">{result.oodStatus}</span>
          </div>
          <div className="pt-3 border-t border-surface-border/60 text-xs text-muted space-y-1">
            <p>
              Model class:{" "}
              <span className="font-mono">
                {result.predictedLabel === 0 ? "risk" : "good quality"}
              </span>
            </p>
            <p>
              Model artifact: <span className="font-mono">{result.modelVersion}</span>
            </p>
          </div>
          {result.featuresHeldAtMean.length > 0 && (
            <div className="flex items-start gap-2 text-left text-xs text-muted bg-warning/5 border border-warning/20 rounded-lg p-3">
              <AlertTriangle className="w-3.5 h-3.5 text-warning shrink-0 mt-0.5" />
              <span>
                {result.featuresHeldAtMean.length} of 18 model features aren&apos;t
                exposed as inputs above and are held at their fitted CSV mean instead of a
                guess. The displayed score is a triage signal, not a calibrated
                probability or laboratory measurement.
              </span>
            </div>
          )}
          {result.oodStatus !== "in-distribution" && (
            <div className="flex items-start gap-2 text-left text-xs text-warning bg-warning/5 border border-warning/20 rounded-lg p-3">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5" />
              <span>
                This input is {result.oodStatus.replaceAll("-", " ")} relative to the
                training data
                {result.oodFeatures.length > 0
                  ? ` (${result.oodFeatures.join(", ")})`
                  : ""}
                . The model score may be less reliable outside the training domain and
                should not replace laboratory testing.
              </span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function SliderInput({
  label,
  value,
  onChange,
  min,
  max,
  step,
  unit,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  min: number;
  max: number;
  step: number;
  unit?: string;
}) {
  const id = `slider-${label.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`;
  return (
    <div>
      <div className="flex items-center justify-between text-sm mb-2">
        <label htmlFor={id} className="text-muted">
          {label}
        </label>
        <span className="font-medium font-mono">
          {value}
          {unit ? ` ${unit}` : ""}
        </span>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={`${value}${unit ? ` ${unit}` : ""}`}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full accent-accent"
      />
    </div>
  );
}
