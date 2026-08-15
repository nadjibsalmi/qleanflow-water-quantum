"use client";

import { useMemo, useState } from "react";
import { quantumKernel } from "@/algorithms/quantumSimulator";

const DEFAULT_VECTOR = "0, 0, 0, 0";

type ParsedVector = {
  values: number[] | null;
  error: string | null;
};

export function QuantumKernelDemo() {
  const [vectorA, setVectorA] = useState(DEFAULT_VECTOR);
  const [vectorB, setVectorB] = useState(DEFAULT_VECTOR);

  const calculation = useMemo(() => {
    const parsedA = parseVector(vectorA);
    const parsedB = parseVector(vectorB);

    if (parsedA.error || parsedB.error || !parsedA.values || !parsedB.values) {
      return {
        fidelity: null,
        error: parsedA.error ?? parsedB.error,
      };
    }

    return {
      fidelity: quantumKernel(parsedA.values, parsedB.values),
      error: null,
    };
  }, [vectorA, vectorB]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <AngleVectorInput
          id="quantum-vector-a"
          label="Vector A"
          value={vectorA}
          onChange={setVectorA}
        />
        <AngleVectorInput
          id="quantum-vector-b"
          label="Vector B"
          value={vectorB}
          onChange={setVectorB}
        />
      </div>

      <div className="rounded-lg border border-accent/30 bg-accent-soft px-4 py-3">
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <span className="text-sm text-muted">Kernel fidelity K(A, B)</span>
          <strong className="font-mono text-xl text-accent">
            {calculation.fidelity === null
              ? "—"
              : `${(calculation.fidelity * 100).toFixed(2)}%`}
          </strong>
        </div>
        {calculation.error && (
          <p className="mt-2 text-xs text-danger" role="alert">
            {calculation.error}
          </p>
        )}
      </div>

      <p className="text-xs leading-relaxed text-muted">
        Enter four rotation angles in radians, separated by commas. This is a pedagogical
        statevector simulation of the separable RY feature map, not the live production
        model. Because this feature map has no entangling gate, it does not demonstrate an
        entanglement-based quantum advantage.
      </p>
    </div>
  );
}

function AngleVectorInput({
  id,
  label,
  value,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <label htmlFor={id} className="space-y-1.5">
      <span className="block text-sm font-medium">{label}</span>
      <span className="block text-xs text-muted">Four angles in radians</span>
      <input
        id={id}
        type="text"
        inputMode="decimal"
        value={value}
        onChange={(event) => onChange(event.target.value)}
        className="w-full rounded-md border border-surface-border bg-background px-3 py-2 font-mono text-sm outline-none transition focus:border-accent focus:ring-2 focus:ring-accent/20"
        aria-describedby={`${id}-hint`}
      />
      <span id={`${id}-hint`} className="sr-only">
        Enter exactly four comma-separated numeric angles.
      </span>
    </label>
  );
}

function parseVector(input: string): ParsedVector {
  const values = input
    .split(",")
    .map((value) => value.trim())
    .filter(Boolean)
    .map(Number);

  if (values.length !== 4) {
    return {
      values: null,
      error: "Each vector must contain exactly four comma-separated angles.",
    };
  }

  if (values.some((value) => !Number.isFinite(value))) {
    return {
      values: null,
      error: "Each angle must be a finite number.",
    };
  }

  return { values, error: null };
}
