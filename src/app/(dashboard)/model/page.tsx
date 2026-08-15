import { Header } from "@/components/dashboard/Header";
import { Card } from "@/components/ui/Card";
import { getRandomForestArtifactMetadata } from "@/algorithms/randomForestEstimator";
import { COMPARED_MODELS, QNN_CONFIG } from "@/config/model";
import { QuantumKernelDemo } from "@/components/dashboard/QuantumKernelDemo";
import Link from "next/link";

export const metadata = { title: "Model" };

export default function ModelPage() {
  const metadata = getRandomForestArtifactMetadata();
  const benchmark = metadata.benchmark;
  const thresholdValidation = metadata.thresholdValidation;

  return (
    <>
      <Header title="Model" />
      <main className="flex-1 p-6 space-y-6">
        <p className="text-sm text-muted max-w-2xl">
          The live estimator runs the validated Random Forest artifact in the browser. It
          returns a model score used for risk triage, not a calibrated probability. The
          classification rule and out-of-distribution status are reported separately.
        </p>

        <div className="rounded-lg bg-accent-soft border border-accent/30 px-4 py-3 text-sm text-accent max-w-2xl">
          The{" "}
          <Link href="/" className="underline">
            Live Water Risk Estimator
          </Link>{" "}
          uses model artifact <span className="font-mono">{metadata.modelVersion}</span>.
          A risk score of{" "}
          <strong>{(metadata.riskThreshold * 100).toFixed(0)} or higher</strong> is
          classified as risk using the threshold selected during validation.
        </div>

        <Card title="Validated production model" subtitle={metadata.modelVersion}>
          <p className="text-sm text-muted leading-relaxed mb-4">
            The displayed risk score is the forest&apos;s aggregated class score for the
            risk class. It has not been calibrated, so it must not be read as the
            likelihood that a water source is unsafe.
          </p>
          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-3">
            <MetricRow
              label="Balanced accuracy"
              value={formatPercent(benchmark.balancedAccuracy)}
            />
            <MetricRow
              label="Risk-class recall"
              value={formatPercent(benchmark.recallRisk)}
            />
            <MetricRow
              label="Risk-class precision"
              value={formatPercent(benchmark.precisionRisk)}
            />
            <MetricRow label="Risk-class F1" value={benchmark.f1Risk.toFixed(3)} />
            <MetricRow label="PR-AUC" value={benchmark.prAuc.toFixed(3)} />
            <MetricRow label="False negatives" value={String(benchmark.falseNegatives)} />
          </dl>
          <p className="text-xs text-muted mt-4">
            Protocol: {metadata.validationProtocol}. These are validation metrics, not
            prediction confidence.
          </p>
        </Card>

        <Card title="Decision and domain checks">
          <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-8 gap-y-3">
            <MetricRow
              label="Risk-score threshold"
              value={`${(metadata.riskThreshold * 100).toFixed(0)} / 100`}
            />
            <MetricRow
              label="Threshold risk recall"
              value={formatPercent(thresholdValidation.recallRisk)}
            />
            <MetricRow
              label="Threshold specificity"
              value={formatPercent(thresholdValidation.specificity)}
            />
            <MetricRow
              label="Threshold false negatives"
              value={String(thresholdValidation.falseNegatives)}
            />
            <MetricRow
              label="OOD boundary tolerance"
              value={metadata.oodBoundaryTolerance.toFixed(2)}
            />
            <MetricRow
              label="Input features"
              value={String(metadata.featureNames.length)}
            />
          </dl>
          <p className="text-sm text-muted leading-relaxed mt-4">
            A risk classification is separate from the numeric model score. The
            out-of-distribution status indicates whether inputs fall outside the training
            domain; it does not increase or decrease the score. Laboratory testing remains
            necessary for decisions about water safety.
          </p>
        </Card>

        <Card
          title="Historical quantum comparison"
          subtitle="Original notebook outputs and configurations — not the live inference path"
        >
          <p className="text-sm text-muted leading-relaxed mb-5">
            These quantum comparison metrics come from the original notebook&apos;s simple
            140-train / 60-test split. They are historical context, not the current
            leakage-safe grouped validation used to select the production model. In
            particular, QSVC is <strong>78.6%</strong> in the current grouped validation
            benchmark, while the original notebook run reports <strong>83.33%</strong> on
            its simple split. The live estimator remains the validated Random Forest
            above.
          </p>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[34rem] text-sm">
              <caption className="sr-only">
                Historical comparison metrics for the baseline, classical SVM, quantum
                SVC, and quantum neural network
              </caption>
              <thead>
                <tr className="border-b border-surface-border text-left text-xs uppercase tracking-wide text-muted">
                  <th scope="col" className="pb-2 pr-4 font-medium">
                    Model
                  </th>
                  <th scope="col" className="pb-2 px-4 font-medium">
                    Accuracy
                  </th>
                  <th scope="col" className="pb-2 px-4 font-medium">
                    F1
                  </th>
                  <th scope="col" className="pb-2 pl-4 font-medium">
                    AUROC
                  </th>
                </tr>
              </thead>
              <tbody>
                {COMPARED_MODELS.map((model) => (
                  <tr key={model.id} className="border-b border-surface-border/60">
                    <th scope="row" className="py-3 pr-4 text-left font-medium">
                      <span className="block">{model.name}</span>
                      <span className="mt-0.5 block max-w-sm text-xs font-normal text-muted">
                        {model.description}
                      </span>
                    </th>
                    <td className="px-4 py-3 font-mono">
                      {formatOptionalPercent(model.accuracy)}
                      {model.accuracyStd !== undefined && (
                        <span className="block text-xs font-sans text-muted">
                          ± {formatPercent(model.accuracyStd)}
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3 font-mono">
                      {formatOptionalPercent(model.f1)}
                    </td>
                    <td className="pl-4 py-3 font-mono">
                      {formatOptionalPercent(model.auroc)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 space-y-2">
            {COMPARED_MODELS.map(
              (model) =>
                model.metricsNote && (
                  <p key={model.id} className="text-xs leading-relaxed text-muted">
                    <strong>{model.name}:</strong> {model.metricsNote}
                  </p>
                )
            )}
          </div>

          <div className="mt-6 border-t border-surface-border/60 pt-5">
            <h3 className="text-sm font-semibold">Historical QNN configuration</h3>
            <dl className="mt-3 grid grid-cols-1 gap-x-8 gap-y-2 text-sm sm:grid-cols-2">
              <MetricRow label="Qubits" value={String(QNN_CONFIG.qubits)} />
              <MetricRow
                label="Variational layers"
                value={String(QNN_CONFIG.variationalLayers)}
              />
              <MetricRow label="Epochs" value={String(QNN_CONFIG.epochs)} />
              <MetricRow
                label="Initial learning rate"
                value={String(QNN_CONFIG.initialLearningRate)}
              />
              <MetricRow label="Learning-rate schedule" value={QNN_CONFIG.lrSchedule} />
              <MetricRow label="Optimizer" value={QNN_CONFIG.optimizer} />
              <MetricRow label="Embedding" value={QNN_CONFIG.embedding} />
              <MetricRow
                label="Entanglement strategy"
                value={QNN_CONFIG.entanglementStrategy}
              />
              <MetricRow label="Framework" value={QNN_CONFIG.framework} />
              <MetricRow
                label="PCA components"
                value={String(QNN_CONFIG.pcaComponents)}
              />
              <MetricRow label="Batch size" value={String(QNN_CONFIG.batchSize)} />
            </dl>
          </div>
        </Card>

        <Card
          title="Quantum kernel demonstration"
          subtitle="Educational statevector calculation using the RY feature map"
        >
          <QuantumKernelDemo />
        </Card>
      </main>
    </>
  );
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between text-sm py-2 border-b border-surface-border/60">
      <dt className="text-muted">{label}</dt>
      <dd className="font-mono font-medium">{value}</dd>
    </div>
  );
}

function formatPercent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function formatOptionalPercent(value: number | null | undefined) {
  return value === null || value === undefined ? "Not reported" : formatPercent(value);
}
