import artifactJson from "../../scripts/random_forest_artifact.json";

type TreeArtifact = {
  childrenLeft: number[];
  childrenRight: number[];
  feature: number[];
  threshold: number[];
  value: number[][];
};

type RandomForestArtifact = {
  modelVersion: string;
  model: {
    classes: number[];
    features: number;
    trees: TreeArtifact[];
  };
  features: {
    names: string[];
    categoryMaps: Record<string, Record<string, number>>;
  };
  preprocessing: {
    standardScaler: {
      mean: number[];
      scale: number[];
    };
    featureDefaults: number[];
    trainingDomain: {
      standardizedMin: number[];
      standardizedMax: number[];
    };
  };
  decision: {
    riskThreshold: number;
  };
  source: {
    validationProtocol: string;
  };
  metrics: {
    benchmark: {
      accuracy: number;
      balancedAccuracy: number;
      precisionRisk: number;
      recallRisk: number;
      f1Risk: number;
      prAuc: number;
      falseNegatives: number;
    };
    thresholdValidation: {
      threshold: number;
      specificity: number;
      recallRisk: number;
      falseNegatives: number;
    };
  };
};

const ARTIFACT = artifactJson as RandomForestArtifact;

export type RandomForestInput = {
  distanceToRiverKm: number;
  isMiningZone: boolean;
  contaminationLevel: number;
  waterAccessScore: number;
  avgHouseholdIncomeGHS: number;
  educationYears: number;
};

export type RandomForestRiskLevel = "low" | "moderate" | "high" | "critical";

export type RandomForestResult = {
  goodQualityScore: number;
  riskScore: number;
  predictedLabel: 0 | 1;
  riskLevel: RandomForestRiskLevel;
  modelVersion: string;
  featuresHeldAtMean: string[];
  oodStatus: OodStatus;
  oodDistance: number;
  oodFeatures: string[];
};

export type OodStatus = "in-distribution" | "boundary" | "out-of-distribution";

const OOD_BOUNDARY_TOLERANCE = 0.05;

function standardize(features: number[]): number[] {
  const { mean, scale } = ARTIFACT.preprocessing.standardScaler;
  return features.map((value, index) => (value - mean[index]) / scale[index]);
}

function predictTree(tree: TreeArtifact, features: number[]): number {
  let node = 0;
  while (tree.childrenLeft[node] !== -1) {
    const featureIndex = tree.feature[node];
    node =
      features[featureIndex] <= tree.threshold[node]
        ? tree.childrenLeft[node]
        : tree.childrenRight[node];
  }

  const classCounts = tree.value[node];
  const total = classCounts.reduce((sum, count) => sum + count, 0);
  return classCounts[ARTIFACT.model.classes.indexOf(1)] / total;
}

function classify(riskScore: number): {
  predictedLabel: 0 | 1;
  riskLevel: RandomForestRiskLevel;
} {
  const riskLevel: RandomForestRiskLevel =
    riskScore >= 0.7
      ? "critical"
      : riskScore >= 0.4
        ? "high"
        : riskScore >= 0.2
          ? "moderate"
          : "low";
  const predictedLabel: 0 | 1 = riskScore >= ARTIFACT.decision.riskThreshold ? 0 : 1;
  return { predictedLabel, riskLevel };
}

function assessOutOfDistribution(rawFeatures: number[]): {
  status: OodStatus;
  distance: number;
  features: string[];
} {
  const standardized = standardize(rawFeatures);
  const domain = ARTIFACT.preprocessing.trainingDomain;
  const excesses = standardized.map((value, index) => {
    const below = domain.standardizedMin[index] - value;
    const above = value - domain.standardizedMax[index];
    return Math.max(0, below, above);
  });
  const outOfDomain = excesses
    .map((excess, index) => ({ excess, index }))
    .filter(({ excess }) => excess > 0);
  const distance = outOfDomain.reduce(
    (maximum, { excess }) => Math.max(maximum, excess),
    0
  );
  const status: OodStatus =
    distance > OOD_BOUNDARY_TOLERANCE
      ? "out-of-distribution"
      : distance > 0
        ? "boundary"
        : "in-distribution";

  return {
    status,
    distance,
    features: outOfDomain.map(({ index }) => ARTIFACT.features.names[index]),
  };
}

export function predictRandomForestFeatures(rawFeatures: number[]): {
  goodQualityScore: number;
  riskScore: number;
  predictedLabel: 0 | 1;
  oodStatus: OodStatus;
  oodDistance: number;
  oodFeatures: string[];
} {
  if (rawFeatures.length !== ARTIFACT.model.features) {
    throw new Error(
      `Expected ${ARTIFACT.model.features} model features, received ${rawFeatures.length}.`
    );
  }
  if (!rawFeatures.every(Number.isFinite)) {
    throw new Error("Model features must all be finite numbers.");
  }

  const features = standardize(rawFeatures);
  const goodQualityScore =
    ARTIFACT.model.trees.reduce((sum, tree) => sum + predictTree(tree, features), 0) /
    ARTIFACT.model.trees.length;
  const riskScore = 1 - goodQualityScore;
  const { predictedLabel } = classify(riskScore);
  const ood = assessOutOfDistribution(rawFeatures);
  return {
    goodQualityScore,
    riskScore,
    predictedLabel,
    oodStatus: ood.status,
    oodDistance: ood.distance,
    oodFeatures: ood.features,
  };
}

export function estimateRandomForestRisk(input: RandomForestInput): RandomForestResult {
  const vector = [...ARTIFACT.preprocessing.featureDefaults];
  const heldAtMean = [...ARTIFACT.features.names];
  const userProvided: Record<string, number> = {
    "Distance to Nearest River (km)": input.distanceToRiverKm,
    "Is Mining Zone": input.isMiningZone ? 1 : 0,
    "Contamination Level": input.contaminationLevel,
    "Water Access Score": input.waterAccessScore,
    "Average Household Income (GHS)": input.avgHouseholdIncomeGHS,
    "Education Level (Avg Years)": input.educationYears,
  };

  for (const [name, value] of Object.entries(userProvided)) {
    const index = ARTIFACT.features.names.indexOf(name);
    if (index === -1) {
      throw new Error(`Feature "${name}" is not present in the model artifact.`);
    }
    vector[index] = value;
    heldAtMean.splice(heldAtMean.indexOf(name), 1);
  }

  const prediction = predictRandomForestFeatures(vector);
  const { predictedLabel, riskLevel } = classify(prediction.riskScore);

  return {
    ...prediction,
    predictedLabel,
    riskLevel,
    modelVersion: ARTIFACT.modelVersion,
    featuresHeldAtMean: heldAtMean,
  };
}

export function getRandomForestArtifactMetadata() {
  return {
    modelVersion: ARTIFACT.modelVersion,
    featureNames: ARTIFACT.features.names,
    riskThreshold: ARTIFACT.decision.riskThreshold,
    oodBoundaryTolerance: OOD_BOUNDARY_TOLERANCE,
    validationProtocol: ARTIFACT.source.validationProtocol,
    benchmark: ARTIFACT.metrics.benchmark,
    thresholdValidation: ARTIFACT.metrics.thresholdValidation,
  };
}
