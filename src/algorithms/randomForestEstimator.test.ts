import { describe, expect, it } from "vitest";
import fixtures from "../../scripts/random_forest_fixtures.json";
import {
  getRandomForestArtifactMetadata,
  predictRandomForestFeatures,
} from "./randomForestEstimator";

type Fixture = {
  name: string;
  rawFeatures: number[];
  standardizedFeatures: number[];
  goodQualityScore: number;
  riskScore: number;
  predictedLabel: 0 | 1;
  oodStatus: "in-distribution" | "boundary" | "out-of-distribution";
};

describe("validated Random Forest cross-language inference", () => {
  it("uses the exported model metadata and selected validation threshold", () => {
    const metadata = getRandomForestArtifactMetadata();
    expect(metadata.modelVersion).toBe("random-forest-v1");
    expect(metadata.featureNames).toHaveLength(18);
    expect(metadata.riskThreshold).toBe(0.2);
    expect(metadata.thresholdValidation.threshold).toBe(metadata.riskThreshold);
    expect(metadata.validationProtocol).toContain("StratifiedGroupKFold");
  });

  it.each(fixtures as Fixture[])(
    "matches Python preprocessing, score, and prediction for $name",
    (fixture) => {
      const result = predictRandomForestFeatures(fixture.rawFeatures);

      expect(result.goodQualityScore).toBeCloseTo(fixture.goodQualityScore, 12);
      expect(result.riskScore).toBeCloseTo(fixture.riskScore, 12);
      expect(result.predictedLabel).toBe(fixture.predictedLabel);
      expect(result.oodStatus).toBe(fixture.oodStatus);
    }
  );

  it("flags extreme feature values as out of distribution", () => {
    const fixture = (fixtures as Fixture[]).find(
      (candidate) => candidate.name === "extreme-high"
    );
    expect(fixture).toBeDefined();
    expect(fixture?.oodStatus).toBe("out-of-distribution");
    expect(predictRandomForestFeatures(fixture!.rawFeatures).oodStatus).toBe(
      "out-of-distribution"
    );
  });

  it("rejects feature vectors with the wrong feature count", () => {
    expect(() => predictRandomForestFeatures([1, 2, 3])).toThrow(
      "Expected 18 model features"
    );
  });

  it.each([NaN, Infinity, -Infinity])(
    "rejects non-finite feature values (%s)",
    (invalidValue) => {
      const rawFeatures = Array.from({ length: 18 }, () => 0);
      rawFeatures[0] = invalidValue;

      expect(() => predictRandomForestFeatures(rawFeatures)).toThrow(
        "Model features must all be finite numbers"
      );
    }
  );

  it("uses the validated boundary rule consistently", () => {
    const metadata = getRandomForestArtifactMetadata();
    const fixture = (fixtures as Fixture[]).find(
      (candidate) => candidate.riskScore >= metadata.riskThreshold
    );
    expect(fixture).toBeDefined();
    expect(fixture!.predictedLabel).toBe(0);
  });
});
