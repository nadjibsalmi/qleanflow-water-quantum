# Model configuration

This document records the model configuration exposed by the dashboard. The
values are historical training configuration from the original hackathon
notebook; they are not a claim that the QNN is retrained when this Next.js app
runs.

## Quantum neural network

The QNN configuration in `src/config/model.ts` is:

- 4 qubits
- 3 variational layers
- 100 epochs
- Adam optimizer
- Initial learning rate 0.05 with cosine annealing
- AngleEmbedding for input features
- StronglyEntanglingLayers for the variational circuit
- 4 PCA components
- Batch size 32
- PennyLane framework

The original saved output did not include a final held-out QNN accuracy, so
the dashboard intentionally displays that metric as unavailable.

## Compared models

The candidate models are compared with the same leakage-safe
`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` protocol.
All rows from a community remain in one fold, and each fold fits its own
category encoders, scaler, PCA, and angle scaler. Reproduce the comparison
with:

```bash
python scripts/benchmark_models.py
```

The current out-of-fold comparison is:

| Model               |  Accuracy | Balanced accuracy |   F1 risk |   ROC-AUC |    PR-AUC |    FN |       MCC |
| ------------------- | --------: | ----------------: | --------: | --------: | --------: | ----: | --------: |
| Majority baseline   |     74.6% |             50.0% |     85.5% |     50.0% |     74.6% |     0 |     0.000 |
| Logistic regression |     80.0% |             67.6% |     87.4% |     80.6% |     91.4% |    27 |     0.417 |
| Linear SVM          |     81.0% |             68.6% |     88.1% |     81.0% |     91.7% |    23 |     0.446 |
| Random forest       | **89.4%** |         **80.7%** | **93.3%** | **87.6%** |     92.0% | **6** | **0.708** |
| Gradient boosting   |     88.2% |             79.9% |     92.4% |     86.7% | **92.9%** |    12 |     0.672 |
| RBF SVM             |     80.0% |             64.3% |     87.8% |     80.8% |     91.4% |    14 |     0.397 |
| QSVC                |     78.6% |             59.2% |     87.3% |     74.2% |     87.4% |     5 |     0.336 |

Random forest is selected for the validated production model because it
dominates on the primary discrimination and safety metrics. This is a
measured selection, not a preference for classical or quantum methods. The
browser export is updated in the model-artifact and inference checkpoints.

The live estimator uses the exported `random-forest-v1` artifact. Its
`riskScore` is an aggregated forest score, not a calibrated probability. The
validated decision threshold is `0.2`; inputs are also checked against the
training domain and reported separately as in-distribution, boundary, or
out-of-distribution.
