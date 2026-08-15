# QleanFlow Water Risk

QleanFlow Water Risk is a focused dashboard for exploring water-contamination
risk indicators in Ghanaian communities affected by small-scale mining.

The application combines a transparent data pipeline with an interactive
browser-side Random Forest estimator. It is designed as a research and portfolio
project: the results help explain which indicators are associated with higher
risk, but they do not replace laboratory testing or field assessment.

## Highlights

- Regional overview of contamination indicators
- Community and water-source summaries
- Contamination-type and regional comparison charts
- Interactive Random Forest risk-score estimator running in the browser
- Validated model metrics and decision-threshold view
- Responsive layout for desktop and mobile screens
- Automated linting, type checking, tests, and production builds

## Data and model scope

The dashboard uses the checked-in
`data/ghana_water_quality_data.csv` file with 500 labeled rows covering 16
regions and 18 model features. The repository does not contain a verifiable
external collection record for the CSV. An audit found 268 distinct community
names; 133 names repeat across 365 rows, and 72 repeated communities contain
both target labels. The dataset is therefore treated as an assembled
proof-of-concept fixture, not as verified field data. Repeated community names
are treated as dependent observations. Run `python scripts/audit_dataset.py`
before retraining to verify the schema, ranges, categories, duplicate counts,
and validation assumptions.

The live estimator is the exported `random-forest-v1` artifact. It runs
client-side on each input change using the same tree parameters,
preprocessing, and decision threshold validated by the offline pipeline.
Its `riskScore` is an aggregated model score, not a calibrated probability.
The UI reports the numeric score, the risk classification derived from the
validated threshold, and the separate out-of-distribution status.

The checked-in model comparison reports the leakage-safe grouped benchmark:

| Reference      |     Accuracy | Notes                                  |
| -------------- | -----------: | -------------------------------------- |
| Majority class |        74.6% | 373 of 500 labeled rows                |
| Random forest  |        89.4% | Stratified-group out-of-fold benchmark |
| QSVC           |        78.6% | Stratified-group out-of-fold benchmark |
| QNN            | Not captured | Historical reference only              |

These figures are intended for transparent comparison. They should not be
interpreted as a calibrated prediction probability or as evidence of causal
impact. The live score is a triage signal and does not replace laboratory
testing.

## Technology

- Next.js and React
- TypeScript
- Tailwind CSS
- Recharts
- Vitest and Testing Library
- Python, pandas, NumPy, and scikit-learn for offline model preparation

## Getting started

### Requirements

- Node.js 20 or newer
- npm
- Python 3.10 or newer for model retraining only

### Install and run

```bash
npm install
npm run dev
```

Open the local development URL shown by Next.js.

### Quality checks

```bash
npm run lint
npx tsc --noEmit
npm run test
npm run build
```

### Recreate the model benchmark and export

```bash
pip install -r scripts/requirements.txt
python scripts/benchmark_models.py
python scripts/export_random_forest.py
```

The benchmark script compares the majority baseline, logistic regression,
linear SVM, random forest, gradient boosting, RBF SVM, and QSVC. The measured
winner is random forest; the browser implementation uses its validated
artifact. The historical QSVC scripts and notebook remain available for
comparison and are not the live inference path.

## Project structure

```text
data/                 Checked-in water-quality CSV
docs/                 Model and performance notes
notebooks/            Reproducible exploration notebook
scripts/              Offline model preparation
src/algorithms/       Random Forest inference and historical QSVC utilities
src/components/       Dashboard and shared UI components
src/services/         CSV loading and aggregations
src/app/              Application routes and layouts
```

## Responsible use

QleanFlow Water Risk is an exploratory software project. It must not be used
as the sole basis for public-health decisions, environmental enforcement,
medical advice, or infrastructure investment. Field sampling, laboratory
analysis, local expertise, and appropriate validation are required before any
real-world action.

## License

MIT
