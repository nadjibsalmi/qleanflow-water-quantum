# Changelog

All notable changes to this project are documented here.

## Unreleased

### Changed

- Trimmed historical audit-trail comments to their current technical rationale.
- Removed unused create-next-app SVG boilerplate assets from `public`.
- Added basic security response headers for content type sniffing, referrer policy,
  and framing protection.
- Added shared SEO metadata, Open Graph and Twitter tags, plus sitemap and robots routes.
- Deferred loading of the Random Forest estimator and its model artifact until the
  browser-side component mounts, so the initial Overview render no longer downloads the
  artifact chunk.
- Made the historical quantum comparison metrics and QNN configuration visible on the
  Model page, while clearly distinguishing the original notebook QSVC result from the
  current grouped validation benchmark.
- Added an educational browser-side quantum-kernel fidelity demonstration with an explicit
  notice that the separable RY feature map does not demonstrate entanglement-based quantum
  advantage.

## 0.1.0

### Added

- Dashboard views for overview, regions, model comparison, methodology, and
  project scope.
- CSV-backed data access with regional, contamination, and water-source
  aggregations.
- Browser-side QSVC estimator using a TypeScript statevector kernel.
- Offline Python script for reproducing the fitted model export.
- Majority-class reference and stratified five-fold SVM comparison.
- Responsive navigation, loading, error, and not-found states.
- Accessible charts, labeled controls, reduced-motion support, and keyboard
  interaction for the mobile drawer.
- Automated unit, component, lint, type-check, and production-build checks.

### Documentation

- Documented the CSV's unverified provenance and repeated community-name rows.
- Documented the separable `RY` feature map and its mathematical limitation.
- Documented the distinction between the live browser estimator and historical
  comparison metrics.

## Current limitations

- The bundled CSV is an assembled proof-of-concept fixture, not verified field
  data.
- The live quantum kernel is simulated classically and uses no quantum
  hardware.
- The QNN comparison does not have a captured final accuracy.
- The estimator is exploratory and must not replace laboratory testing or
  field assessment.
