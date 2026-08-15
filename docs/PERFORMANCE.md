# Performance Notes

## Bundle size (measured, not estimated)

Verified by starting a real production build (`npm run build && npm start`)
and measuring the actual `<script>` tags served for each route. The current
build produced these uncompressed totals:

| Route          | Script tags | JavaScript loaded |
| -------------- | ----------: | ----------------: |
| `/` (Overview) |          14 |   1,048,005 bytes |
| `/about`       |          11 |     621,865 bytes |
| `/model`       |          11 |     624,718 bytes |
| `/regions`     |          13 |   1,005,965 bytes |
| `/methodology` |          11 |     621,865 bytes |

This confirms Next.js App Router's per-route code splitting is working as
intended here: Recharts is only shipped to visitors of the Overview and
Regions pages, not to every page in the app. The overview's Random Forest
estimator is also loaded through a client-side `dynamic()` boundary, so its
model artifact is not part of the initial HTML script list.

The route-specific totals include shared framework chunks and are measured
before network compression. Before lazy-loading, the largest generated
JavaScript chunk was 1,479,288 bytes and was present in the Overview
payload. After the change, the chunk containing `childrenLeft` is
1,426,213 bytes and is emitted as a deferred chunk; the initial `/` HTML
does not reference it. The source browser model artifact is 2,100,596 bytes
on disk and contains 300 serialized trees. It remains available for the
offline, browser-side inference design, but no longer blocks the first
render.

Next.js App Router route splitting is working: the overview and regions routes
load chart-specific chunks, while the content-only routes do not. The live
model estimator is intentionally kept on the overview page; its deferred
component uses `useMemo` to avoid repeating inference when unrelated component
state changes.

## Known gaps

- No formal Lighthouse/PageSpeed run - `@axe-core/cli` (which bundles a
  headless Chrome) could not be installed in the sandbox this was built
  in (network egress restricted to a domain allowlist that excludes
  `googlechromelabs.github.io`). Worth running `npx lighthouse` locally
  or via GitHub Actions with full network access.
- No image optimization audit - the app currently has no `<img>`/`next/image`
  usage at all (no photos/screenshots embedded yet), so this isn't
  applicable yet but will be once visuals are added (e.g., a map).
- Server-side dataset parsing (`services/waterQualityData.ts`) still reads and
  parses the CSV once per process cold start. The in-flight promise cache
  prevents duplicate work from concurrent callers in the same process, but it
  is not shared across multi-instance deployments. A build-time JSON precompute
  step or shared cache would be the next scale-oriented option.
