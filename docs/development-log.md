# Development log

## 2026-12-06 — Clearer technical-practice naming

- Renamed the project to **PINN & Neural Operator Demo** to communicate its hands-on learning/practice scope.
- Updated the bilingual introduction, package metadata, repository description, publishing defaults and figure headings.
- Kept the internal Python import name `opentwin` so existing commands and checkpoints remain compatible.
- Re-rendered presentation figures from the existing measured results; no retraining or metric changes were needed.
- All 22 existing tests passed after the naming update.


## 2026-12-06 — Measurement planning and inverse identifiability

- Added automatic-differentiation and independent numerical parameter sensitivities.
- Added deterministic greedy log-determinant sensor selection and unregularized identifiability diagnostics.
- Added a standalone measurement-planning CLI and connected selected layouts to the per-case inverse PINN.
- Ran 216 noisy numerical inverse fits across three physical cases, plus three PINN integration fits.
- Published actual results, raw arrays, selected observations, fitted case weights and a comparison figure.
- Added five scientific tests; all 22 repository tests passed locally.
- Corrected the repository-local author identity for today's new commits so GitHub attribution matches the authenticated repository owner. Previously published history was not rewritten.

The numerical inverse study showed lower parameter RMSE at the same measurement budget; the single-seed PINN comparison did not improve every metric. See the [measured report](../results/sensor-design.md) for both findings and the [method documentation](sensor-design.md) for reproducible commands.
