# Final evaluation validation

## Boundary audit

The archived uniform, surface-aligned plane run with 1,000 original placements had
100% coverage across 10,000 reference samples and a normalized area-weighted
closest-point RMS of **0.019530623701535726**. The focused replay reproduced the
coverage, RMS, request hash and reference-point hash. Its normal-displacement RMS
was zero. The tangential and boundary-associated RMS both equalled the legacy RMS.
Exactly 2,470 of the 16,384 footprint samples hit a boundary, accounting for
**100% of the squared distance**. Coverage samples the finite reference surface.
Deviation samples the footprints, including portions that extend outside the surface.

Controlled tests used 4,096 uniform-area footprint samples per case at resolution
64. Every RMS below is divided by the mesh diagonal.

| Case | Closest-point RMS | Normal RMS | Tangential RMS | Boundary sample fraction | Boundary share of squared distance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plane, interior | 0 | 0 | 0 | 0% | undefined |
| Plane, intersects edge | 0.001649 | 0 | 0.001649 | 3.54% | 100% |
| Plane, large overspill | 0.066066 | 0 | 0.066066 | 41.21% | 100% |
| Open cylinder, midwall | 0.010752 | 0.010751 | 0.000166 | 0% | 0% |
| Open cylinder, overspills end | 0.037909 | 0.010751 | 0.036353 | 40.77% | 94.87% |

Let `x` be a sampled tangent-footprint point, `q` its nearest point on the
triangulation, `n` the unit face normal of the triangle selected by the locator,
and `r = x − q`. The legacy distance is `d = ‖r‖₂`. The new diagnostics are
`dₙ = |r · n|` and `dₜ = ‖r − (r · n)n‖₂`. Up to floating-point precision,
`d² = dₙ² + dₜ²`. A point is boundary-associated when `q` lies within `10⁻¹⁰ D`
of an edge with one incident triangle or one of that edge's endpoints. Use
`d_b = d` for those samples and zero elsewhere. The unconditional boundary RMS
is `√(Σw d_b² / Σw)` and the boundary share of squared distance is
`Σw d_b² / Σw d²`, undefined for zero total squared distance. Also report the
boundary sample count and weighted fraction. Weights are either equal per
footprint sample or proportional to `su sv` with a fixed sample count per
Gaussian. Overlapping footprints are counted per primitive, as in the legacy metric.

The face normal is piecewise constant. At a crease, vertex or tied projection on
a fold, the normal and tangential split can depend on the triangle selected by
the locator. Boundary attribution is topological and includes any nearest open
edge, including holes. On a general mesh, that portion of the distance can
include both normal displacement and overspill. Internal triangulation edges
can contribute to the tangential residual. The planar tests also check the
locator against analytic clipping to the square. The cylinder demonstrates
the mixed case of intrinsic curved-surface departure and axial overhang.

[Controlled results](../results/final-validation/boundary/results.json) · [Plane replay](../results/final-validation/plane-audit/results.json)

## Curvature strata

`--curvature-quantiles 4` uses empirical inverse-CDF cuts of `D max(|κ₁|, |κ₂|)`
from the shared, independent evaluation sample on each mesh. Lower bounds are
inclusive, upper bounds exclusive. Repeated cuts and cuts at the minimum are
removed so equal values stay together. Constant or numerically flat values
(relative `10⁻⁸`, absolute `10⁻¹⁰` range tolerance) produce one finite bin.
Unreliable values have their own bin. The result records requested bin count,
realized boundaries, denominators and coverage counts. Percentile groups are
mesh-relative. On a near-constant curvature surface like the sampled sphere,
the small differences used for ranking can reflect fitting or discretization.

`--gaussian-curvature-sign` reports where `K* = (Dκ₁)(Dκ₂)` is below `−ε`,
within `±ε`, above `ε`, or unavailable. The default `ε` is `10⁻⁶` in these
dimensionless units. Reversing both principal-curvature signs leaves `K*`
unchanged. Near zero, the estimated sign is sensitive to discretization and
the chosen cut-off. These are estimates from the prepared mesh.

For the 48-placement torus subdivision case at seed 5115 and tolerance `0.005 D`,
the realized cuts were 10.59218, 10.68459 and 10.80092. The fixed magnitude
edges would put all 3,000 reliable samples in the upper bin. Quantile
denominators were 749, 750, 750 and 751, with coverage of 86.78%, 88.00%,
88.13% and 85.49%. The sign split gave 79.66% on 1,160 negative-curvature
samples and 91.79% on 1,840 positive-curvature samples. This is an observation
from one design and seed. Different placement distributions can change the gap.

[Fixed-design seed 5115](../results/final-validation/repeatability/seed-5115/results.json) · [Sign figure](../results/final-validation/strata-figures/synthetic-coverage-by-curvature-sign.pdf)

## Isolated subdivision

The four sites are the sphere equator, cylinder midwall, and the outer and inner
torus rims. Each nominal analytic anchor is snapped to the actual triangulation
and stored with its cell ID and barycentric coordinates. Let `(u,v,z)` be the
coordinates of a reference point in the original placement frame and
`ρ² = (u/su)² + (v/sv)²`. The requested reference region consists of points
on the original mesh component with `ρ ≤ k`, `|z| ≤ k max(su,sv)` and an
interpolated reference normal within 60° of the original oriented normal.
The height and normal criteria limit inclusion of remote or opposite-facing
surface branches. Region membership depends on the chosen height and
orientation cutoffs in the original placement frame.

Draw area-uniform reference points by sampling triangles with area probability,
then rejecting points outside the region. Triangle bounding boxes prefilter
the proposal conservatively. Both strategies and all subdivision caps share
these points for each site and size. Report full-region coverage and coverage
of the subset `ρ ≤ 1`, along with the exact original centre's classification.
A blank area in a tangent-plane view can correspond to points outside the
defined reference region. Orange dots specifically show sampled uncovered
surface. Contours show projected tangent ellipses and the original support.

The design varies requested sigma at `0.03 D` and `0.065 D`, construction
tolerance at `0.002 D` and `0.008 D`, child caps of 4 and 16, and depths of
1 and 4. Ordinary adaptation has one measurement per site, size and tolerance
because it has a single primitive. Each row reports the actual
primitive count, constructor wall time, projection attempt and failure counts,
the production budget-limitation flag and the legacy closest-point deviation
plus diagnostics. The independent deviation pass draws 128 samples per final
Gaussian and evaluates every final primitive. Construction timing excludes
sampling, metrics and report export. Timing for one placement is sensitive to
system noise. The production flag reports a combined budget limit. Either
or both caps can bind.

The focused run produced **80 comparisons**, with 57 subdivision rows flagged
as budget-limited and zero failed projection calls at the selected sites.
At size `0.065 D` and tolerance `0.002 D`, the 16-child, depth-4 subdivision
improved requested-region coverage from 1.54% to 19.13% on the sphere, 17.50%
to 92.83% on the cylinder, 2.00% to 17.79% on the torus outer rim and 0.96%
to 18.46% on its inner rim. Remaining orange samples expose gaps between
children, particularly on the sphere and torus. The measurements apply to
isolated placements at these four selected sites. Recovery in dense overlapping
strokes depends on the placement pattern and mesh.

[Local results CSV](../results/final-validation/local/summary.csv) · [Footprint preservation](../results/final-validation/local/figures/local-footprint-preservation.pdf) · [Footprint gaps](../results/final-validation/local/figures/local-footprint-gaps.pdf)

## Reproducibility and scope

The complete regression suite passed **301 tests** with `uv run python -m pytest`.
The focused validation includes five boundary cases, four archived spot checks,
80 isolated comparisons, 40 seed-specific runs and 64 production-renderer
silhouette views.

- The candidate BVH projects node bounds onto the Gaussian's two tangent axes,
  giving a conservative lower bound on elliptical radius for every sample in
  a node. A midpoint and half-width could round inward on meshes with large
  coordinate offsets, causing the old BVH to miss samples on the support
  boundary. The evaluation now projects directly from stored node endpoints.
  The exact cumulative coverage tests use the same primitive for ellipse,
  plane distance and normal agreement. Tests compare the BVH with exhaustive
  enumeration for rotated anisotropic footprints, including distant normal
  offsets and points at the support boundary.
- Placement and coverage samples have separate deterministic RNG streams.
  Footprint sampling has a third stream and uses the square root of a uniform
  radial draw for area uniformity. The tests cover area probabilities,
  curvature bias, identical ellipse parameterizations and weighted closest-point
  summaries. Orientation-invariant normal agreement uses the absolute dot
  product. Closest-point diagnostics use prepared closest-face normals.
- Matched-final selection keeps whole placement groups and uses the nearest
  nonempty prefix, preferring fewer primitives on ties. Compare realized
  counts and signed target error. Native project comparisons preserve original
  brush requests and stroke order, so prefixes can select different parts of
  a painting. The focused native config evaluates the saved representation
  and rebuilds all original requests at one explicit tolerance for the
  adaptive strategies. Per-request child and depth limits are retained.
- Outputs record Git HEAD and a dirty flag based on tracked changes and
  nonignored untracked files. The flag is sampled before the run creates its
  output directory. Dirty-run provenance requires the corresponding source
  edits for exact reconstruction. New configurations save same-drive inputs
  relative to their configuration directory. Older configs use their original
  path semantics. Inputs can be supplied with the replay overrides below.

Five seeds (5115–5119) repeat eight fixed configurations with 48 uniform
placements and 3,000 evaluation samples per mesh. For example, sphere
subdivision coverage was **87.02% ± 6.44 percentage points** and torus
subdivision coverage was **84.82% ± 5.71 points**. The JSON contains
individual observations, means and sample standard deviations for each fixed
configuration. The CSV contains the individual observations. This design
varies placement, evaluation and footprint streams together.

The production OpenGL run measured eight 384×384 views per configuration on
an NVIDIA GeForce RTX 4060 Ti. At 100 uniform placement requests, subdivision
mean IoU was **0.9851** on the sphere and **0.9738** on the torus. Each strategy
has its own realized final Gaussian count, shown in the figure. IoU is
thresholded image-plane occupancy at alpha 0.05. It is sensitive to framing
and opacity and cannot certify depth accuracy. Offscreen captures and mask
overlays were generated. Physical desktop interaction still requires a manual check.

[Repeatability results](../results/final-validation/repeatability/results.json) · [Per-seed CSV](../results/final-validation/repeatability/measurements.csv) · [Silhouette results](../results/final-validation/silhouette/results.json) · [Silhouette figure](../results/final-validation/silhouette-figures/synthetic-silhouette-by-strategy.pdf)

The audit found fixed-bin saturation, gaps in provenance and plotting, and an
inward rounding case in the BVH at extreme coordinate offsets. The procedural
meshes use diagonal-normalized coordinates. The plane replay reproduced the
archived observations. The focused curved-mesh audit also reproduced coverage,
area-weighted RMS, and both hashes for the 100-placement surface-aligned row on
each of the sphere, cylinder and torus. The existing sweeps can be used under
their original protocol. Use a focused replay to obtain new diagnostics for a
specific archived configuration.

[Curved-mesh spot checks](../results/final-validation/curved-audit/results.json)

## Stanford Bunny and submission scope

The Stanford Bunny run completed all 16 configurations in the focused design
using `bun_zipper.ply`, with 35,947 prepared vertices and 69,451 triangles.
The mesh file matches the recorded SHA-256. Each configuration used 10,000
independent reference samples. At 500 original placements and construction
tolerance `0.005 D` for the adaptive methods, subdivision covered 93.50% with
1,513 final Gaussians. Surface alignment covered 92.93% with 500 Gaussians.
At the matched budget of 500 final Gaussians, subdivision used 197 original
placements and covered 77.17%. State the budget protocol when citing these
figures.

The submission scope covers synthetic placements. The hand-painted native
project experiment was omitted. Native-project persistence and evaluation
paths are covered by automated tests. Desktop interaction remains outside the
verified scope of the automated suite and offscreen renderer checks.

[Bunny results](../results/submission/bunny/results.json) · [Bunny summary CSV](../results/submission/bunny/summary.csv) · [Bunny budget comparison](../results/submission/bunny/figures/synthetic-placement-vs-final-protocol.pdf)

## PowerShell commands

Run from the repository root with the existing `uv` environment. Input paths
are relative to the repo where used below. The `replay`, `repeat`, `local` and
`boundary` commands create new directories. The examples use `results/submission`
to keep generated validation artifacts and archived sweeps available for comparison.

### Reproduce the Bunny experiment

Place the polygonal Stanford reconstruction at `data/bun_zipper.ply`. The Bunny
configuration uses one original-placement budget and one matched final-count
target, both 500, and three adaptive tolerances. The commands below use a new
directory so the recorded submission outputs stay available.

```powershell
uv run python -m gaussianpaintbrush.evaluation replay experiments/final/bunny.json --output results/reproduction/bunny
uv run python -m gaussianpaintbrush.evaluation figures results/reproduction/bunny/results.json --sampling uniform --placement-count 500 --final-count 500 --tolerance .005 --output results/reproduction/bunny/figures
```

Pass `--bunny 'path/to/another-mesh.ply'` for an alternate input. Record the
Bunny mesh variant and credit the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/).

The optional `experiments/final/painted.json` design uses all original requests,
includes the saved representation, and records the input file hash. To run that
design separately in the future, save a painting as `data/painted.gpaint` or use
the `--project` replay override.

```powershell
uv run python -m gaussianpaintbrush.evaluation replay experiments/final/painted.json --output results/reproduction/painted
```

### Reproduce the focused validation

```powershell
uv run python -m gaussianpaintbrush.evaluation boundary --output results/submission/boundary
uv run python -m gaussianpaintbrush.evaluation replay experiments/final/plane-audit.json --output results/submission/plane-audit
uv run python -m gaussianpaintbrush.evaluation replay experiments/final/curved-audit.json --output results/submission/curved-audit
uv run python -m gaussianpaintbrush.evaluation local --config experiments/final/local.json --output results/submission/local
uv run python -m gaussianpaintbrush.evaluation repeat experiments/final/repeatability.json --seeds 5115 5116 5117 5118 5119 --output results/submission/repeatability
uv run python -m gaussianpaintbrush.evaluation replay experiments/final/silhouette.json --output results/submission/silhouette
uv run python -m pytest
```

### Regenerate publication figures from existing results

Strategy and protocol figures use uniform placement sampling, 1,000 original
requests or a 1,000-Gaussian target, and adaptive tolerance of `0.005 D`.
Tolerance figures show all observed construction tolerances at those budgets.
Every symbol is an individual row from the source data, apart from the
silhouette figure where a symbol is the mean over the specified eight views.
No means pool distinct tolerances, budgets or placement methods. The by-strategy
figures use equal-placement rows, with final counts labelled. The separate protocol
figure shows both protocols and their realized counts. Legacy P95 figures use
equal-Gaussian weighting. RMS figures use footprint-area weighting.

```powershell
uv run python -m gaussianpaintbrush.evaluation figures `
  results/research-plane/results.json results/research-sphere/results.json `
  results/research-cylinder/results.json results/research-torus/results.json `
  --sampling uniform --placement-count 1000 --final-count 1000 --tolerance .005 `
  --output results/submission/figures `
  --plots coverage-by-strategy rms-by-strategy tolerance-vs-coverage tolerance-vs-rms placement-vs-final-protocol construction-time-vs-placements
uv run python -m gaussianpaintbrush.evaluation figures results/final-validation/silhouette/results.json `
  --sampling uniform --placement-count 100 --tolerance .005 --output results/submission/silhouette-figures `
  --plots silhouette-by-strategy
uv run python -m gaussianpaintbrush.evaluation figures results/final-validation/repeatability/seed-5115/results.json `
  --sampling uniform --placement-count 48 --tolerance .005 --output results/submission/strata-figures `
  --plots coverage-by-curvature coverage-by-curvature-sign
```

[Coverage by strategy](../results/final-validation/figures/synthetic-coverage-by-strategy.pdf) · [Deviation by strategy](../results/final-validation/figures/synthetic-rms-by-strategy.pdf) · [Coverage versus tolerance](../results/final-validation/figures/synthetic-tolerance-vs-coverage.pdf) · [Deviation versus tolerance](../results/final-validation/figures/synthetic-tolerance-vs-rms.pdf) · [Placement and final-count protocols](../results/final-validation/figures/synthetic-placement-vs-final-protocol.pdf) · [Construction time](../results/final-validation/figures/synthetic-construction-time-vs-placements.pdf)
