# Experimental evaluation

The evaluation CLI compares the four production construction strategies. It
uses the same original placements and the same independently sampled reference
surface for each controlled comparison. Geometry experiments run without an
OpenGL context. All measurements describe an approximation to a triangle mesh.

## Reproduce a run

Use the repository's Python 3.12 and uv environment. The evaluation uses the
existing NumPy, PyVista/VTK, Matplotlib/Pillow and PyOpenGL packages.

```powershell
uv sync --locked
uv run python -m gaussianpaintbrush.evaluation datasets --output results/datasets --resolution 64
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/smoke --datasets plane sphere --resolution 24 --budgets 24 --evaluation-samples 1200
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/placement-comparison --datasets plane sphere cylinder torus --budgets 100 500 1000 5000 --sampling uniform curvature
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/matched-count --datasets sphere cylinder torus --final-budgets 100 500 1000 5000 --final-only
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/tolerance-sweep --datasets sphere cylinder torus --budgets 100 500 --tolerances .01 .005 .002 .001 .0005 --distance-fraction .005
uv run python -m gaussianpaintbrush.evaluation project .\painted.gpaint --output results/painted
uv run python -m gaussianpaintbrush.evaluation project .\painted.gpaint --saved-only --output results/saved
uv run python -m gaussianpaintbrush.evaluation figures results/painted/results.json --output results/painted-figures
uv run python -m gaussianpaintbrush.evaluation replay results/smoke/config.json --output results/smoke-repeat
```

The default synthetic run has 24 placements per dataset, 2,000 reference
samples and 24 footprint samples per evaluated Gaussian. Each run creates a
new directory. The following command is the full research configuration with
both budget protocols, both placement distributions, and the construction
tolerance sweep. Supply a local Bunny mesh at the indicated path. The run may
take substantial time. Repeat for independent seeds by changing `--seed` and
`--output`. Omitting Bunny from `--datasets` removes the local file requirement.

```powershell
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/research-5115 `
  --datasets plane sphere cylinder torus bunny --bunny .\data\bun_zipper.ply --resolution 64 `
  --budgets 100 500 1000 5000 --final-budgets 100 500 1000 5000 `
  --sampling uniform curvature --curvature-mix .65 --tolerances .01 .005 .002 .001 .0005 `
  --seed 5115 --evaluation-samples 50000 --footprint-samples 64 --max-deviation-gaussians 2000 `
  --support-sigma 3 --distance-fraction .005 --normal-angle 30 `
  --benchmark docs/production-performance.json
```

Add `--export-coverage` to export per-point NPZ files. To evaluate the actual
production Gaussian renderer offscreen and save mask images, run a smaller
visual pass or add the following flags to the research command.

```powershell
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/silhouette `
  --datasets sphere --resolution 24 --budgets 24 --evaluation-samples 1200 `
  --gpu-silhouette --views 4 --image-size 192 192 --export-silhouettes
```

Use `--help` for options, including brush dimensions/opacity, subdivision
limits, curvature-bin edges and silhouette framing. The CLI accepts the
enum names `FIXED_ORIENTATION`, `SURFACE_ALIGNED`, `CURVATURE_ADAPTIVE` and
`CURVATURE_ADAPTIVE_SUBDIVISION` via `--strategies`.

The [final evaluation guide](FINAL_EVALUATION.md) contains the focused report
configurations, boundary diagnostics, curvature quantiles and sign strata,
isolated subdivision, and the five-seed and production-renderer results.

## Meshes and units

The square plane spans `[-1, 1]²`. The unit sphere uses latitude/longitude
triangles. The unit-radius cylinder uses an open, two-unit-high sidewall to
avoid cap creases. The torus uses major/minor radii 1 and 0.35 and periodic
connectivity. At resolution 64 the plane uses 64 segments per edge, the sphere
uses PyVista's 64 theta and phi resolution, and the cylinder and torus use 64
azimuth segments and 32 axial or minor-circle segments.

For each synthetic reference, subtract the original bounding-box centre and
divide coordinates by the original bounding-box diagonal. Saved references
from the `datasets` subcommand use these normalized coordinates. The metadata
records the inverse transform, original/evaluated dimensions and surface area,
vertex and triangle counts, procedural resolution and a prepared-mesh hash.
Native projects retain the embedded mesh and Gaussian world units. Distances
can be compared through their diagonal-normalized values.

Use a polygonal reconstruction from the Stanford Bunny archive, such as
`reconstruction/bun_zipper.ply`. Record the variant and cite the Stanford
Computer Graphics Laboratory. Stanford permits academic use and free
redistribution with attribution. Commercial use requires permission under
the source terms. The CLI reads a local file and records its SHA-256.
[Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)

## Placement and evaluation sampling

Let `Aᵢ` be triangle area, `qᵢ = Aᵢ / Σⱼ Aⱼ`, and `D` the mesh
bounding-box diagonal. Uniform sampling chooses a triangle with probability
`qᵢ`. For independent uniform draws `U, V` on `[0, 1)`, the barycentric
weights are `(1 − √U, √U(1 − V), √U·V)`. Normals are barycentric blends of
the application's prepared vertex normals, normalized with a face-normal
fallback.

For curvature-weighted placements, evaluate `cᵢ = D max(|κ₁|, |κ₂|)` at each
triangle centroid using the cached application curvature estimator. Set
`cᵢ = 0` for unavailable or negligible estimates (`cᵢ ≤ 10⁻¹⁰`). The
triangle probability is `(1 − m)qᵢ + m qᵢcᵢ / Σⱼ(qⱼcⱼ)`. Mixture weight
`m` defaults to 0.65 and ranges over `[0, 1)`. A zero denominator falls back
to uniform sampling. Density is constant within each triangle.

NumPy `SeedSequence([seed, stream])` separates placement (stream 0), uniform
reference sampling (1) and footprint sampling (2). Both placement strategies
use the same placement variates so their different triangle distributions
can be compared with reduced random variation. Every strategy, tolerance and
budget shares the same reference samples for a dataset. Smaller placement
budgets are exact prefixes of larger ones. The result contains hashes of
original request geometry and the evaluation point positions. Timing and
platform metadata vary between runs.

## Coverage

For reference point `p` with normal `n`, compute
`(u, v, d) = Rᵀ(p − μ)` for each candidate, where the columns of `R` are
the Gaussian tangent and normal directions and `μ` is its centre. The
three cumulative tests are:

1. `(u/su)² + (v/sv)² ≤ k²`. The ellipse defaults to `k = 3`, the
   application's effective support radius in each tangent direction.
2. `|d| ≤ δ_eval`, with `δ_eval = 0.005 D` by default.
3. `|n · R[:,2]| ≥ cos(θ)`, with `θ = 30°` by default.

For each stage, at least one Gaussian must meet that stage and every preceding
stage. The highest stage met is the NPZ classification from zero to three.
Total coverage is the proportion at stage three. Using the absolute dot
product makes the test invariant to a normal sign flip. Mesh preparation
reconciles winding within connected regions where possible. Normal estimates
can still be noisy near nonmanifold edges and inconsistently oriented faces.

Coverage is geometric and ignores alpha, RGB and normal standard deviation.
The three-sigma ellipse has less area than the renderer's three-sigma
rectangle. The footprint-only score includes points arbitrarily far from the
Gaussian plane, which can yield high scores on folded or closed surfaces. The
distance and normal restrictions give the primary coverage score. Curvature
breakdowns use `D max(|κ₁|,|κ₂|)` with default edges 0.25, 2 and 5 and an
unavailable bin. Empty bins have a null fraction.

A median-split BVH indexes reference points. For each Gaussian, project each
node's bounding box onto its two tangent axes. Intervals give a lower bound
on the elliptical radius for the entire box, so a node can be pruned even
when computing footprint-only coverage. The exact tests run on remaining
points. The test suite compares the hierarchy with exhaustive enumeration.
Extensive projected overlap can reduce pruning efficiency.

## Independent geometric deviation

Draw uniform-area points in each ellipse by sampling radius `k √U` and
azimuth `2πV` before applying tangential standard deviations. For a common
seed, equivalent ellipse frames produce the same world sample locations.
Query the prepared VTK static triangle locator for the closest actual mesh
point. The reported distance is the Euclidean point-to-triangle distance.
The metric also checks normal compatibility against the closest triangle's
face normal using the coverage angular threshold and measures how often the
nearest face is in a different vertex-connected mesh component.

For the equal-Gaussian summary, every evaluated Gaussian contributes the
same total weight. For the footprint-area summary, each Gaussian receives
weight proportional to `π k² su sv`. Overlapping footprints enter both
summaries multiple times. The output reports mean absolute, RMS, median,
P95, P99 and sampled maximum distance in mesh units and as fractions of
`D`. Quantiles use the inverse weighted empirical CDF. Empty
representations have no deviation summary. For representations larger than
the limit, the runner chooses Gaussian rows uniformly without replacement.
Set `--max-deviation-gaussians 0` to evaluate every Gaussian.

Large patches and finite mesh boundaries can increase deviation even on a
plane. Thin shells, adjacent components and folds can make the nearest
triangle artificially close. The component and normal diagnostics help
identify this ambiguity. The maximum depends on the finite sample budget
and should be interpreted as an observed value.

## Silhouette and timing

The optional pass uses PyVista offscreen with the production OpenGL
`GaussianRenderer`. Each view uses the same orthographic camera, clipping
planes, background and framebuffer resolution for separate mesh and
Gaussian renders. Fibonacci-sphere directions determine the cameras.
The reference mesh is white and unlit. The Gaussians use white RGB with
their original peak opacity, centres, orientations and scales, so the
threshold measures the production renderer's composited opacity over black.
Mask membership is the red channel at or above the pixel threshold
(`ceil(255 × 0.05)` by default). Multisampling is disabled. Increase
`--view-margin` for unusually large footprints that extend past the frame.

Per-view IoU is intersection divided by union. Missing and excess areas
are respectively reference-only and Gaussian-only pixels, divided by
reference pixels. Zero denominators produce nulls. The run reports mean,
population standard deviation and minimum IoU across defined views.
Comparison images use gray for intersection, blue for missing and orange
for excess. IoU captures image-plane occupancy at the specified threshold
and resolution. Depth errors can remain undetected when occupancy agrees.
On systems where the OpenGL context cannot be initialized, the report
records `unsupported` with a reason. Draw or output errors record `error`.
The geometry pass continues in both cases.

Construction time includes the production rebuild and packed storage
insertion for the measured request prefix. Per-row wall times separate
coverage, deviation and optional silhouette measurement. The dataset
record includes setup times for the surface, evaluation sample/BVH cache,
placement draws and reference silhouette renders. Total wall time includes
exports and figure generation. GPU device details accompany measured
silhouette runs. Use the existing production performance benchmark for
synchronized rendering timings and associate its JSON using `--benchmark`.

## Comparing runs and reading outputs

Equal-placement comparisons use identical original requests. Matched-final
comparisons choose the nearest nonempty prefix of complete groups to the
target, preferring the smaller count on ties. They report the realized
count and its signed difference from the target. Subdivision can produce
more Gaussians with fewer placements and can leave fewer attainable
counts. Manual comparisons retain the original stroke order, so early
prefixes can concentrate on a small region.

The application expects construction tolerance in mesh world units. The
sweep multiplies `0.01 0.005 0.002 0.001 0.0005` by `D`; this changes only
the adaptive strategies. The evaluation distance and angle remain constant
for every construction strategy and tolerance on the mesh. Native project
evaluation includes the stored mathematical primitives and a separate
set of rebuilt representations by default. It preserves the original
brush inputs, including colour and opacity, and the per-request adaptation
settings unless an explicit tolerance is provided. The project file and
its saved display alignment and camera are left intact. Experiments always
measure stored mathematical frames with shared experimental cameras.

`config.json` records the options and streams. `summary.csv` contains one
row per configuration. `results.json` includes detailed measurements,
actual counts and budgets, curvature strata, timings, reported construction
limitations, provenance, optional device details, Git HEAD and working-tree
status when available. PNG and PDF figures show individual observations or
observation-bin pairs rather than averaging across budgets or tolerances.
Synthetic and manual runs are identified in the data and figure names.

## Verified small experiment

With seed 5115, resolution 24, 24 original placements and 1,200 area-uniform
evaluation samples, all four strategies covered **81.08%** of the finite
plane. Their normalized P95 deviation was **3.635%** for the 24-sample
footprints, including overhang at the plane boundary. On the sphere the
results were:

| Construction strategy | Final Gaussians | Coverage | P95 / diagonal | Mean silhouette IoU |
| --- | ---: | ---: | ---: | ---: |
| fixed orientation | 24 | 2.92% | 10.714% | 0.5094 |
| surface aligned | 24 | 17.58% | 2.840% | 0.6866 |
| curvature adaptive | 24 | 9.00% | 0.331% | 0.1156 |
| curvature adaptive subdivision | 384 | 56.33% | 0.336% | 0.6101 |

The adaptive footprint shrank the geometric error and lost coverage at
24 Gaussians. Subdivision recovered much of the surface at 16 times the
primitive count. Its similar sampled P95 is subject to the deviation
subsample of 256 out of 384 Gaussians. Silhouette IoU used four 192×192
views and was verified offscreen on an NVIDIA GeForce RTX 4060 Ti. These
are small-run observations. The final evaluation guide includes the completed
focused Stanford Bunny run. The full sweep can be reproduced with the supplied
commands and local dataset.
