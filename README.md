# CoastSnap image alignment

An extensible Python package for registering a directory of CoastSnap photographs
to a shared image frame, using a target-space mask to select stable scene features.
The first two backends are **SuperPoint + LightGlue** and **SuperPoint + FlexGlue**.
Each uses the same preprocessing, masked target keypoints, RANSAC transform model,
quality thresholds, metrics and reports. Inference runs sequentially on one NVIDIA
GPU, so models do not compete for GPU memory. CPU execution is also supported.
Use `run` for independent single-target registration, or `graph` to connect images
through neighbours and jointly refine their homographies.
The separate `groupwise` workflow uses one manual mask, automatic mask transfer,
and joint estimation of all image poses and shared landmarks in a virtual frame.

## Install on the processing machine

Use Python 3.10 or newer (3.12 recommended), Git, and an NVIDIA driver compatible
with your PyTorch CUDA installation. Linux and Windows are supported.

```bash
git clone <your-repository-url>
cd CoastSnap-Image-Alignment
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install **torch and torchvision together** using the command selected for your
machine at [PyTorch's official installer](https://pytorch.org/get-started/locally/).
Select a CUDA build for the NVIDIA machine. Then install this package:

```bash
python -m pip install -e '.[matchers]'
coastsnap-align doctor
```

Check that `cuda_available` is `true`. First use downloads pretrained detector
and matcher weights into PyTorch's cache; the machine needs internet access and
enough free disk space. Set `TORCH_HOME` to a persistent location if needed. The
two upstream source dependencies are pinned to Git commits in `pyproject.toml`;
the run manifest records installed versions and available Git provenance. Core
dependencies use version ranges: retain `pip freeze` with a final benchmark to
recreate its entire environment.

For development or report processing without neural inference:

```bash
python -m pip install -e '.[dev]'
pytest -q
ruff check .
```

## Prepare the images and mask

```text
data/
  target.jpg
  target_mask.png
  images/
    photo_001.jpg
    photo_002.jpg
```

The mask is a single-channel PNG with the **same dimensions as the EXIF-oriented
target**. Values above 127 include pixels; values 127 or below exclude them.
Choose stable structures, rocks, fixed markers or other persistent features.
Exclude sky, sea, swash, mobile sand boundaries and other changing regions.
The target and source images are EXIF-oriented consistently on reading; create
your mask against the upright displayed target. Mask EXIF orientation is not
applied, and masks are never silently stretched to fit a mismatched target.
Use RGB/8-bit image inputs; higher-depth inputs are converted to RGB/8-bit.
Common JPEG, PNG, TIFF, BMP and WebP files are discovered by extension.

### Draw the mask interactively

Open the local desktop polygon editor:

```bash
coastsnap-align mask --interactive --target data/target.jpg --output data/target_mask.png
```

The editor starts with everything excluded, while keeping the target photograph
visible for drawing. The **Mask** view stays black until you include a region.
Select **Include stable features**,
then click around a stable region. Press **Enter**, right-click, double-click,
or click the first vertex to finish the polygon. Add more included regions as
needed. Switch to **Exclude an area** to cut holes out of those regions;
exclusions always override inclusions, regardless of drawing order. To start
with everything included instead, click **Include whole image**.

- Scroll to zoom; middle-drag or Shift-drag to pan. **Fit image** restores the full view.
- Use **Backspace** to remove a draft vertex, **Esc** to cancel a draft, and
  **Ctrl+Z** to undo a vertex or the last completed region edit.
- Select a region in the list to delete it. Switch between **Overlay**, **Mask**
  and **Image** views to check your selection.
- Click **Save mask** or press **Ctrl+S**. **Save as…** selects another destination.

Saving produces the original-resolution `target_mask.png`, a darkened-region
`target_mask_preview.png`, and editable `target_mask_polygons.json`. Use
**Open polygons…** to reload that JSON in the editor, or pass it to the existing
`--polygons` command. Zoom and pan do not change saved coordinates or image size.
Unfinished or empty masks cannot be saved; replacing existing output files and
closing with unsaved changes prompt for confirmation.

The editor runs locally without PyTorch or a GPU and needs a desktop display and
Tkinter (included with standard Windows Python; on Ubuntu install `python3-tk`
if missing). For mask creation alone, `python -m pip install -e .` is sufficient.
Create the mask on your desktop and copy it with the target to a headless GPU
machine; registration and JSON mask creation do not need a display.

### Create a mask from JSON

You can also paint a binary mask in any image editor or define polygons in JSON.
Copy and edit [the polygon example](examples/mask_polygons.json) to your own image
dimensions. Coordinates are `[x, y]` in the upright original target, with `(0,0)`
at the center of the top-left pixel. Multiple inclusion polygons are combined;
exclusion polygons are subtracted. If inclusion polygons are absent, start with
the full image and subtract exclusions.

```bash
coastsnap-align mask --target data/target.jpg --polygons examples/mask_polygons.json --output data/target_mask.png
```

Inspect `data/target_mask_preview.png` before running. Excluded regions are dark.
The example polygons are illustrative coordinates, not a mask for arbitrary
CoastSnap images.

The mask constrains which target keypoints may participate **before matching**.
Every output correspondence is also checked against the original-resolution
mask before geometric fitting. FlexGlue can predict new target locations, so
this final check is essential. Masking controls correspondence eligibility;
neural descriptors and attention can still use surrounding image context. The
photos are not blacked out, avoiding artificial edges at the mask boundary.
No source mask is inferred from target pixel coordinates, because the images
are not yet aligned.

## Run the comparison

```bash
coastsnap-align run --target data/target.jpg --images data/images --mask data/target_mask.png --output results/comparison-001 --methods lightglue flexglue --device cuda
```

Or edit [examples/run.json](examples/run.json), then run:

```bash
coastsnap-align run --config examples/run.json
```

Paths inside JSON are relative to the JSON file. Command-line arguments override
JSON settings and their paths are relative to the current working directory.
Run `coastsnap-align run --help` for available options. Useful examples:

```bash
# Include subdirectories; source relative paths remain distinct in the reports.
coastsnap-align run --config examples/run.json --recursive
# Lower memory use, or run a CPU diagnostic (use a new output for every run).
coastsnap-align run --config examples/run.json --max-image-size 1024 --max-keypoints 2048 --output results/smaller
coastsnap-align run --config examples/run.json --device cpu --output results/cpu
# Compare sparse-to-sparse matching instead of FlexGlue's bidirectional predictions.
coastsnap-align run --config examples/run.json --flex-sparse --output results/sparse
# Try another shared geometric model.
coastsnap-align run --config examples/run.json --model affine --output results/affine
```

The output directory must be new or empty and separate from the input directory.
The target and mask are excluded if they are present among source images.
This prevents accidental overwrites or reprocessing previous aligned products.
Exit codes: `0` means every selected method accepted at least one image; `1`
means at least one method accepted none (inspect the retained results); `2`
means a configuration, input or fatal I/O error. Individual rejected/error pairs
are always reported, even when the command exits successfully overall.

## Groupwise registration with one manually drawn mask

`groupwise` is a third, separate workflow. The existing `run` and `graph` commands
keep their current behaviour. LightGlue and FlexGlue each estimate their own
ensemble solution; neither uses the other method's fitted correspondences.

| Workflow | Geometric model and output frame |
| --- | --- |
| `run` | Fit each photograph directly to one fixed target |
| `graph` | Jointly refine graph-connected homographies in a fixed anchor frame |
| `groupwise` | Jointly estimate every image homography and shared 2-D landmark positions; use a collectively defined virtual frame |

Provide **one photograph and the one stable-land mask drawn on it**. Reuse an
existing mask from the interactive editor; no per-image masks are required.
The photograph supplies the annotation's coordinates and remains free to move
in the group solution. The command requires at least three photographs including
this annotation photograph. It is included exactly once even if it is also in
the source directory.

Edit [examples/run-groupwise.json](examples/run-groupwise.json), then run:

```powershell
python -m coastsnap_align groupwise --config examples/run-groupwise.json
```

The new JSON field is `mask_reference`, rather than a fixed geometric `target`.
Its path, `mask`, `images`, and `output` are relative to the JSON file. CLI paths
are relative to the current directory. The shared CLI's `--target` is accepted
as a compatibility alias when `mask_reference` is absent; it still supplies only
the annotation photograph in this workflow. The example enables accurate
matching and CUDA. FlexGlue refinement has the same memory/download requirements
described below; `--no-flex-refine` can override it.

The process is:

1. **Reserve independent validation tracks.** Detect SIFT observations and match
   candidate image pairs using mutual descriptor-ratio tests. Build tracks seen
   in at least three images, without RANSAC or registration-error filtering.
   Reserve at most the configured validation-point budget per image and exclude
   those observations and their neighbourhoods from *every* fitting stage,
   including the initial unmasked pass. Raw reservations are shared by both methods.
2. **Obtain a rough ensemble alignment.** Match a sparse graph of filename
   neighbours and evenly spaced interior keyframes across the entire set.
   There is no required star of matches to `mask_reference`. This initial pass
   uses the full images, except validation exclusions, so that mask transfer
   does not require a pre-existing registration. RANSAC, footprint checks,
   spatial coverage, overlap and measured-triangle consistency reject weak pairs.
3. **Build multi-image feature tracks.** Merge nearby observations within each
   image, including FlexGlue's pair-dependent coordinates. Reject inconsistent
   merges that would place two distinct observations from one image in one
   track. Default fitting tracks need observations in three images.
4. **Jointly optimize poses and landmarks.** Optimize all eight homography
   parameters of **every supported image, including the annotation image**, and
   the two coordinates of each shared landmark. Residuals project landmarks
   back into the original image planes. A robust loss, weak pose regularization,
   coordinate normalization and analytic sparse Jacobian support the solve.
   Eight collective mean-pose constraints define the otherwise arbitrary
   projective frame; no image pose is fixed. A temporary identity used for tree
   initialization is only a coordinate choice and is not held fixed by the solver.
5. **Automatically transfer the single mask.** Use the relative transformations
   between the moving annotation photograph and every other photograph to
   generate stable-land masks. Erode working masks conservatively. Rematch only
   eligible stable-land features, rebuild tracks and jointly refine again.
   By default there are two complete masked matching/refinement rounds after
   the rough pass. Land validation-track membership is frozen after the rough
   mask transfer, without selecting tracks according to their final errors.
6. **Validate and export.** For each held-out observation, predict its position
   from the other images in that track, excluding the image being scored. At
   least two other observations are required. Flag large median/p95 errors or
   insufficient support, then warp each original independently to the final
   virtual canvas. A bounded median thumbnail is generated for inspection only;
   it is never used as a registration target or blended into the dated outputs.

The mask can only be transferred into the supported connected component that
contains its annotation image. Disconnected, corrupt and insufficient-track
images remain explicit result rows. A rough alignment can fail or place the
mask incorrectly; inspect `propagated_mask.png` and validation results on
difficult images. The workflow does not guarantee that all inputs will register.
Solver failures retain a geometrically checked provisional consensus, report
`used: false` with a reason, and flag any exported fitted images for review.
They do not silently switch to the `run` or `graph` workflow.

The canvas width and height are the median original dimensions of the connected
ensemble. Its projective orientation/position/scale follow the collective frame,
not the original annotation canvas. A single homography per image remains the
model: no 3-D reconstruction, terrain model or spatially varying deformation
is estimated. The median preview should not be interpreted as a dated shoreline.

Group-specific controls, available in JSON using underscores, are:

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--group-neighbors` | 2 | Filename neighbours on each side |
| `--group-keyframes` | 3 | Interior, evenly spaced images linked across the set |
| `--group-rounds` | 2 | Masked rematching/refinement rounds after the rough pass |
| `--group-max-points` | 200 | Spatially distributed inlier cap per measured edge |
| `--group-max-tracks` | 5000 | Fitting-track budget, spread across participating images |
| `--group-min-track-views` | 3 | Required image observations per fitting track; minimum 2 |
| `--group-track-radius` | 3 | Same-image observation merge radius in original pixels |
| `--group-max-nfev` | 100 | Solver evaluation limit per refinement |
| `--group-loss-scale` | 4 | Soft-L1 transition in median-image-equivalent pixels |
| `--group-cycle-threshold` | 12 | Triangle/edge consistency and final fitting QC threshold |
| `--group-mask-erosion` | 2 | Automatic-mask erosion radius in working pixels |
| `--group-cache-images` | 8 | Working RGB cache size |
| `--group-max-canvas-pixels` | 40000000 | Upper bound on canvas area |

Filename order is not EXIF time or visual-neighbour retrieval. Increasing
neighbours/keyframes adds possible paths and matching cost. The rough pass and
two masked rounds require more matching than `graph`; SIFT preparation is shared
and recorded separately. Global refinement and SIFT run on CPU, and the selected
matcher runs on `--device`. Defaults are experimental starting settings.

Additional outputs under each `<method>/` are `group.json`, `rounds.json`,
`training_tracks.npz`, `validation_tracks.npz`, `edges/*.npz`,
`consensus_mask.png`, `mask_reference_aligned.png`, and `consensus_preview.png`
with its scale metadata. `group.json` records `fixed_image: null` and every
original-image-to-consensus matrix. Per-image `result.json` uses
`source_to_consensus`; all original observations remain in the NPZ artifacts.
The usual `aligned_<method>`, `review_<method>`, `review.csv`, numerical plots and
per-image propagated masks are also produced. Use a fresh output directory.

Both counts and the acceptance-rate denominator **include the annotation
photograph** in `groupwise`. Old `run`/`graph` source-only denominators are unchanged.
SIFT validation tracks need not include the annotation image. Their stable-land
eligibility can differ between methods after automatic rough mask transfer;
compare support/coverage alongside their errors. Raw reservations are identical
and are excluded from both methods' coarse and masked fits.

Validation uses the same configurable median/p95 limits (3/8 by default), but
errors are expressed in **median-image-diagonal-equivalent original pixels**:
each native image residual is multiplied by the median connected-image diagonal
divided by that image's diagonal. Native median/p95 errors are also reported as
`validation_error_median_native_px` / `validation_error_p95_native_px`. These units
are distinct from the original-anchor pixels used by `run` and `graph`.

Review flags preserve fitted images; validation does not automatically delete or
refit them. For Space-toggle review, use the same method's
`mask_reference_aligned.png` as `compare --target` and its `aligned_<method>` or
`review_<method>` folder as `--images`. This is a transformed photograph for
display, not a fixed target used by optimization. The median preview is a
thumbnail and is not a full-resolution comparison target. Each method has its
own consensus frame; shared canvas dimensions do not imply identical cross-method
pixel coordinates.

## Co-align with a masked homography graph

The separate `graph` workflow uses the same LightGlue and FlexGlue adapters,
matching presets and target mask. Each method builds and optimizes its own graph.
An image that cannot match the anchor directly can register through another image
with a trusted path to it. The existing `run` workflow is unchanged.

After updating an existing installation, install the new SciPy dependency into
the same Python environment you use for registration:

```powershell
git pull
python -m pip install -e .
```

Run both methods with accurate matching, using your own image and mask paths:

```powershell
python -m coastsnap_align graph --target "C:\CoastSnap\target.jpg" --images "C:\CoastSnap\images" --mask "C:\CoastSnap\target_mask.png" --output "C:\CoastSnap\results\graph-001" --methods lightglue flexglue --accuracy-mode accurate --device cuda
```

Alternatively edit [examples/run-graph.json](examples/run-graph.json), then run
`coastsnap-align graph --config examples/run-graph.json`. That example selects
the accurate preset, including FlexGlue refinement; the command's default preset
is standard. The accurate preset's memory and download requirements below apply.
Use `--no-flex-refine` if the processing device does not support its refiner.

The selected `--target` is the **anchor**: its transform is fixed to identity to
define output coordinates and remove the optimization's arbitrary frame. Draw
the stable-land mask on this image with the existing interactive mask editor.
There is no requirement for every photograph to match this image directly.
The canvas remains the anchor's original, EXIF-oriented dimensions; this workflow
does not produce an expanded panorama or a blended composite.

The workflow proceeds as follows:

1. Propose anchor-to-image links, nearby filename links and long-range keyframe
   links. Defaults connect two neighbours on either side and three evenly spaced
   source keyframes. Source order is lexicographic relative-path order, **not
   EXIF capture time**. Use chronologically sortable names for meaningful local
   links. Keyframes are chosen by position in this order, not visual quality.
2. Starting at the anchor, match only against images with an established path.
   Pull the anchor mask into each such image through its provisional homography
   and erode it by two working pixels. Mask target features before matching;
   check predicted correspondences against the original anchor mask afterwards.
   A newly reached image gets a provisional source mask and the fit is checked
   again before it can connect further images. Unknown-to-unknown links are
   deferred because neither image has a trusted mask yet.
3. Reject implausible pairwise fits using RANSAC, inlier count/ratio, fit residual,
   mask overlap and feature coverage. Compare independently measured transforms
   around triangles and remove the weakest link in inconsistent triangles.
   Initialize global transforms using a maximum-quality spanning tree rooted
   at the anchor.
4. Jointly optimize the eight homography parameters of every connected source
   using sparse, robust symmetric transfer residuals. Residuals are evaluated
   in the endpoint images, scaled by their diagonals, with the anchor fixed.
   This avoids rewarding a collapse of the common frame. Up to 200 spatially
   distributed RANSAC inliers per link enter optimization. Reject globally
   inconsistent links and solve again as needed. A nonconverged or geometrically
   invalid refinement retains its tree initialization and records `used: false`
   with a reason in `rounds.json`.
5. Rebuild masks and matches using the refined transforms, then solve again
   (two complete matching/refinement rounds by default). Each final output is
   warped **once from its original photograph**. Transform composition during
   initialization does not repeatedly resample images.

Matching runs on the selected device; SciPy global refinement runs on the CPU.
Pair proposals grow approximately linearly with image count for fixed neighbour
and keyframe settings. Working images use a bounded cache; graph correspondences,
metadata and the anchor remain in memory. Both rounds can take substantially
longer than a single-target run. A sparse graph cannot rescue images with no
reliable masked path to the anchor; these remain explicitly unregistered.

All registration options from `run` are available to `graph`, but its geometric
model must be `homography`. Additional JSON / CLI controls are:

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--graph-neighbors` | 2 | Nearby source links on either side in filename order |
| `--graph-keyframes` | 3 | Evenly spaced source images linked to every source |
| `--graph-rounds` | 2 | Complete masked matching and global refinement rounds |
| `--graph-max-points` | 200 | Spatially distributed inlier cap per optimization edge |
| `--graph-max-nfev` | 100 | Solver function evaluation limit per refinement |
| `--graph-cycle-threshold` | 12 | Triangle disagreement / global edge rejection threshold in anchor-equivalent pixels |
| `--graph-loss-scale` | 4 | Soft-L1 residual transition in anchor-equivalent pixels |
| `--graph-mask-erosion` | 2 | Propagated-mask erosion radius in working-image pixels |
| `--graph-cache-images` | 8 | Maximum number of cached working RGB images |

Set neighbours and keyframes to zero to use anchor links alone. Increasing them
provides more possible recovery paths and independent loop constraints, at higher
matching cost. A tree without redundant links offers little opportunity for
global drift correction. The default thresholds are experimental starting
settings, not validated acceptance criteria for CoastSnap sites.

### Graph outputs and quality checks

```text
results/graph-001/
  anchor.png                     upright original anchor for the comparison viewer
  target_mask.png
  manifest.json                  resolved settings, input hashes, environment
  results.csv / results.jsonl    one result per method/source, including failures
  summary.json                   counts, all-source acceptance rates, timings
  aligned_lightglue/*.png         accepted LightGlue images collected for viewing
  aligned_flexglue/*.png          accepted FlexGlue images collected for viewing
  plots/graph_comparison.png     outcomes, consistency residuals, neighbour counts
  lightglue/                     same layout under flexglue/
    graph.json                   node transforms, components, all round edge records
    rounds.json                  connectivity and optimizer outcome per round
    pairs.jsonl                  each attempted edge, QC status and rejection reason
    edges/*.npz                  retained pairwise points and measured homographies
    <image-id>/
      result.json
      matches.npz                incident graph constraints in original/anchor pixels
      aligned.png                accepted output at anchor dimensions
      valid_pixels.png
      propagated_mask.png        anchor mask pulled into the original source
      matches.png / overlay.png  when diagnostics are enabled
```

Accepted images keep the existing `<method>/<image-id>/aligned.png` layout and
are also copied automatically into `aligned_lightglue` and `aligned_flexglue`
inside the run output. Both `run` and `graph` create these flat method folders
by default. Open either directly with `view` or `compare`; no manual collection
step is needed. Use `anchor.png` as the graph `compare --target`. Rejected final
candidates use `rejected_candidate.png`; disconnected images have no aligned image. Every
source remains in the results, including read errors and model setup failures.
The anchor itself is not included in the acceptance-rate denominator. As with
`run`, use a fresh output directory. Pair and round reports are checkpointed;
automatic resume is not implemented.

Results include `graph_status`, `neighbors`, `direct_anchor_edge`,
`initialization_parent`, `source_to_target`, `graph_error_median_px`,
`graph_error_rmse_px`, `graph_error_p95_px`, mask overlap/feature coverage and
`ncc_after`. Graph errors compare an image's mapped incident correspondences
with their neighbours' mapped points in **original anchor pixels**. Pair records
also give `global_transfer_median_px`: the symmetric endpoint-frame transfer
error normalized to the anchor diagonal. `measured_cycle_error_px` compares
measured triangle paths, also in anchor-equivalent pixels. These quantities have
different definitions from single-target `run` residuals. Graph matrices are
stored with their bottom-right element normalized to one.

`graph.json` contains all rounds for audit; select edges with
`used_in_final_graph: true` for the graph used in the final exports. Its
`components` describe retained final-round links. A final component's nodes may
still lack a geometrically valid anchor path or fail output quality gates.
`matching_seconds` sums synchronized calls to `match`; it excludes target
preparation, warmup and optimization. `wall_seconds` includes model setup,
matching, optimization and per-image export, excluding aggregate reports/plots.
Use identical settings and image sets, and repeat trials for speed comparisons.

Low graph residuals and consistent loops measure agreement with the fitted
matches; they do not independently establish geometric accuracy. A coherent set
of wrong matches can satisfy the graph. Compare both methods' acceptance and
error rates over **all sources**, inspect the same images in the viewer, and
consider overlap and spatial coverage alongside residuals. Mask propagation
assumes the provisional homographies are meaningful; inspect propagated masks
when a site is difficult. Changing scene depth, camera translation and lens
distortion can still make one homography per photograph inadequate.

### Screening poor alignments

Use several quality signals together, and choose thresholds from a visually
reviewed sample from the site. A small fitting residual alone does not establish
correct registration. The following signals are already saved:

| Signal | Where to find it | What to flag |
| --- | --- | --- |
| Median and 95th-percentile graph residual | Graph `results.csv`: `graph_error_median_px`, `graph_error_p95_px` | High values; the tail can expose local errors hidden by the median |
| Pairwise fit support | Graph `pairs.jsonl`: `inliers`, `inlier_ratio`; single-target `results.csv`: same names | Too few inliers or a low inlier ratio |
| Spatial feature coverage | `inlier_mask_coverage_fraction` | A small supported part of the stable mask; the rest is extrapolated |
| Valid stable-region overlap | `mask_overlap_fraction` | Too little of the intended mask is covered by source pixels |
| Graph support | Graph `neighbors`, `direct_anchor_edge`, plus final links in `graph.json` | Few links or reliance on a fragile path; degree alone does not establish independent anchor paths |
| Appearance agreement | `ncc_after` (and `ncc_change` in single-target mode) | Low agreement as a secondary warning; lighting, shadows and seasonal changes also affect it |

Single-target median and tail errors are named `inlier_error_median_px` and
`inlier_error_p95_px`. Graph residuals use the fitted graph constraints, not
independent checkpoints. `optimization_points` can contain repeated observations
of the same physical feature through several edges, so it is not an independent
landmark count.

Existing controls are `--min-inliers`, `--min-inlier-ratio`, `--min-coverage`,
`--min-overlap`, `--max-median-error` for pairwise fits, and
`--graph-cycle-threshold` for graph consistency. The graph threshold affects
triangle filtering, global edge filtering and final median residual QC; changing
it changes the solution, not just the exported selection. The fitted graph p95
residual and NCC remain diagnostics. The independent validation below has its
own median/p95 review thresholds.

Review a representative selection of good, poor and borderline outputs with
the target-toggle viewer, then examine their CSV values. Select cutoffs that
separate those labels, and check the cutoffs on a separate reviewed subset.
Treat uncertain cases as review/retry candidates rather than silently deleting
originals. For retries, inspect the stable-land mask first; wider feature
distribution, higher matching resolution/keypoint budgets, or more graph
neighbours/keyframes may help. Raising the RANSAC tolerance admits larger fit
errors and should not be interpreted as improved accuracy.

Independent reserved-match validation is now enabled by default for both
workflows, as described below. Transform stability under resampling and
LightGlue-versus-FlexGlue grid displacement are additional possible flags, but
agreement between methods is not proof of correctness.

## Independent validation and review thresholds

Both `run` and `graph` reserve a separate set of SIFT observations before either
registration method runs. No additional model download or GPU is required for
this CPU validation stage. The same source-to-anchor validation matches are
shared between LightGlue and FlexGlue for a given run.

The validator detects SIFT features inside the original stable-land anchor
mask, reserves up to 200 unique anchor locations with spatial balancing, and
matches each original source to the anchor using SIFT descriptors. Matches must
pass a 0.7 nearest/second-nearest distance-ratio test in both directions and be
mutual nearest neighbours. The full detected descriptor pools are used for
ambiguity testing before matches are restricted to the reserved anchors. Matching does
not use the registration transform, a search window around its predictions,
RANSAC, or a residual threshold to retain favourable validation matches.

The reserved anchor locations and every source's matched validation observations
are excluded, with a 12-original-pixel neighbourhood, from the geometric fitting
correspondences. Target feature masks also exclude those neighbourhoods before
matching. In graph mode this applies to both endpoints of every edge, in every
round, including intermediate images on indirect anchor paths. Only training
matches enter RANSAC and global refinement. Feature descriptors still see image
context; the observations are held out from fitting, not statistically
independent or manually verified ground truth. Reserving them changes which
features are available for registration.

After fitting, the source validation points are mapped to the anchor using the
final transform. Their Euclidean errors are measured against the independently
matched anchor points, in **original oriented anchor pixels**. All descriptor-
accepted validation matches enter the statistics, including large residuals.
Wrong SIFT matches can therefore cause review flags; these are deliberately
review signals, not proof that an output is wrong.

The default review limits are median **3 px** and p95 **8 px**. These are
experimental starting values; calibrate them against visually reviewed images
from your site. Override them in JSON or on the command line:

```powershell
python -m coastsnap_align graph --config examples/run-graph.json --validation-max-median-error 4 --validation-max-p95-error 10 --output results/graph-validation-001
```

The corresponding JSON fields are `validation_max_median_error` and
`validation_max_p95_error`. Further settings, available in both CLI and JSON:

| CLI option | Default | Meaning |
| --- | --- | --- |
| `--validation` / `--no-validation` | Enabled | Reserve observations and perform the independent QC pass |
| `--validation-max-image-size` | 1600 | SIFT working-image long side; points/errors are converted to original pixels |
| `--validation-max-keypoints` | 6000 | SIFT detection budget per image |
| `--validation-max-points` | 200 | Maximum unique reserved anchor locations |
| `--validation-exclusion-radius` | 12 | Neighbourhood excluded around held-out observations, in each image's original pixels |
| `--validation-ratio` | 0.7 | Descriptor ambiguity ratio; strictly between zero and one |
| `--validation-min-matches` | 12 | Minimum validation support for a pass |
| `--validation-min-coverage` | 0.1 | Minimum validation convex-hull coverage of the stable anchor mask |

`validation_status` is `passed` only when both error limits and both support
requirements are satisfied. It is `review` when error limits fail, `insufficient`
when too few or poorly distributed validation matches are available, and `error`
when validation preparation fails. All three non-pass outcomes set
`review_required: true` and explain why in `review_reason`. A fit that fails before
a transform is available has `not_run`; disabled validation has `disabled`.
Missing support is never interpreted as a successful check. Images without a
direct SIFT validation match to the anchor need review even if the graph can
register them through neighbours.

Review flags do not refit transforms, change fitting `status`, automatically
rerun registration, or delete images. The normal `aligned_<method>` folder still
contains every image accepted by fitting QC. Flagged accepted outputs are also
copied to `review_<method>` for inspection with the existing viewers. These
copies require additional disk space and are omitted by `--no-save-aligned`.

Additional outputs are:

- `review.csv`: only flagged results, with reasons and output-image paths.
- `results.csv` / `results.jsonl`: `validation_status`, `review_required`,
  `review_reason`, `validation_matches`, `validation_coverage_fraction`,
  `validation_error_median_px`, and `validation_error_p95_px` on each result.
- `<method>/<image-id>/validation_matches.npz`: reserved source/anchor points
  and their complete `error_px` array for fitted images.
- `validation_target.npz` and `registration_mask.png`: reserved anchor locations
  and the stable-land training mask with those neighbourhoods excluded.
- `plots/validation.png`: validation outcomes and median/p95 errors with limits.
- `summary.json`: review, passed, insufficient-support and validation-error counts.
- `manifest.json`: resolved settings and shared validation preparation time.

SIFT preparation is performed once before either method starts, logged per
source image, and excluded from matcher timing. Final assessment and review
copies add output overhead. Use `--no-validation` to retain the previous feature
eligibility without reserved observations. Retrospective validation of old fits
would not guarantee a holdout: rerun into a fresh output directory to use this
workflow. The metrics remain automated QC proxies; repeated textures, shared
matching errors and scene changes can still mislead them.

## Accuracy matching preset

To try the more compute-intensive matching options, add `--accuracy-mode accurate`
to a run, or use [examples/run-accurate.json](examples/run-accurate.json):

```bash
coastsnap-align run --config examples/run-accurate.json
```

| Setting | Standard preset | Accurate preset |
| --- | --- | --- |
| Maximum working image long side | 1600 | 2400 |
| Source / selected target keypoint cap | 4096 | 8192 |
| Target detection candidate cap, before masking | 4096 | 32768 |
| Target selection after masking | Detector order | Balance across an 8 × 8 image grid |
| LightGlue early stopping / point pruning | 0.95 / 0.99 | Disabled / disabled |
| FlexGlue descriptor long side | 512 | 768 |
| FlexGlue RoMa v2 refinement | Off | On, long side 768 |

The accurate preset retains the same transform model, RANSAC settings and quality
gates. It is an experimental configuration to compare with standard mode, not a
guarantee of better registration on a given dataset. Test a representative subset
first; memory use and matching time increase. FlexGlue refinement downloads an
additional upstream RoMa v2 checkpoint (about 1.1 GB) on first use into
`TORCH_HOME` / PyTorch's cache and requires additional host memory during loading.
The upstream refiner uses bfloat16 autocast; if unsupported by the processing
device, disable it with `--no-flex-refine` while retaining the other options.

Target detection considers up to four times the selected-point budget, filters
those candidates by the target mask, and chooses spatially distributed points
inside it. Selection takes the strongest point from each occupied cell before
considering the next rank in each cell. Sparse cells do not reserve unused quota.
No candidates outside the mask enter matching, and source detection keeps the
normal keypoint cap. This does not guarantee that the mask contains enough
detectable features. JSONL `backend_metadata` records detected, mask-eligible
and selected target counts; the resolved settings are in `manifest.json`.

Every preset value can be overridden using JSON or CLI arguments:

```bash
# Retain full-depth LightGlue and balanced target selection, but reduce resource use.
coastsnap-align run --config examples/run-accurate.json --max-keypoints 4096 --flex-descriptor-size 512 --no-flex-refine --output results/accurate-lower-memory
```

The precedence is **CLI settings → JSON settings → preset defaults**. In
particular, `examples/run.json` explicitly sets the standard image/keypoint sizes:
adding `--accuracy-mode accurate` to that file keeps its explicit sizes. Use
`examples/run-accurate.json` for the complete preset or override those sizes on
the command line. The manifest stores the effective values, including overrides.

Individual controls include `--flex-refine` / `--no-flex-refine`,
`--flex-refine-size`, `--flex-descriptor-size`,
`--lightglue-depth-confidence`, `--lightglue-width-confidence`,
`--target-keypoint-multiplier`, and `--target-grid-size`.
For LightGlue, `-1` disables each adaptive mechanism. For target selection, grid
size `0` disables balancing and multiplier `1` disables additional candidates.
Changing the preset or its overrides does not change match confidence calibration
or establish independent alignment accuracy. Compare the same images and masks.

## Outputs and metrics

```text
results/comparison-001/
  manifest.json                  configuration, input hashes, environment, setup times
  results.csv                    one row per attempted method/image combination
  results.jsonl                  same records, including transforms and backend metadata
  summary.json                   counts, acceptance rates and aggregate statistics
  aligned_lightglue/*.png         accepted images, ready for view / compare
  aligned_flexglue/*.png          accepted images, ready for view / compare
  target_mask.png
  target_mask_preview.png
  plots/
    outcomes.png                 accepted / rejected / error counts
    metrics.png                  distributions on accepted images
    paired.png                   same-image comparison when exactly two methods are selected
  lightglue/<image-id>/           same structure under flexglue/
    result.json
    matches.npz                  original-resolution points, scores, fit, residuals, inliers
    aligned.png                  accepted transform, at original target resolution
    valid_pixels.png             valid warped source support; black borders are not observations
    matches.png                  inlier/outlier diagnostic
    overlay.png                  target/aligned blend; excluded target areas darkened
```

Quality-rejected fits use `rejected_candidate.png` instead of `aligned.png`.
Only accepted images are copied into the collected method folders. The
`aligned_image` column in CSV/JSON reports gives each collected file's relative
path; filenames use the source stem and relative-path hash, preventing collisions
between identically named inputs in different subdirectories. These are separate
PNG copies and require additional disk space. `--no-save-aligned` disables both
the per-image aligned outputs and the collected copies. The folder convention
also applies to additional matcher plugins as `aligned_<method>`; method names
must not collide with another selected method's collection folder.
Pairs rejected before a fit retain available masked matches and their reason.
Unexpected exceptions retain a traceback; backend setup failures generate an
error row for every source image. JSONL and individual results are checkpointed
after each pair; CSV and summaries are updated after each method. An interrupted
run can be inspected, but automatic resumption is not
implemented: use a fresh output directory to rerun.

All stored points and geometric thresholds refer to **original oriented image
pixels**, regardless of inference resizing. Matrices map **source → target**
pixel centers. Their arbitrary homogeneous scale is normalized by matrix norm;
the bottom-right element need not be one. FlexGlue's corner-origin coordinates
are converted to the same pixel-center convention used by LightGlue and OpenCV.

| Statistic | Interpretation |
| --- | --- |
| `raw_matches`, `matches` | Before and after original-mask, bounds and finite-value checks |
| `inliers`, `inlier_ratio` | Robust-fit support among valid masked matches |
| `inlier_error_*_px` | Forward source→target residuals of fitted inliers, in original target pixels |
| `all_match_error_median_px` | Forward residual including outliers |
| `inlier_reverse_error_median_source_px` | Inverse transform residual in original source pixels |
| `inlier_symmetric_error_median_normalized` | RMS forward/reverse residual after dividing each by its own image diagonal |
| `mask_overlap_fraction` | Fraction of included target pixels fully covered by warped source support |
| `inlier_mask_coverage_fraction` | Included-mask area inside the inlier target convex hull, divided by mask area |
| `ncc_before`, `ncc_after`, `ncc_change` | Grayscale normalized correlation before/after, measured on identical stable-mask pixels valid in both identity and warped source |
| `ncc_common_pixels` | Support size for the NCC comparison; constant/insufficient support yields null NCC |
| `match_seconds` | Synchronized source extraction and matching, including transfer to/from device; excludes setup and warmup |
| `processing_seconds` | Per-image processing through quality evaluation, excluding diagnostic/output-image writing on completed fits |
| `pair_wall_seconds` | Per-image wall time including per-image artifacts; excludes the collected copy and aggregate CSV/plot updates |

Initialization, target preparation and warmup are recorded separately in the
manifest. Both methods cache target keypoints/descriptors. FlexGlue's dense image
description is computed within matching and included in match time. One readable
source is warmed up and then processed again as a normal measured sample.
GPU work is synchronized around timing. Match confidence values are backend
specific and should not be treated as calibrated or directly interchangeable.
Seeds are recorded, but exact GPU determinism across hardware/software is not
guaranteed. Repeated trials are needed for a defensible speed comparison.

The default transform is a homography, with affine and similarity alternatives.
RANSAC failures, singular fits and projective horizons crossing the source image
are rejected. Configurable gates cover match count, inlier count/ratio, median
fit residual, overlap and spatial coverage. Defaults are starting settings,
**not validated CoastSnap acceptance criteria**. A fitted transform accepted by
these gates is labeled automated QC acceptance, not a verified registration.

These automated metrics measure **fit consistency and appearance agreement**.
They do not establish true geometric accuracy: a wrong or tightly clustered
match set may have a tiny residual. Different matchers also choose different
points, so comparing their inlier error alone can be misleading. Inspect paired
plots alongside all-attempt acceptance/error rates and visual diagnostics. For
accuracy claims, add independent withheld stable landmarks in a future
evaluation stage. The existing [validation notes](reports/CoastSnap%20alignment%20validation.md)
explain that distinction. No meter conversion, camera calibration, lens
undistortion or shoreline extraction is performed. A single homography may be
insufficient with camera translation, scene depth, changing phone intrinsics or
lens distortion; mask coverage does not guarantee accuracy on the beach.

## Scroll through aligned photos

Use the simple local folder viewer to step through your collected aligned PNGs:

```powershell
coastsnap-align view --images "C:\CoastSnap\results\comparison-accurate-001\aligned_flexglue"
```

Use **Left / Right** or **Previous / Next** to change photos. The current filename
and position in the folder are shown underneath. Photos are fitted to the window
without changing their aspect ratio; aligned photos with matching dimensions
keep the same scale and position between frames. There are no fades/transitions.

The viewer decodes nearby photos on a background thread and caches display-sized
copies. If the next photo is not ready, the current photo and its filename stay
visible until it can be replaced. A corrupt/unreadable file shows an error in
the status line and you can continue to the next photo.

Open each collected method folder separately. The viewer reads image files
directly inside the chosen folder, in natural filename order (2 before 10).
It does not recursively include registration diagnostics from method subfolders.
It only reads your files and requires Tkinter and a desktop display, like the
mask editor; it needs no GPU or additional Python dependencies.

By default it preloads three nearby photos in each direction with a 128 MiB
cache budget. To use a larger buffer:

```powershell
coastsnap-align view --images "C:\CoastSnap\results\comparison-accurate-001\aligned_lightglue" --preload 6 --cache-mb 256
```

The budget applies to decoded display copies; one current frame may exceed it
if the display itself is larger. Background decoding and the displayed Tk image
also need temporary memory. Close the viewer with its window close button or Esc.

## Compare each aligned photo with the target

The separate `compare` command adds a same-position target toggle to the simple
preloading viewer:

```powershell
coastsnap-align compare --target "C:\CoastSnap\target.jpg" --images "C:\CoastSnap\results\comparison-accurate-001\aligned_flexglue"
```

- **Left / Right** or **Previous / Next**: step through the aligned folder.
- **Space** or **Show target**: switch instantly between the current aligned
  photo and the target, at the same scale and canvas position.
- The next photo starts in aligned-photo view. If it is still loading, the
  current display stays visible until it is ready.

The mode label explicitly says **TARGET** or **ALIGNED PHOTO**. The filename and
counter identify the aligned photo being assessed. The target is decoded once
and retained in memory, so switching to it does not require reading it again.
Nearby aligned photos use the same bounded background cache as `view`;
`--preload` and `--cache-mb` are available here too. Resizing the window fits both
images to the same viewport. No files are modified.

Use the original target used for registration. Aligned photos must have the same
EXIF-oriented dimensions as that target; mismatches are reported rather than
silently stretched. A target stored in the chosen image folder is excluded from
the photo sequence. Use the collected `aligned_lightglue` folder to review that
method. The original `view` command remains available for photo-only review.

## Add another registration method

Implement the small [backend protocol](src/coastsnap_align/backends/base.py):

1. `prepare_target(rgb, mask)` caches pair-independent target data and filters target keypoints.
2. `match(source_rgb)` returns a `Matches` object with `(N,2)` source and target points,
   `(N,)` confidence values, detector counts and optional metadata.
3. `synchronize()` waits for accelerator work, or does nothing for CPU methods.

Images are RGB uint8 arrays at working resolution; points must use pixel-center
coordinates in those arrays. The runner handles scaling, final mask checks,
robust geometry, metrics and reporting for every plugin.
Register a factory accepting `RunConfig` in your plugin's `pyproject.toml`:

```toml
[project.entry-points."coastsnap_align.backends"]
my_matcher = "my_package.backend:create_backend"
```

Install that plugin, check `coastsnap-align methods`, and select
`--methods lightglue my_matcher`. Reserved or duplicate backend names are rejected.
Plugin-specific JSON settings can live under
`"backend_options": {"my_matcher": {"setting": "value"}}`; factories read their
own entry from `config.backend_options`. Built-in adapters use the documented
shared fields and do not consume `backend_options`.
See the synthetic test backend in `tests/test_pipeline.py` for a minimal example.

## Verification and upstream projects

The CPU tests use known synthetic transforms and corrupted/empty inputs to verify
transform direction, outlier rejection, resizing coordinates, masks, padding,
quality gates, retained failures and generated artifacts without downloading
neural weights. Run a real inference smoke check on the processing machine:

```bash
python scripts/smoke_matchers.py --device cuda --output results/neural-smoke
```

This creates a textured synthetic image and translated source, runs both neural
backends and evaluates each recovered transform on a separate regular grid.
It is an integration check, not a CoastSnap performance benchmark.

To exercise both matchers through graph construction, two refinement rounds,
mask propagation and final original-image warping on known translation and
projective transforms:

```bash
python scripts/smoke_matchers.py --workflow graph --device cuda --output results/neural-graph-smoke
```

`grid_evaluation.json` evaluates recovered transforms at an independent regular
grid. CPU runs can use `--device cpu --max-image-size 384 --max-keypoints 512
--flex-descriptor-size 384 --no-flex-refine`. Automated graph tests additionally
cover failed direct-anchor matches recovered through neighbours, wrong measured
cycles, disconnected/corrupt files, resizing coordinates and optimizer fallback.

For the separate groupwise workflow, including one unmasked rough pass, two
masked rounds, shared-landmark refinement and held-out multi-view validation:

```bash
python scripts/smoke_matchers.py --workflow groupwise --device cuda --output results/neural-groupwise-smoke
```

Its known-transform grid check compares relative image geometry in the estimated
consensus frame, whose absolute coordinates are arbitrary. Automated tests also
verify the analytic Jacobian, movement of the annotation image, collective gauge,
invariance of mask transfer to a common frame change, conflicting-track handling,
and exclusion of held-out observations from coarse and masked fitting stages.

To exercise full-depth matching, balanced target selection and RoMa refinement:

```bash
python scripts/smoke_matchers.py --device cuda --accuracy-mode accurate --output results/neural-smoke-accurate
```

The smoke script caps working images at 640 pixels and keypoints at 1024 to keep
the integration test manageable. For a smaller CPU refinement check, add
`--device cpu --flex-descriptor-size 384 --flex-refine-size 384`. These overrides
are recorded in its comparison manifest; this is not a measurement of the full
accurate preset's GPU performance.

Adapters follow the upstream [LightGlue](https://github.com/cvg/LightGlue) and
[FlexGlue](https://github.com/cvg/FlexGlue) inference interfaces. Detector/matcher
code and pretrained weights retain their own upstream terms, including the
[DINOv3 license accompanying FlexGlue](https://github.com/cvg/FlexGlue/blob/main/DINOv3_LICENSE.md).
