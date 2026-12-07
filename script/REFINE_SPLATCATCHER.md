# AprilTag-constrained Splatcatcher reconstruction

Run from the repository root in the `3dgs_un` environment:

```bash
conda run --no-capture-output -n 3dgs_un python -m script.refine_splatcatcher \
  --input ../dataset/realworld/<splatcatcher_export> \
  --output outputs/Oct8_test1_tag_refined \
  --tag-sigma-px 0.1
```

The output directory must not already exist and must be outside the input dataset.
The original export is never modified. The example uses stronger tag weighting
than the general default of `--tag-sigma-px 1` because the many feature tracks in
this capture otherwise pull the solution beyond the 3-pixel median tag-error gate.

## Geometry and calibration

- Units are meters, with no output coordinate normalization.
- Origin: tag 0 center. +X: tag 0 to 1. +Y: tag 0 to 3. +Z: outward from the printed face.
- Tag IDs 0, 1, 2, 3 are counterclockwise when viewed from the printed side.
- Centers: `(0,0,0)`, `(0.762,0,0)`, `(0.762,0.762,0)`, `(0,0.762,0)`.
- All four tags are coplanar, with independently estimated print rotations.
- Default family: `tag36h11`. Default detected black-square width: **0.16 m**.
  This corresponds to a 0.20 m total print only when its white margin is one
  cell wide on each side of the standard eight-cell black square. Use
  `--tag-black-width` for a different measured black-square width.
- Every tag must be detected in at least two views with usable baseline for initialization.
- Camera calibration is read from `sparse/0/cameras.bin` (or `.txt`), through each
  image's camera ID. The sample JPEG EXIF does not contain calibration.
- `PINHOLE` and `SIMPLE_PINHOLE` are supported; images must already be undistorted.
  Focal lengths, principal points, image resolution, and pixel orientation remain fixed.

## Processing

1. Detect full-resolution tag corners, refine them to subpixel accuracy, and save overlays.
2. Triangulate tag corners using the supplied poses, align the board with a proper
   similarity transform, then fit camera poses and tag rotations against the board.
3. Extract SIFT features and exhaustively match the images with COLMAP. Each image
   keeps its own exported calibration and ID. Triangulate with fixed current poses.
4. Jointly optimize camera poses, feature points, board print rotations, and the
   global similarity transform relating the iPhone trajectory to the board.
5. Filter inconsistent feature observations, retriangulate using the corrected
   poses, run final constrained optimization, filter again, and validate the model.

The optimizer uses robust reprojection residuals and soft position/rotation priors
relative to the globally aligned iPhone trajectory. It uses exported poses, not raw
IMU or LiDAR measurements. The original untracked cloud is saved separately with
only the global similarity transform; it is excluded from training initialization.

Useful options (see `--help` for all options):

| Option | Default | Meaning |
|---|---:|---|
| `--square-spacing` | 0.762 | Square edge measured between tag centers, meters |
| `--tag-black-width` | 0.16 | Detected tag edge, excluding white margin, meters |
| `--tag-sigma-px` | 1 | Tag residual scale; smaller values give tags more weight |
| `--feature-sigma-px` | 2 | Feature residual scale in original-image pixels |
| `--position-sigma-m` | 0.05 | Soft iPhone camera-position prior scale |
| `--rotation-sigma-deg` | 3 | Soft iPhone camera-rotation prior scale |
| `--max-image-size` | 2000 | Maximum dimension for SIFT extraction only |
| `--max-features` | 4096 | COLMAP SIFT feature limit |
| `--threads` | 8 | COLMAP worker threads |
| `--device` | cpu | `cpu` or `cuda` for COLMAP features/matching |
| `--max-nfev` | 200 | Function evaluation limit per optimization pass |
| `--tag-outlier-px` | 20 | Reject initial tag detections exceeding this maximum corner error |
| `--max-feature-error-px` | 6 | Remove feature observations exceeding this error |
| `--max-tag-median-px` | 3 | Final median tag reprojection acceptance limit |
| `--max-tag-p95-px` | 10 | Final 95th-percentile tag acceptance limit |

Optimization weights are tunable assumptions, not measured sensor uncertainties.
Exhaustive matching scales quadratically with image count; this implementation is
intended for captures of approximately this sample's size, rather than thousands of views.

## Outputs and failures

The training dataset contains:

```text
images/                         Original images, copied without resampling
sparse/0/                       Binary COLMAP cameras, poses, points and tracks
original_cloud_aligned.ply       Original cloud, globally aligned, reference only
report.json                     Scale, residuals, pose corrections, quality checks
settings.json                   Run options, input fingerprint, dependency versions
```

The sibling `<output>.work/` retains detections, annotated JPEGs, the COLMAP
database, intermediate models, and reports. A failed gate or optimizer leaves
diagnostics there and exits nonzero without publishing the output dataset.

Use `--resume` to reuse detections and matches after an interrupted or rejected
run. Optimization weights, geometry, and acceptance settings may change; the
input files, feature settings, and dependency versions must match. Previous reports
are retained. Optimization restarts from the supplied trajectory rather than from
an incomplete solver state. A successfully published output is never overwritten.

Views without tags are constrained by tracked image features and the pose prior.
Any view having neither tags nor surviving feature tracks is explicitly marked
`prior_only` in the report; it is retained, but its pose is not visually verified.

Tested dependencies: Python in `3dgs_un`, NumPy, SciPy, OpenCV 4.13 with `aruco`,
and PyCOLMAP 4.0.3. No separate AprilTag package or `exiftool` is required.

The supplied Oct8 capture passed with the example settings: all 54 cameras,
52,139 tracked points, median tag reprojection error 2.80 pixels (95th percentile
6.44 pixels), and median retained feature reprojection error 0.73 pixels.
The estimated global source-to-meter scale was 0.933104. All cameras had surviving
feature observations, including the three views without detected tags.

```bash
conda run -n 3dgs_un python -m unittest discover \
  -s tests -p test_refine_splatcatcher.py -v
```
