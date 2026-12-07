"""Metric, AprilTag-constrained refinement of a Splatcatcher COLMAP export.

Run with ``conda run -n 3dgs_un python -m script.refine_splatcatcher --help``.
The JPEG pixels and per-image COLMAP calibration are retained unchanged.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import pycolmap
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def stats(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"count": 0, "median": None, "p95": None, "max": None}
    return {"count": int(values.size), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def board_centers(spacing):
    return np.array([[0., 0., 0.], [spacing, 0., 0.],
                     [spacing, spacing, 0.], [0., spacing, 0.]])


def board_corners(spacing, width, yaw):
    # OpenCV's decoded corner order: top-left, top-right, bottom-right, bottom-left.
    local = width / 2 * np.array([[-1., 1., 0.], [1., 1., 0.],
                                 [1., -1., 0.], [-1., -1., 0.]])
    rotations = Rotation.from_rotvec(np.column_stack([np.zeros((4, 2)), yaw])).as_matrix()
    return board_centers(spacing)[:, None] + np.einsum("tij,kj->tki", rotations, local)


def fit_similarity(source, target):
    """Proper (non-reflecting) Umeyama transform, including planar point sets."""
    source, target = np.asarray(source), np.asarray(target)
    a, b = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(a, tol=1e-8) < 2:
        raise ValueError("Tag geometry is degenerate; at least three noncollinear centers are required")
    u, singular, vt = np.linalg.svd(b.T @ a / len(a))
    sign = np.ones(3)
    sign[-1] = np.linalg.det(u @ vt)
    rotation = (u * sign) @ vt
    scale = float(singular @ sign / np.mean(np.sum(a*a, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid source-to-board scale")
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    return np.r_[Rotation.from_matrix(rotation).as_rotvec(), translation, np.log(scale)]


def similarity_parts(sim):
    return Rotation.from_rotvec(sim[:3]).as_matrix(), sim[3:6], np.exp(sim[6])


def transform_points(points, sim):
    q, t, s = similarity_parts(sim)
    return s * np.asarray(points) @ q.T + t


def aligned_poses(source_r, source_c, sim):
    q, _, _ = similarity_parts(sim)
    return source_r @ q.T, transform_points(source_c, sim)


def project(points, rotations, centers, intrinsic):
    camera = np.einsum("nij,nj->ni", rotations, points - centers)
    # Keep residuals finite while a candidate crosses the camera plane.
    z = np.maximum(camera[:, 2], 1e-6)
    uv = camera[:, :2] / z[:, None] * intrinsic[:, :2] + intrinsic[:, 2:]
    return uv, camera[:, 2]


def load_source(root):
    model_path = root / "sparse/0"
    if not model_path.is_dir():
        raise ValueError(f"Missing COLMAP model: {model_path}")
    model = pycolmap.Reconstruction(model_path)
    images = sorted(model.images.values(), key=lambda im: im.name)
    if len(images) < 2:
        raise ValueError("At least two registered images are required")
    rotations, centers, intrinsic = [], [], []
    for im in images:
        name = Path(im.name)
        if name.is_absolute() or ".." in name.parts or any(c in im.name for c in "\n\r"):
            raise ValueError(f"Unsafe image name: {im.name!r}")
        filename = root / "images" / name
        pixels = cv2.imread(str(filename), cv2.IMREAD_GRAYSCALE)
        if pixels is None:
            raise ValueError(f"Cannot read image: {filename}")
        camera = model.cameras[im.camera_id]
        if pixels.shape != (camera.height, camera.width):
            raise ValueError(f"Image dimensions disagree with COLMAP: {im.name}")
        if camera.model.name == "PINHOLE":
            k = camera.params.copy()
        elif camera.model.name == "SIMPLE_PINHOLE":
            f, cx, cy = camera.params
            k = np.array([f, f, cx, cy])
        else:
            raise ValueError(f"Unsupported camera model {camera.model.name}; supply undistorted PINHOLE images")
        pose = im.cam_from_world().matrix()
        rotations.append(pose[:, :3])
        centers.append(-pose[:, :3].T @ pose[:, 3])
        intrinsic.append(k)
    arrays = [np.asarray(a) for a in (rotations, centers, intrinsic)]
    if not all(np.isfinite(a).all() for a in arrays) or np.any(arrays[2][:, :2] <= 0):
        raise ValueError("Nonfinite poses or invalid calibration")
    return model, images, *arrays


def detect_tags(root, images, work):
    cache = work / "detections.json"
    if cache.exists():
        return json.loads(cache.read_text())
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
    detections = []
    overlay_dir = work / "detections"
    overlay_dir.mkdir(exist_ok=True)
    for i, im in enumerate(images):
        gray = cv2.imread(str(root / "images" / im.name), cv2.IMREAD_GRAYSCALE)
        corners, ids, _ = detector.detectMarkers(gray)
        ids = [] if ids is None else ids.ravel().tolist()
        relevant = [tag for tag in ids if tag in range(4)]
        if len(relevant) != len(set(relevant)):
            raise ValueError(f"Duplicate board tag ID in {im.name}")
        preview = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        for tag, pixels in zip(ids, corners):
            if tag not in range(4):
                continue
            detections.append({"image": i, "name": im.name, "tag": tag,
                               "corners": pixels.reshape(4, 2).tolist()})
            cv2.aruco.drawDetectedMarkers(preview, [pixels], np.array([[tag]], dtype=np.int32))
        ratio = min(1., 1200. / max(preview.shape[:2]))
        cv2.imwrite(str(overlay_dir / f"{i:04d}.jpg"), cv2.resize(preview, None, fx=ratio, fy=ratio))
    save_json(cache, detections)
    return detections


def ray_intersection(pixels, indices, rotations, centers, intrinsic):
    uv = (pixels - intrinsic[indices, 2:]) / intrinsic[indices, :2]
    rays = np.einsum("nji,nj->ni", rotations[indices], np.c_[uv, np.ones(len(uv))])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    perpendicular = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    weights = np.ones(len(rays))
    for _ in range(8):
        lhs = np.einsum("n,nij->ij", weights, perpendicular)
        if np.linalg.cond(lhs) > 1e8:
            raise ValueError("Insufficient camera baseline for AprilTag triangulation")
        rhs = np.einsum("n,nij,nj->i", weights, perpendicular, centers[indices])
        point = np.linalg.solve(lhs, rhs)
        error = np.linalg.norm(np.einsum("nij,nj->ni", perpendicular, point - centers[indices]), axis=1)
        cutoff = max(1e-6, 2.5 * float(np.median(error)))
        weights = np.minimum(1., cutoff / np.maximum(error, 1e-12))
    return point


def initialize(detections, source_r, source_c, intrinsic, spacing, width):
    corners = np.empty((4, 4, 3))
    for tag in range(4):
        observations = [d for d in detections if d["tag"] == tag]
        if len(observations) < 2:
            raise ValueError(f"Tag {tag} needs detections from at least two distinct views")
        indices = np.array([d["image"] for d in observations])
        pixels = np.array([d["corners"] for d in observations])
        for k in range(4):
            corners[tag, k] = ray_intersection(pixels[:, k], indices, source_r, source_c, intrinsic)
    sim = fit_similarity(corners.mean(1), board_centers(spacing))
    world_corners = transform_points(corners.reshape(-1, 3), sim).reshape(4, 4, 3)
    x_direction = (world_corners[:, 1] + world_corners[:, 2] - world_corners[:, 0] - world_corners[:, 3]) / 2
    yaw = np.arctan2(x_direction[:, 1], x_direction[:, 0])
    # Decoded corner winding must agree with the prescribed outward board normal.
    normals = np.cross(world_corners[:, 1] - world_corners[:, 0],
                       world_corners[:, 0] - world_corners[:, 3])
    if np.any(normals[:, 2] <= 0):
        raise ValueError("Tag winding disagrees with CCW board layout; check IDs and printed-side convention")
    rotations, centers = aligned_poses(source_r, source_c, sim)
    return rotations, centers, sim, yaw, {
        "triangulated_centers_m": world_corners.mean(1).tolist(),
        "triangulated_black_widths_m": np.linalg.norm(world_corners[:, 1] - world_corners[:, 0], axis=1).tolist(),
        "prescribed_black_width_m": width,
    }


class JointProblem:
    """Sparse BA with a metric board and a floating Sim(3) iPhone pose prior."""

    def __init__(self, source_r, source_c, intrinsic, detections, spacing, width,
                 feature_images=None, feature_points=None, feature_pixels=None,
                 tag_sigma=1., feature_sigma=2., position_sigma=.05, rotation_sigma=3.):
        self.source_r, self.source_c, self.k = source_r, source_c, intrinsic
        self.n = len(source_c)
        self.spacing, self.width = spacing, width
        self.ti = np.repeat([d["image"] for d in detections], 4).astype(int)
        self.tt = np.repeat([d["tag"] for d in detections], 4).astype(int)
        self.tc = np.tile(np.arange(4), len(detections))
        self.uv = np.array([d["corners"] for d in detections]).reshape(-1, 2)
        self.fi = np.asarray([] if feature_images is None else feature_images, dtype=int)
        self.fp = np.asarray([] if feature_points is None else feature_points, dtype=int)
        self.fuv = np.asarray([] if feature_pixels is None else feature_pixels).reshape(-1, 2)
        self.m = int(self.fp.max()) + 1 if len(self.fp) else 0
        self.tag_sigma, self.feature_sigma = tag_sigma, feature_sigma
        self.position_sigma = position_sigma
        self.rotation_sigma = np.deg2rad(rotation_sigma)

    def pack(self, rotations, centers, points, sim, yaw):
        return np.r_[np.c_[Rotation.from_matrix(rotations).as_rotvec(), centers].ravel(),
                     np.asarray(points).ravel(), sim, yaw]

    def unpack(self, x):
        pose = x[:6*self.n].reshape(self.n, 6)
        points = x[6*self.n:6*self.n+3*self.m].reshape(self.m, 3)
        return Rotation.from_rotvec(pose[:, :3]).as_matrix(), pose[:, 3:], points, x[-11:-4], x[-4:]

    def errors(self, x):
        r, c, points, sim, yaw = self.unpack(x)
        board = board_corners(self.spacing, self.width, yaw)
        tuv, tz = project(board[self.tt, self.tc], r[self.ti], c[self.ti], self.k[self.ti])
        fuv, fz = project(points[self.fp], r[self.fi], c[self.fi], self.k[self.fi])
        pr, pc = aligned_poses(self.source_r, self.source_c, sim)
        rotation_error = Rotation.from_matrix(r @ np.transpose(pr, (0, 2, 1))).as_rotvec()
        return tuv-self.uv, fuv-self.fuv, c-pc, rotation_error, tz, fz

    def residual(self, x):
        tag, feature, position, rotation, _, _ = self.errors(x)
        return np.r_[tag.ravel()/self.tag_sigma, feature.ravel()/self.feature_sigma,
                     position.ravel()/self.position_sigma, rotation.ravel()/self.rotation_sigma]

    def sparsity(self):
        nt, nf = len(self.ti), len(self.fi)
        columns = self.n*6 + self.m*3 + 11
        jac = lil_matrix((2*(nt+nf)+6*self.n, columns), dtype=np.int8)
        for j, (im, tag) in enumerate(zip(self.ti, self.tt)):
            jac[2*j:2*j+2, 6*im:6*im+6] = 1
            jac[2*j:2*j+2, columns-4+tag] = 1
        for j, (im, point) in enumerate(zip(self.fi, self.fp)):
            row = 2*(nt+j)
            jac[row:row+2, 6*im:6*im+6] = 1
            col = 6*self.n + 3*point
            jac[row:row+2, col:col+3] = 1
        start = 2*(nt+nf)
        for im in range(self.n):
            for row in (start+3*im, start+3*self.n+3*im):
                jac[row:row+3, 6*im:6*im+6] = 1
                jac[row:row+3, columns-11:columns-4] = 1
        return jac.tocsr()

    def solve(self, x, max_nfev, label):
        print(f"[{label}] {self.n} cameras, {self.m} points, {len(self.ti)} tag corners, {len(self.fi)} feature observations", flush=True)
        before = self.summary(x)
        result = least_squares(self.residual, x, jac_sparsity=self.sparsity(),
                               method="trf", tr_solver="lsmr", x_scale="jac",
                               loss="soft_l1", f_scale=2., max_nfev=max_nfev,
                               ftol=1e-5, xtol=1e-6, gtol=1e-5, verbose=1)
        if result.status < 0 or not np.isfinite(result.x).all():
            raise ValueError(f"{label} optimization failed: {result.message}")
        report = {"before": before, "after": self.summary(result.x),
                  "success": bool(result.success), "message": result.message,
                  "nfev": result.nfev, "cost": result.cost, "optimality": result.optimality}
        print(f"[{label}] tag errors {report['after']['tag_px']}; feature errors {report['after']['feature_px']}", flush=True)
        return result.x, report

    def summary(self, x):
        tag, feature, position, rotation, tz, fz = self.errors(x)
        return {"tag_px": stats(np.linalg.norm(tag, axis=1)),
                "feature_px": stats(np.linalg.norm(feature, axis=1)),
                "position_correction_m": stats(np.linalg.norm(position, axis=1)),
                "rotation_correction_deg": stats(np.rad2deg(np.linalg.norm(rotation, axis=1))),
                "tag_nonpositive_depth": int(np.sum(tz <= 0)),
                "feature_nonpositive_depth": int(np.sum(fz <= 0))}


def write_pose_model(destination, source, images, rotations, centers):
    destination.mkdir(parents=True, exist_ok=True)
    lines = []
    for camera in source.cameras.values():
        lines.append(f"{camera.camera_id} {camera.model.name} {camera.width} {camera.height} " +
                     " ".join(format(v, ".17g") for v in camera.params) + "\n")
    (destination / "cameras.txt").write_text("".join(lines))
    lines = []
    for im, r, c in zip(images, rotations, centers):
        q = Rotation.from_matrix(r).as_quat()
        values = [q[3], *q[:3], *(-r@c)]
        lines.append(f"{im.image_id} " + " ".join(format(v, ".17g") for v in values) +
                     f" {im.camera_id} {im.name}\n\n")
    (destination / "images.txt").write_text("".join(lines))
    (destination / "points3D.txt").write_text("")
    return pycolmap.Reconstruction(destination)


def build_database(root, work, source, images, args):
    path = work / "database.db"
    if (work / "matching_complete.json").exists():
        return path
    with pycolmap.Database.open(path) as db:
        if not db.num_images():
            for camera in source.cameras.values():
                db.write_camera(camera, use_camera_id=True)
            for im in images:
                db.write_image(pycolmap.Image(name=im.name, camera_id=im.camera_id,
                                              image_id=im.image_id), use_image_id=True)
    device = pycolmap.Device.cuda if args.device == "cuda" else pycolmap.Device.cpu
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = args.max_image_size
    extraction.sift.max_num_features = args.max_features
    extraction.num_threads = args.threads
    extraction.use_gpu = args.device == "cuda"
    print("[features] Extracting SIFT with each image's supplied intrinsics", flush=True)
    pycolmap.extract_features(path, root / "images", image_names=[im.name for im in images],
                              extraction_options=extraction, device=device)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = args.threads
    matching.use_gpu = args.device == "cuda"
    print("[matching] Exhaustive matching and geometric verification", flush=True)
    pycolmap.match_exhaustive(path, matching_options=matching, device=device)
    save_json(work / "matching_complete.json", {"complete": True})
    return path


def triangulate(root, work, database, source, images, rotations, centers, label, args):
    model = write_pose_model(work / (label + "_input"), source, images, rotations, centers)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = args.threads
    opts.fix_existing_frames = True
    opts.mapper.fix_existing_frames = True
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_refine_sensor_from_rig = False
    opts.triangulation.ignore_two_view_tracks = False
    opts.triangulation.min_angle = 1.5
    target = work / label
    target.mkdir(exist_ok=True)
    print(f"[{label}] Triangulating with fixed camera poses", flush=True)
    model = pycolmap.triangulate_points(model, database, root / "images", target,
                                        clear_points=True, options=opts, refine_intrinsics=False)
    if model.num_points3D() == 0:
        raise ValueError("Triangulation produced zero points; inspect feature overlap and initial poses")
    for im, r, c in zip(images, rotations, centers):
        if im.image_id not in model.images:
            raise ValueError(f"Triangulation lost input view {im.name}")
        np.testing.assert_allclose(model.images[im.image_id].cam_from_world().matrix(),
                                   np.c_[r, -r@c], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(model.cameras[im.camera_id].params, source.cameras[im.camera_id].params)
    return model


def feature_arrays(model, images):
    image_index = {im.image_id: i for i, im in enumerate(images)}
    point_ids = sorted(model.points3D.keys())
    points, fi, fp, uv = [], [], [], []
    for j, pid in enumerate(point_ids):
        p = model.points3D[pid]
        points.append(p.xyz)
        for e in p.track.elements:
            fi.append(image_index[e.image_id])
            fp.append(j)
            uv.append(model.images[e.image_id].points2D[e.point2D_idx].xy)
    return point_ids, np.asarray(points), np.asarray(fi), np.asarray(fp), np.asarray(uv)


def apply_solution(model, images, point_ids, rotations, centers, points):
    for im, r, c in zip(images, rotations, centers):
        frame = model.frames[model.images[im.image_id].frame_id]
        frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(r), -r@c)
    for pid, xyz in zip(point_ids, points):
        model.points3D[pid].xyz = xyz


def filter_points(model, images, intrinsic, max_error=6.):
    index = {im.image_id: i for i, im in enumerate(images)}
    removed = 0
    for pid in list(model.points3D.keys()):
        if pid not in model.points3D:
            continue
        point = model.points3D[pid]
        bad = []
        for e in point.track.elements:
            im = model.images[e.image_id]
            xyz = im.cam_from_world() * point.xyz
            k = intrinsic[index[e.image_id]]
            error = np.linalg.norm(xyz[:2] / max(xyz[2], 1e-6) * k[:2] + k[2:] - im.points2D[e.point2D_idx].xy)
            if xyz[2] <= 0 or not np.isfinite(error) or error > max_error:
                bad.append((e.image_id, e.point2D_idx))
        for image_id, idx in bad:
            if pid in model.points3D:
                model.delete_observation(image_id, idx)
                removed += 1
    model.update_point_3d_errors()
    return removed


def validate_model(model, source, images):
    if not model.num_points3D():
        raise ValueError("No valid training points remain")
    if set(model.images.keys()) != {im.image_id for im in images}:
        raise ValueError("Output does not preserve all input views")
    for im in images:
        out = model.images[im.image_id]
        original = source.cameras[im.camera_id]
        camera = model.cameras[out.camera_id]
        if out.name != im.name or out.camera_id != im.camera_id or camera.model != original.model:
            raise ValueError("Output changed image/calibration associations")
        np.testing.assert_array_equal(camera.params, original.params)
        if (camera.width, camera.height) != (original.width, original.height):
            raise ValueError("Output changed image dimensions")
        if not np.isfinite(out.cam_from_world().matrix()).all():
            raise ValueError("Nonfinite output pose")
        for idx, obs in enumerate(out.points2D):
            if obs.has_point3D():
                p = model.points3D[obs.point3D_id]
                if not any(e.image_id == out.image_id and e.point2D_idx == idx for e in p.track.elements):
                    raise ValueError("Nonreciprocal image observation")
    for pid, point in model.points3D.items():
        if len(point.track.elements) < 2 or not np.isfinite(point.xyz).all() or not np.isfinite(point.error):
            raise ValueError("Invalid output point")
        for e in point.track.elements:
            im = model.images[e.image_id]
            if im.points2D[e.point2D_idx].point3D_id != pid or (im.cam_from_world()*point.xyz)[2] <= 0:
                raise ValueError("Invalid point track or negative depth")


def make_problem(sr, sc, k, detections, args, features=None):
    kwargs = {} if features is None else dict(feature_images=features[0], feature_points=features[1], feature_pixels=features[2])
    return JointProblem(sr, sc, k, detections, args.square_spacing, args.tag_black_width,
                        tag_sigma=args.tag_sigma_px, feature_sigma=args.feature_sigma_px,
                        position_sigma=args.position_sigma_m, rotation_sigma=args.rotation_sigma_deg, **kwargs)


def run(args):
    root, output = args.input.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Output must be outside the input dataset")
    if output.exists():
        raise ValueError(f"Output already exists; choose a new directory: {output}")
    work = output.with_name(output.name + ".work")
    if work.exists() and not args.resume:
        raise ValueError(f"Work directory exists: {work}; use --resume with identical options")
    work.mkdir(parents=True, exist_ok=True)
    source, images, sr, sc, k = load_source(root)
    fingerprint = hashlib.sha256()
    for folder in (root / "sparse/0", root / "images"):
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                fingerprint.update(str((str(f.relative_to(root)), f.stat().st_size, f.stat().st_mtime_ns)).encode())
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items() if key != "resume"}
    manifest = {"input_fingerprint": fingerprint.hexdigest(), "settings": settings,
                "pycolmap": pycolmap.__version__, "opencv": cv2.__version__}
    manifest_path = work / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        # Detection/matching caches do not depend on optimization weights or gates.
        cache_keys = ("input", "max_image_size", "max_features", "device", "threads")
        if (previous["input_fingerprint"] != manifest["input_fingerprint"] or
                previous["pycolmap"] != manifest["pycolmap"] or
                previous["opencv"] != manifest["opencv"] or
                any(previous["settings"][key] != settings[key] for key in cache_keys)):
            raise ValueError("Resume input or feature settings differ from the existing work directory")
        if (work / "report.json").exists():
            shutil.copy2(work / "report.json", work / f"report_previous_{time.time_ns()}.json")
    save_json(manifest_path, manifest)
    report = {"status": "running", "input": str(root), "output": str(output), "stages": {}}
    report_path = work / "report.json"
    start = time.monotonic()
    try:
        detections = detect_tags(root, images, work)
        r, c, sim, yaw, initial = initialize(detections, sr, sc, k, args.square_spacing, args.tag_black_width)
        report["initial_geometry"] = initial
        save_json(report_path, report)
        print(f"[tags] {len(detections)} detections in {len(set(d['image'] for d in detections))}/{len(images)} images; initial scale {np.exp(sim[6]):.6f}", flush=True)
        problem = make_problem(sr, sc, k, detections, args)
        x, report["stages"]["tags"] = problem.solve(problem.pack(r, c, [], sim, yaw), args.max_nfev, "tags")
        r, c, _, sim, yaw = problem.unpack(x)
        # Reject entire detections, never relabel or permute decoded corners.
        tag_error = np.linalg.norm(problem.errors(x)[0], axis=1).reshape(-1, 4)
        keep = np.max(tag_error, axis=1) <= args.tag_outlier_px
        report["rejected_detections"] = [{"name": d["name"], "tag": d["tag"], "max_error_px": float(e.max())}
                                          for d, e, ok in zip(detections, tag_error, keep) if not ok]
        detections = [d for d, ok in zip(detections, keep) if ok]
        if any(sum(d["tag"] == t for d in detections) < 2 for t in range(4)):
            raise ValueError("Insufficient consistent detections after outlier rejection; check board dimensions/layout")
        if not keep.all():
            problem = make_problem(sr, sc, k, detections, args)
            x, report["stages"]["tags_inliers"] = problem.solve(problem.pack(r, c, [], sim, yaw), args.max_nfev, "tags_inliers")
            r, c, _, sim, yaw = problem.unpack(x)
        save_json(report_path, report)
        database = build_database(root, work, source, images, args)
        for label in ("joint", "final"):
            model = triangulate(root, work, database, source, images, r, c, label+"_triangulation", args)
            point_ids, points, fi, fp, uv = feature_arrays(model, images)
            problem = make_problem(sr, sc, k, detections, args, (fi, fp, uv))
            x, report["stages"][label] = problem.solve(problem.pack(r, c, points, sim, yaw), args.max_nfev, label)
            r, c, points, sim, yaw = problem.unpack(x)
            apply_solution(model, images, point_ids, r, c, points)
            report["stages"][label]["removed_observations"] = filter_points(model, images, k, args.max_feature_error_px)
            model.write_binary(work / (label+"_triangulation"))
            save_json(report_path, report)
        validate_model(model, source, images)
        tag_errors = np.linalg.norm(problem.errors(x)[0], axis=1)
        report["final_tag_errors_px"] = stats(tag_errors)
        _, final_points, final_fi, final_fp, final_uv = feature_arrays(model, images)
        final_projection, _ = project(final_points[final_fp], r[final_fi], c[final_fi], k[final_fi])
        report["final_feature_errors_px"] = stats(np.linalg.norm(final_projection-final_uv, axis=1))
        if np.any(problem.errors(x)[4] <= 0):
            raise ValueError("Tag observations project behind cameras")
        if np.median(tag_errors) > args.max_tag_median_px or np.percentile(tag_errors, 95) > args.max_tag_p95_px:
            raise ValueError("Tag reprojection quality gate failed; inspect report and board measurements")
        if not report["stages"]["final"]["success"]:
            raise ValueError("Final optimization did not converge; increase --max-nfev and use a new output directory")
        q, trans, scale = similarity_parts(sim)
        pr, pc = aligned_poses(sr, sc, sim)
        angle = np.rad2deg(Rotation.from_matrix(r @ np.transpose(pr, (0, 2, 1))).magnitude())
        tag_counts = np.bincount([d["image"] for d in detections], minlength=len(images))
        report.update({"status": "validated", "units": "meters", "world_axes": "+X: tag 0 to 1; +Y: tag 0 to 3; +Z: printed-side normal",
                       "tag_centers_m": board_centers(args.square_spacing).tolist(), "tag_black_width_m": args.tag_black_width,
                       "tag_yaw_deg": np.rad2deg(yaw).tolist(), "num_images": len(images), "num_points": model.num_points3D(),
                       "similarity": {"convention": "world_point = scale * rotation @ source_point + translation", "scale": float(scale), "rotation": q.tolist(), "translation": trans.tolist()},
                       "cameras": [{"name": im.name, "tag_count": int(tag_counts[i]), "tracked_points": model.images[im.image_id].num_points3D,
                                    "prior_only": bool(tag_counts[i] == 0 and model.images[im.image_id].num_points3D == 0),
                                    "position_correction_m": float(np.linalg.norm(c[i]-pc[i])), "rotation_correction_deg": float(angle[i])}
                                   for i, im in enumerate(images)]})
        # Stage publication in the work directory; input is never modified.
        staging = work / "dataset"
        staging.mkdir(exist_ok=True)
        sparse = staging / "sparse/0"
        sparse.mkdir(parents=True, exist_ok=True)
        model.write_binary(sparse)
        reloaded = pycolmap.Reconstruction(sparse)
        validate_model(reloaded, source, images)
        from src.utils.colmap_utils import parse_colmap_pts
        parse_colmap_pts(reloaded)
        for im in images:
            target = staging / "images" / im.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / "images" / im.name, target)
        # The untracked LiDAR cloud receives only a global Sim(3), not camera-local deformation.
        for point in source.points3D.values():
            point.xyz = transform_points(point.xyz[None], sim)[0]
        source.export_PLY(staging / "original_cloud_aligned.ply")
        report["elapsed_seconds"] = time.monotonic() - start
        report["status"] = "training_ready"
        save_json(report_path, report)
        save_json(staging / "report.json", report)
        save_json(staging / "settings.json", manifest)
        os.rename(staging, output)
        print(f"[complete] {output}: {model.num_images()} images, {model.num_points3D()} tracked points", flush=True)
        return report
    except Exception as exc:
        report.update(status="failed", error=str(exc), elapsed_seconds=time.monotonic()-start)
        save_json(report_path, report)
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true", help="Reuse compatible detections/features; optimization weights and gates may change")
    p.add_argument("--tag-black-width", type=float, default=.16, help="Detected black-square width in meters, excluding white margin")
    p.add_argument("--square-spacing", type=float, default=.762, help="Tag-center spacing in meters (30 inches)")
    p.add_argument("--tag-sigma-px", type=float, default=1.)
    p.add_argument("--feature-sigma-px", type=float, default=2.)
    p.add_argument("--position-sigma-m", type=float, default=.05)
    p.add_argument("--rotation-sigma-deg", type=float, default=3.)
    p.add_argument("--max-features", type=int, default=4096)
    p.add_argument("--max-image-size", type=int, default=2000)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--max-nfev", type=int, default=200)
    p.add_argument("--tag-outlier-px", type=float, default=20.)
    p.add_argument("--max-feature-error-px", type=float, default=6.)
    p.add_argument("--max-tag-median-px", type=float, default=3.)
    p.add_argument("--max-tag-p95-px", type=float, default=10.)
    return p


def main():
    p = parser()
    args = p.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and (not math.isfinite(value) or value <= 0):
            p.error(f"--{key.replace('_', '-')} must be positive and finite")
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
