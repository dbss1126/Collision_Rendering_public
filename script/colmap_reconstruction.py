"""Reconstruct image features with COLMAP while keeping rendered cameras fixed."""

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile

import numpy as np


STAGES = ("feature_extractor", "exhaustive_matcher", "point_triangulator")
MIN_FEATURES = 15
MIN_MATCHES = 15


def reconstruction_options(intrinsic, use_gpu):
    """Explicit COLMAP options shared by execution and dataset metadata."""
    return {
        "feature_extractor": {
            "ImageReader.single_camera": 1,
            "ImageReader.camera_model": "PINHOLE",
            "ImageReader.camera_params": ",".join(
                format(x, ".17g") for x in _intrinsics(intrinsic)),
            "SiftExtraction.use_gpu": int(use_gpu),
        },
        "exhaustive_matcher": {"SiftMatching.use_gpu": int(use_gpu)},
        "point_triangulator": {
            "refine_intrinsics": 0,
            "Mapper.fix_existing_images": 1,
            "Mapper.ba_refine_focal_length": 0,
            "Mapper.ba_refine_principal_point": 0,
            "Mapper.ba_refine_extra_params": 0,
            "Mapper.tri_ignore_two_view_tracks": 0,
        },
    }


def _option_arguments(options):
    return [item for name, value in options.items() for item in (f"--{name}", value)]


def check_colmap(executable="colmap"):
    resolved = shutil.which(str(executable))
    if resolved is None:
        raise RuntimeError(f"COLMAP executable not found: {executable}")
    for stage in STAGES:
        result = subprocess.run([resolved, stage, "-h"], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"COLMAP command unavailable: {stage}\n{result.stdout}{result.stderr}")
    return resolved


def _run(executable, stage, arguments, workspace):
    command = [str(executable), stage, *map(str, arguments)]
    log_path = workspace / f"{stage}.log"
    print(f"[COLMAP] {stage}; log: {log_path}", flush=True)
    with log_path.open("w") as log:
        log.write(json.dumps(command) + "\n")
        log.flush()
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            tail = log_path.read_text(errors="replace")[-4000:]
            raise RuntimeError(f"COLMAP {stage} failed; see {log_path}\n{tail}") from exc


def _intrinsics(intrinsic):
    k = np.asarray(intrinsic.intrinsic_matrix)
    return np.array([k[0, 0], k[1, 1], k[0, 2], k[1, 2]])


def write_initial_model(database, destination, intrinsic, cameras, image_names):
    """Use database IDs, never assume extraction preserves input ordering."""
    import pycolmap

    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        rows = db.execute("SELECT image_id, name, camera_id FROM images").fetchall()
        camera_rows = db.execute("SELECT camera_id, model, width, height, params FROM cameras").fetchall()
    by_name = {name: (image_id, camera_id) for image_id, name, camera_id in rows}
    if set(by_name) != set(image_names):
        raise ValueError("COLMAP database image names do not match the rendered images")
    params = _intrinsics(intrinsic)
    if len(camera_rows) != 1:
        raise ValueError("Expected one shared COLMAP camera")
    camera_id, model_id, width, height, blob = camera_rows[0]
    if model_id != 1 or (width, height) != (intrinsic.width, intrinsic.height):
        raise ValueError("COLMAP database camera does not match rendering calibration")
    np.testing.assert_allclose(np.frombuffer(blob, dtype=np.float64), params, rtol=0, atol=1e-10)
    destination.mkdir(parents=True)
    (destination / "cameras.txt").write_text(
        f"{camera_id} PINHOLE {width} {height} " + " ".join(format(x, ".17g") for x in params) + "\n")
    lines = {}
    for name, pose in zip(image_names, cameras):
        image_id, assigned_camera = by_name[name]
        if assigned_camera != camera_id:
            raise ValueError("Image references an unexpected camera")
        matrix = np.asarray(pose.w2c)
        # pycolmap exposes quaternion coefficients in xyzw order.
        xyzw = pycolmap.Rotation3d(matrix[:3, :3]).quat
        values = [xyzw[3], *xyzw[:3], *matrix[:3, 3]]
        lines[image_id] = f"{image_id} " + " ".join(format(x, ".17g") for x in values) + f" {camera_id} {name}\n\n"
    (destination / "images.txt").write_text("".join(lines.values()))
    (destination / "points3D.txt").write_text("")
    return lines


def validate_model(model, intrinsic, cameras, image_names):
    if model.num_points3D() == 0:
        raise ValueError("COLMAP reconstructed zero points; check image texture, overlap, and matching logs")
    expected = dict(zip(image_names, cameras))
    if {image.name for image in model.images.values()} != set(expected):
        raise ValueError("COLMAP reconstruction does not contain all rendered views")
    for image in model.images.values():
        camera = model.cameras[image.camera_id]
        if camera.model.name != "PINHOLE" or (camera.width, camera.height) != (intrinsic.width, intrinsic.height):
            raise ValueError("COLMAP changed the camera model or image dimensions")
        np.testing.assert_allclose(camera.params, _intrinsics(intrinsic), atol=1e-8, rtol=0)
        np.testing.assert_allclose(image.cam_from_world().matrix(), expected[image.name].w2c[:3], atol=1e-8, rtol=0)
        for idx, observation in enumerate(image.points2D):
            if observation.has_point3D():
                point = model.points3D[observation.point3D_id]
                if not any(e.image_id == image.image_id and e.point2D_idx == idx for e in point.track.elements):
                    raise ValueError("COLMAP observation has no reciprocal track")
    for point_id, point in model.points3D.items():
        if not np.isfinite(point.xyz).all() or not np.isfinite(point.error) or len(point.track.elements) < 2:
            raise ValueError("Invalid triangulated COLMAP point")
        for element in point.track.elements:
            image = model.images[element.image_id]
            if image.points2D[element.point2D_idx].point3D_id != point_id:
                raise ValueError("COLMAP track has no reciprocal observation")


def _publish(model, destination):
    """Prepare a complete directory before replacing any previous model."""
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-new-", dir=destination.parent))
    backup = staging.with_name(staging.name + "-previous")
    try:
        if destination.exists():
            shutil.copytree(destination, staging, dirs_exist_ok=True)
        for stem in ("cameras", "images", "points3D", "rigs", "frames"):
            for extension in ("txt", "bin"):
                (staging / f"{stem}.{extension}").unlink(missing_ok=True)
        model.write_binary(staging)
        if destination.exists():
            os.rename(destination, backup)
        try:
            os.rename(staging, destination)
        except OSError:
            if backup.exists():
                os.rename(backup, destination)
            raise
        if backup.exists():
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def reconstruct_colmap(*, output_dir, sparse_dir, intrinsic, cameras, image_names,
                       executable="colmap", use_gpu=1):
    import pycolmap

    if len(cameras) != len(image_names) or len(image_names) < 2:
        raise ValueError("COLMAP requires at least two images with matching camera poses")
    if len(set(image_names)) != len(image_names):
        raise ValueError("Rendered image names must be unique")
    output_dir = Path(output_dir).resolve()
    image_dir = output_dir / "images"
    for name in image_names:
        if Path(name).is_absolute() or ".." in Path(name).parts or "\n" in name or "\r" in name:
            raise ValueError(f"Invalid rendered image name: {name!r}")
        if not (image_dir / name).is_file():
            raise FileNotFoundError(image_dir / name)
    executable = check_colmap(executable)
    workspace_root = output_dir / "colmap"
    workspace_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="run-", dir=workspace_root))
    database = workspace / "database.db"
    image_list = workspace / "image_list.txt"
    image_list.write_text("\n".join(image_names) + "\n")
    common = ["--database_path", database]
    options = reconstruction_options(intrinsic, use_gpu)
    _run(executable, "feature_extractor", [*common, "--image_path", image_dir,
         "--image_list_path", image_list,
         *_option_arguments(options["feature_extractor"])], workspace)
    initial = workspace / "initial"
    initial_lines = write_initial_model(database, initial, intrinsic, cameras, image_names)
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        usable_images = db.execute(
            "SELECT COUNT(*) FROM keypoints WHERE rows >= ?", (MIN_FEATURES,)).fetchone()[0]
    if usable_images < 2:
        raise ValueError(f"COLMAP reconstructed zero points: fewer than two images have enough features; see {workspace}")
    _run(executable, "exhaustive_matcher", [
        *common, *_option_arguments(options["exhaustive_matcher"])], workspace)
    # 3.10's ObservationManager crashes if a registered image is absent from
    # its verified-match graph. Keep the complete initial model, triangulate
    # only connected views, and restore all other views below.
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        pairs = db.execute(
            "SELECT pair_id FROM two_view_geometries WHERE rows >= ? AND config != 0",
            (MIN_MATCHES,),
        ).fetchall()
    connected = set()
    for (pair_id,) in pairs:
        first, second = divmod(pair_id, 2147483647)
        connected.update((first, second))
    connected.intersection_update(initial_lines)
    if len(connected) < 2:
        raise ValueError(f"COLMAP reconstructed zero points: no verified image pairs; see {workspace}")
    triangulation_input = workspace / "triangulation_input"
    shutil.copytree(initial, triangulation_input)
    (triangulation_input / "images.txt").write_text(
        "".join(initial_lines[i] for i in sorted(connected)))
    triangulated = workspace / "triangulated"
    triangulated.mkdir()
    _run(executable, "point_triangulator", [*common, "--image_path", image_dir,
         "--input_path", triangulation_input, "--output_path", triangulated,
         *_option_arguments(options["point_triangulator"])], workspace)
    model = pycolmap.Reconstruction(triangulated)
    missing = set(initial_lines) - set(model.images.keys())
    if missing:
        # Reload a legacy text model to create frames/rigs for all views consistently.
        restored = workspace / "restored"
        restored.mkdir()
        model.write_text(restored)
        for stem in ("rigs", "frames"):
            (restored / f"{stem}.txt").unlink(missing_ok=True)
        shutil.copyfile(initial / "cameras.txt", restored / "cameras.txt")
        with (restored / "images.txt").open("a") as stream:
            stream.write("\n" + "".join(initial_lines[i] for i in sorted(missing)))
        model = pycolmap.Reconstruction(restored)
    validate_model(model, intrinsic, cameras, image_names)
    _publish(model, sparse_dir)
    empty = sum(image.num_points3D == 0 for image in model.images.values())
    print(f"[COLMAP] Saved {model.num_points3D()} points, {model.num_images()} views "
          f"({empty} without observations) to {sparse_dir}; workspace: {workspace}")
    return model
