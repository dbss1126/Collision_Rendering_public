"""Brute-force grid evaluation of a collision checker against a GT mesh.

Shared by the conservativeness tests and curves of every collision method:
the query grid, ground-truth labels, checker builders, reports, and viewer.
Native (CUDA) dependencies are imported only by the builders that need them.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import trimesh
from tqdm import tqdm
import yaml

from robot_collision.conservativeness import (
    classification_error_masks,
    confusion_metrics,
    estimated_negative_surface_distance_report,
    estimated_positive_surface_distance_report,
    false_positive_surface_distance_report,
    load_ground_truth_mesh,
    mesh_sphere_collisions,
    o3d,
    save_estimated_distance_comparison_violinplot,
    validate_watertight_components,
)


# ── command line ──────────────────────────────────────────────────────

def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def add_grid_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by every grid test and curve."""
    parser.add_argument(
        "--sphere-radius", type=positive_float, required=True,
        help="Collision sphere radius in scene units")
    parser.add_argument(
        "--grid-resolution", type=positive_float, required=True,
        help="Spacing of the brute-force XYZ grid in scene units")
    parser.add_argument(
        "--grid-min", nargs=3, type=float, metavar=("X", "Y", "Z"),
        help="Optional grid minimum; must be paired with --grid-max")
    parser.add_argument(
        "--grid-max", nargs=3, type=float, metavar=("X", "Y", "Z"),
        help="Optional grid maximum; must be paired with --grid-min")
    parser.add_argument(
        "--max-grid-points", type=int, default=2_000_000,
        help="Safety cap; 0 disables the cap (default: 2000000)")
    parser.add_argument(
        "--mesh-chunk-size", type=int, default=100_000,
        help="Points per GT mesh proximity batch (default: 100000)")
    parser.add_argument(
        "--gt-backend", choices=("auto", "open3d", "trimesh"), default="auto",
        help=("GT triangle-distance backend; auto prefers memory-efficient "
              "Open3D (default: auto)"))
    parser.add_argument(
        "--progress-every", type=int, default=100,
        help=("Minimum estimated-collision tqdm update interval in queries; "
              "0 disables the bar (default: 100)"))


def validate_grid_arguments(parser: argparse.ArgumentParser, args) -> None:
    if (args.grid_min is None) != (args.grid_max is None):
        parser.error("--grid-min and --grid-max must be provided together")
    if args.grid_min is not None and not np.isfinite([args.grid_min, args.grid_max]).all():
        parser.error("grid bounds must be finite")
    if args.max_grid_points < 0:
        parser.error("--max-grid-points must be nonnegative")
    if args.mesh_chunk_size <= 0:
        parser.error("--mesh-chunk-size must be positive")
    if args.progress_every < 0:
        parser.error("--progress-every must be nonnegative")


def add_report_arguments(parser: argparse.ArgumentParser, default_prefix: str) -> None:
    """Output and viewer options of the single-threshold tests."""
    parser.add_argument(
        "--output-prefix", default=default_prefix,
        help="Output prefix for .json and .npz files")
    parser.add_argument(
        "--summary-only", action="store_true",
        help="Write JSON summary without the per-point NPZ")
    parser.add_argument(
        "--no-visualize", action="store_true",
        help="Do not open the default classification-error viewer")
    parser.add_argument(
        "--error-point-size", type=positive_float, default=9.0,
        help="Open3D false-positive/false-negative point size (default: 9)")
    for kind in ("positive", "negative"):
        parser.add_argument(
            f"--max-false-{kind}-labels", type=int, default=500,
            help=f"Maximum numbered false-{kind} labels; 0 labels all (default: 500)")


def validate_report_arguments(parser: argparse.ArgumentParser, args) -> None:
    if args.max_false_positive_labels < 0:
        parser.error("--max-false-positive-labels must be nonnegative")
    if args.max_false_negative_labels < 0:
        parser.error("--max-false-negative-labels must be nonnegative")


# ── configurations ────────────────────────────────────────────────────

def load_mesh_test_config(path):
    """Only mesh paths and crop bounds are needed; ignore planner/render options."""
    path = Path(path).expanduser().resolve()
    with path.open() as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError('configuration must be a YAML mapping')

    def section(name):
        value = raw.get(name, {})
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError(f'{name} must be a mapping')
        return value

    def local_path(value):
        if value is None:
            return None
        return str((path.parent / Path(value).expanduser()).resolve())

    model, voxel, gt = section('model'), section('voxel'), section('conservativeness')
    crop_min, crop_max = voxel.get('crop_min'), voxel.get('crop_max')
    if (crop_min is None) != (crop_max is None):
        raise ValueError('voxel.crop_min and crop_max must be specified together')
    return SimpleNamespace(config_path=str(path), model_path=local_path(model.get('model_path')),
                           crop_min=crop_min, crop_max=crop_max,
                           gt_mesh_path=local_path(gt.get('mesh_path')))


def load_voxel_test_config(config_path, requested_mesh=None):
    """Planning config of a trained model and its GT mesh path.

    The GT mesh defaults to the dataset's scene_mesh.ply.
    """
    from robot_collision.planning_config import load_planning_config
    from src.config import cfg, update_config

    config = load_planning_config(str(config_path))
    # The dataset path comes from the trained model's config.
    update_config(os.path.join(config.model_path, "config.yaml"))
    cfg.port = config.port
    mesh_path = os.path.abspath(os.fspath(
        requested_mesh or os.path.join(cfg.data.source_path, "scene_mesh.ply")))
    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"ground-truth mesh not found: {mesh_path}")
    return config, mesh_path


# ── collision checkers ────────────────────────────────────────────────

def _load_planning_voxels(config):
    from robot_collision.setup import extract_planning_voxels, load_voxel_model_from_args
    from src.config import cfg

    voxel_model, use_local, use_global = load_voxel_model_from_args(config, cfg)
    centers, sizes = extract_planning_voxels(
        voxel_model,
        voxel_alpha_min=config.voxel_alpha_min,
        voxel_alpha_aggregation=config.voxel_alpha_aggregation,
        crop_min=config.crop_min,
        crop_max=config.crop_max)
    resolution = float(sizes.min()) if len(sizes) else 0.1
    return voxel_model, centers, sizes, resolution, use_local, use_global


def build_spherical_render_checker(config, sphere_radius: float):
    """Spherical-render checker of the configured model; (checker, centers, sizes).

    Collisions are rendered alphas above spherical_render.alpha_threshold.
    """
    from robot_collision.setup import build_collision_checker

    config.collision_mode = "spherical_render"
    voxel_model, centers, sizes, resolution, use_local, use_global = (
        _load_planning_voxels(config))
    checker, _, _, _ = build_collision_checker(
        voxel_model, centers, sizes,
        collision_mode="spherical_render",
        resolution=resolution,
        octomap_collision_backend=config.octomap_collision_backend,
        robot_radius=sphere_radius,
        render_alpha_threshold=config.render_alpha_threshold,
        render_width=config.render_width,
        render_height=config.render_height,
        # Evaluate every grid point instead of using quantized cache hits.
        render_cache_resolution=-1.0,
        spherical_lipschitz_bound=config.spherical_lipschitz_bound,
        spherical_angular_bound=config.spherical_angular_bound,
        spherical_angular_radial_bins=config.spherical_angular_radial_bins,
        spherical_angular_dense_max_voxels=config.spherical_angular_dense_max_voxels,
        spherical_angular_debug_stats=False,
        spherical_bound_debug_stats=False,
        spherical_local_preprocess=use_local,
        spherical_local_preprocess_radius_scale=1.1,
        voxel_preprocess_max_voxels=config.voxel_preprocess_max_voxels,
        voxel_preprocess_fill_value=config.voxel_preprocess_fill_value,
        voxel_preprocess_drop_sh=not config.voxel_preprocess_keep_sh,
        voxel_map_preprocessed=use_global)
    return checker, centers, sizes


def build_octomap_checker(config, sphere_radius: float):
    """OctoMap of the planning voxels (alpha >= voxel.alpha_min); (checker, centers, sizes)."""
    from robot_collision.setup import build_collision_checker

    config.collision_mode = "octomap"
    voxel_model, centers, sizes, resolution, _, _ = _load_planning_voxels(config)
    checker, _, _, _ = build_collision_checker(
        voxel_model, centers, sizes,
        collision_mode="octomap",
        resolution=resolution,
        octomap_collision_backend=config.octomap_collision_backend,
        robot_radius=sphere_radius)
    return checker, centers, sizes


# ── grid and ground truth ─────────────────────────────────────────────

def make_grid(
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        resolution: float,
        max_points: int = 2_000_000,
        dtype=np.float32) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Regular grid of query points over inclusive bounds."""
    bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
    bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
    if np.any(~np.isfinite(bounds_min)) or np.any(~np.isfinite(bounds_max)):
        raise ValueError("grid bounds must be finite")
    if np.any(bounds_max < bounds_min):
        raise ValueError(
            f"grid max {bounds_max.tolist()} must be >= grid min "
            f"{bounds_min.tolist()}")
    resolution = float(resolution)
    if not math.isfinite(resolution) or resolution <= 0.0:
        raise ValueError("grid resolution must be finite and positive")

    counts = np.floor((bounds_max - bounds_min) / resolution).astype(np.int64) + 1
    point_count = int(np.prod(counts, dtype=np.int64))
    if max_points > 0 and point_count > max_points:
        raise ValueError(
            f"grid contains {point_count:,} points, exceeding --max-grid-points "
            f"{max_points:,}; increase --grid-resolution, tighten the bounds, "
            "or set --max-grid-points 0")

    axes = [
        bounds_min[axis] + resolution * np.arange(counts[axis], dtype=np.float64)
        for axis in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return points.astype(dtype, copy=False), tuple(int(v) for v in counts)


def resolve_grid_bounds(
        config_args,
        mesh: trimesh.Trimesh,
        sphere_radius: float,
        grid_resolution: float,
        requested_min: list[float] | None,
        requested_max: list[float] | None) -> tuple[np.ndarray, np.ndarray, str]:
    """Grid bounds: the command line, else the config crop, else the padded mesh."""
    if (requested_min is None) != (requested_max is None):
        raise ValueError("--grid-min and --grid-max must be provided together")
    if requested_min is not None:
        return (
            np.asarray(requested_min, dtype=np.float64),
            np.asarray(requested_max, dtype=np.float64),
            "command_line")
    if config_args.crop_min is not None and config_args.crop_max is not None:
        return (
            np.asarray(config_args.crop_min, dtype=np.float64),
            np.asarray(config_args.crop_max, dtype=np.float64),
            "config_crop")

    padding = float(sphere_radius) + float(grid_resolution)
    return (
        np.asarray(mesh.bounds[0], dtype=np.float64) - padding,
        np.asarray(mesh.bounds[1], dtype=np.float64) + padding,
        "mesh_bounds")


@dataclass
class GroundTruthGrid:
    points: np.ndarray
    shape: tuple[int, int, int]
    bounds_min: np.ndarray
    bounds_max: np.ndarray
    bounds_source: str
    backend: str
    collision: np.ndarray  # whether the sphere at each point reaches the GT surface
    distance: np.ndarray   # unsigned center-to-surface distance
    seconds: float


def label_grid(mesh, config, args, dtype=np.float32, verbose=True) -> GroundTruthGrid:
    """Build the query grid of the command-line arguments and its GT labels."""
    bounds_min, bounds_max, bounds_source = resolve_grid_bounds(
        config, mesh, args.sphere_radius, args.grid_resolution,
        args.grid_min, args.grid_max)
    points, shape = make_grid(
        bounds_min, bounds_max, args.grid_resolution,
        max_points=args.max_grid_points, dtype=dtype)
    backend = (
        ("open3d" if o3d is not None else "trimesh")
        if args.gt_backend == "auto" else args.gt_backend)
    if verbose:
        print(f"[GRID] source={bounds_source}, min={bounds_min.tolist()}, "
              f"max={bounds_max.tolist()}, resolution={args.grid_resolution}, "
              f"shape={shape}, points={len(points):,}")
        print(f"[GT] backend={backend}, query_chunk={args.mesh_chunk_size:,}")
    started = time.perf_counter()
    collision, distance = mesh_sphere_collisions(
        mesh, points, args.sphere_radius,
        chunk_size=args.mesh_chunk_size, backend=backend)
    seconds = time.perf_counter() - started
    if verbose:
        print(f"[GT] collisions={int(collision.sum()):,}/{len(points):,}, "
              f"time={seconds:.3f}s")
    return GroundTruthGrid(points, shape, bounds_min, bounds_max, bounds_source,
                           backend, collision, distance, seconds)


def load_gt_mesh(mesh_path: str) -> tuple[trimesh.Trimesh, dict]:
    """The GT mesh and its watertightness report (printed)."""
    print(f"[GT] loading mesh: {mesh_path}")
    mesh = load_ground_truth_mesh(mesh_path)
    topology = validate_watertight_components(mesh)
    print("[GT] watertightness report: "
          f"mesh_watertight={topology['mesh_watertight']}, "
          "component_counts=skipped(memory_bounded), "
          f"faces={len(mesh.faces):,}, vertices={len(mesh.vertices):,}")
    return mesh, topology


def evaluate_collision_checker(
        checker,
        points: np.ndarray,
        sphere_radius: float,
        checker_name: str,
        progress_every: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(occupied, raw alpha, tested alpha) per point; alphas are NaN if unrecorded."""
    estimated = np.zeros(len(points), dtype=bool)
    raw_alpha = np.full(len(points), np.nan, dtype=np.float32)
    tested_alpha = np.full(len(points), np.nan, dtype=np.float32)
    progress = tqdm(
        enumerate(points),
        total=len(points),
        desc=f"[{checker_name}] collision queries",
        unit="query",
        dynamic_ncols=True,
        miniters=max(1, int(progress_every)),
        disable=progress_every == 0)
    cleanup_every = max(1, int(progress_every)) if progress_every > 0 else 1000

    for index, point in progress:
        estimated[index] = checker.is_occupied(point, margin=sphere_radius)
        if hasattr(checker, "last_alpha_raw"):
            raw_alpha[index] = checker.last_alpha_raw
        if hasattr(checker, "last_alpha_test"):
            tested_alpha[index] = checker.last_alpha_test

        completed = index + 1
        if completed % cleanup_every == 0 or completed == len(points):
            # The experiment already owns the labels; avoid retaining duplicate
            # per-query arrays inside the planner-oriented checker.
            for attribute in (
                    "collision_query_points",
                    "collision_query_occupied",
                    "collision_check_times",
                    "collision_check_cache_hits"):
                values = getattr(checker, attribute, None)
                if hasattr(values, "clear"):
                    values.clear()

    return estimated, raw_alpha, tested_alpha


# ── report ────────────────────────────────────────────────────────────

def write_grid_report(output_prefix, summary_fields: dict, grid: GroundTruthGrid,
                      estimated_collision, timing_seconds: dict, summary_only=False,
                      extra_arrays: dict | None = None, show_plot=False,
                      result_label="conservative") -> dict:
    """Save and print the JSON summary, per-point NPZ, and violin plot.

    Returns the summary.
    """
    points, gt_collision, gt_distance = grid.points, grid.collision, grid.distance
    metrics = confusion_metrics(estimated_collision, gt_collision)
    fp_indices, fp_distances, fp_summary = false_positive_surface_distance_report(
        estimated_collision, gt_collision, gt_distance)
    positive_indices, positive_distances, positive_summary = (
        estimated_positive_surface_distance_report(estimated_collision, gt_distance))
    negative_indices, negative_distances, negative_summary = (
        estimated_negative_surface_distance_report(estimated_collision, gt_distance))

    output_prefix = os.path.abspath(os.fspath(output_prefix))
    Path(output_prefix).parent.mkdir(parents=True, exist_ok=True)
    violinplot_path = output_prefix + "_estimated_collision_gt_surface_distance_violinplot.png"
    summary = {
        **summary_fields,
        "grid_min": grid.bounds_min.tolist(),
        "grid_max": grid.bounds_max.tolist(),
        "grid_bounds_source": grid.bounds_source,
        "grid_shape": list(grid.shape),
        "metrics": metrics,
        "false_positive_gt_surface_distance": fp_summary,
        "estimated_positive_gt_surface_distance": positive_summary,
        "estimated_negative_gt_surface_distance": negative_summary,
        "timing_seconds": {
            "ground_truth": grid.seconds,
            **timing_seconds,
        },
        "estimated_collision_gt_surface_distance_violinplot": violinplot_path,
    }
    json_path = output_prefix + ".json"
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    if not summary_only:
        npz_path = output_prefix + ".npz"
        np.savez_compressed(
            npz_path,
            points=points,
            gt_collision=gt_collision,
            estimated_collision=estimated_collision,
            gt_surface_distance=gt_distance.astype(np.float32),
            false_positive_indices=fp_indices.astype(np.int64),
            false_positive_points=points[fp_indices],
            false_positive_gt_surface_distance=fp_distances.astype(np.float32),
            estimated_positive_indices=positive_indices.astype(np.int64),
            estimated_positive_points=points[positive_indices],
            estimated_positive_gt_collision=gt_collision[positive_indices],
            estimated_positive_gt_surface_distance=positive_distances.astype(np.float32),
            estimated_negative_indices=negative_indices.astype(np.int64),
            estimated_negative_gt_collision=gt_collision[negative_indices],
            estimated_negative_gt_surface_distance=negative_distances.astype(np.float32),
            **(extra_arrays or {}))
        print(f"[OUTPUT] points: {npz_path}")

    print(json.dumps(metrics, indent=2))
    print(f"[OUTPUT] estimated +/- GT-distance violin plot: {violinplot_path}")
    for label, distances in (("FP Distance", fp_summary),
                             ("Estimated+ Distance", positive_summary),
                             ("Estimated− Distance", negative_summary)):
        if distances["mean"] is None:
            print(f"[{label}] count=0, mean=n/a")
        else:
            print(f"[{label}] nearest GT surface distance: "
                  f"count={distances['count']:,}, mean={distances['mean']:.6f}, "
                  f"min={distances['min']:.6f}, max={distances['max']:.6f}")
    print(f"[RESULT] {result_label}={metrics['conservative']}, "
          f"exact_match={metrics['exact_match']}")
    print(f"[OUTPUT] summary: {json_path}")
    save_estimated_distance_comparison_violinplot(
        positive_distances, negative_distances, violinplot_path, show=show_plot)
    return summary


# ── viewer ────────────────────────────────────────────────────────────

def select_error_label_entries(
        error_mask: np.ndarray,
        max_labels: int) -> tuple[np.ndarray, np.ndarray]:
    """Return error-local label numbers and their original query indices."""
    query_indices = np.flatnonzero(
        np.asarray(error_mask, dtype=bool).reshape(-1))
    label_numbers = np.arange(len(query_indices), dtype=np.int64)
    max_labels = int(max_labels)
    if max_labels < 0:
        raise ValueError("max_labels must be nonnegative")
    if max_labels == 0 or len(query_indices) <= max_labels:
        return label_numbers, query_indices
    selected = np.linspace(
        0, len(query_indices) - 1, max_labels, dtype=np.int64)
    return label_numbers[selected], query_indices[selected]


def voxel_mesh_geometry(
        centers: np.ndarray,
        sizes: np.ndarray,
        max_voxels: int = 200_000):
    if o3d is None:
        return None
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 3)
    sizes = np.asarray(sizes, dtype=np.float64).reshape(-1)
    if len(centers) != len(sizes):
        raise ValueError("voxel centers and sizes must have equal length")
    if not len(centers):
        return None

    total_voxels = len(centers)
    if max_voxels > 0 and total_voxels > max_voxels:
        stride = int(math.ceil(total_voxels / max_voxels))
        centers = centers[::stride]
        sizes = sizes[::stride]
        print(
            f"[VIS][WARN] displaying {len(centers):,}/{total_voxels:,} "
            f"estimated-occupancy voxels (stride={stride}).")

    cube_offsets = np.array([
        [-0.5, -0.5, -0.5],
        [0.5, -0.5, -0.5],
        [0.5, 0.5, -0.5],
        [-0.5, 0.5, -0.5],
        [-0.5, -0.5, 0.5],
        [0.5, -0.5, 0.5],
        [0.5, 0.5, 0.5],
        [-0.5, 0.5, 0.5],
    ], dtype=np.float64)
    cube_triangles = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32)

    count = len(centers)
    vertices = (
        centers[:, None, :] + sizes[:, None, None] * cube_offsets[None, :, :]
    ).reshape(-1, 3)
    triangles = (
        cube_triangles[None, :, :] +
        (8 * np.arange(count, dtype=np.int32))[:, None, None]
    ).reshape(-1, 3)
    voxel_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles))
    voxel_mesh.paint_uniform_color([0.25, 0.65, 0.95])
    voxel_mesh.compute_vertex_normals()
    return voxel_mesh


def wireframe_geometry(mesh: trimesh.Trimesh):
    """Blue wireframe of a triangle mesh, or None without Open3D."""
    if o3d is None:
        return None
    geometry = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)))
    geometry = o3d.geometry.LineSet.create_from_triangle_mesh(geometry)
    geometry.paint_uniform_color([0.25, 0.65, 0.95])
    return geometry


def visualize_classification_errors(
        gt_mesh: trimesh.Trimesh,
        context: list[tuple[str, object]],
        query_points: np.ndarray,
        estimated_collision: np.ndarray,
        gt_collision: np.ndarray,
        title: str,
        point_size: float = 9.0,
        max_false_positive_labels: int = 500,
        max_false_negative_labels: int = 500) -> None:
    """Show the GT mesh, named context geometries, and errors only.

    Correct estimates are hidden; false positives and negatives are numbered.
    """
    if o3d is None:
        print("[VIS][WARN] Open3D is unavailable; skipping error visualization.")
        return

    query_points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    false_positive, false_negative = classification_error_masks(
        estimated_collision, gt_collision)
    if len(query_points) != len(false_positive):
        raise ValueError("query points and collision labels must have equal length")

    scene_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(
            np.asarray(gt_mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(
            np.asarray(gt_mesh.faces, dtype=np.int32)))
    scene_mesh.paint_uniform_color([0.72, 0.72, 0.72])
    scene_mesh.compute_vertex_normals()

    geometries = [scene_mesh] + [geometry for _, geometry in context]
    geometry_names = ["GT mesh"] + [name for name, _ in context]

    def add_error_points(
            mask: np.ndarray,
            color: list[float],
            name: str) -> None:
        if not np.any(mask):
            return
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(query_points[mask])
        cloud.paint_uniform_color(color)
        geometries.append(cloud)
        geometry_names.append(name)

    # Correctly estimated points (TP and TN) are intentionally not added.
    add_error_points(
        false_positive, [1.0, 0.55, 0.0], "False positives")
    add_error_points(
        false_negative, [1.0, 0.0, 0.85], "False negatives")
    false_positive_label_numbers, false_positive_query_indices = (
        select_error_label_entries(
            false_positive, max_false_positive_labels))
    false_negative_label_numbers, false_negative_query_indices = (
        select_error_label_entries(
            false_negative, max_false_negative_labels))
    print(
        "[VIS] error-only legend: "
        f"false_positive=orange({int(false_positive.sum()):,}), "
        f"false_negative=magenta({int(false_negative.sum()):,}); "
        "correct query positions are hidden.")
    print(
        "[VIS] labels: "
        f"FP={len(false_positive_query_indices):,}/"
        f"{int(false_positive.sum()):,}, "
        f"FN={len(false_negative_query_indices):,}/"
        f"{int(false_negative.sum()):,}; "
        "numbers are local to each error class.")

    if (hasattr(o3d.visualization, "draw") and
            hasattr(o3d.visualization, "O3DVisualizer")):
        named_geometries = [
            {"name": name, "geometry": geometry}
            for name, geometry in zip(geometry_names, geometries)
        ]

        def add_error_labels(window) -> None:
            window.clear_3d_labels()
            for label_number, query_index in zip(
                    false_positive_label_numbers,
                    false_positive_query_indices):
                window.add_3d_label(
                    query_points[query_index].astype(np.float32),
                    f"FP {int(label_number)}")
            for label_number, query_index in zip(
                    false_negative_label_numbers,
                    false_negative_query_indices):
                window.add_3d_label(
                    query_points[query_index].astype(np.float32),
                    f"FN {int(label_number)}")

        context_names = geometry_names[:1 + len(context)]

        def hide_context(window) -> None:
            for name in context_names:
                window.show_geometry(name, False)

        def show_context(window) -> None:
            for name in context_names:
                window.show_geometry(name, True)

        def hide_labels(window) -> None:
            window.clear_3d_labels()

        def show_labels(window) -> None:
            add_error_labels(window)

        o3d.visualization.draw(
            geometry=named_geometries,
            title=title,
            width=1400,
            height=900,
            bg_color=(1.0, 1.0, 1.0, 1.0),
            show_ui=True,
            point_size=max(1, int(round(point_size))),
            actions=[
                ("Errors only (hide meshes/voxels)", hide_context),
                ("Show meshes/voxels", show_context),
                ("Hide labels", hide_labels),
                ("Show labels", show_labels),
            ],
            on_init=add_error_labels)
        return

    print(
        "[VIS][WARN] this Open3D version does not support 3D labels; "
        "showing unnumbered error points.")
    visualizer = o3d.visualization.Visualizer()
    if visualizer.create_window(
            window_name=title,
            width=1400,
            height=900):
        for geometry in geometries:
            visualizer.add_geometry(geometry)
        render_option = visualizer.get_render_option()
        render_option.background_color = np.array([1.0, 1.0, 1.0])
        render_option.point_size = float(point_size)
        render_option.mesh_show_back_face = True
        visualizer.run()
        visualizer.destroy_window()


# ── tests of voxel-model checkers ─────────────────────────────────────

def run_voxel_grid_test(cli, config, mesh_path: str, build, checker_name: str,
                        announcement: str, checker_fields: dict) -> dict:
    """Grid test of a checker built from the trained voxel model.

    build(config, sphere_radius) returns (checker, voxel centers, voxel sizes);
    checker_fields are added to the JSON summary. Returns the summary.
    """
    print(f"[CONFIG] {config.config_path}")
    mesh, topology = load_gt_mesh(mesh_path)
    grid = label_grid(mesh, config, cli)
    print(announcement)
    checker, centers, sizes = build(config, cli.sphere_radius)
    started = time.perf_counter()
    estimated, raw_alpha, tested_alpha = evaluate_collision_checker(
        checker, grid.points, cli.sphere_radius,
        checker_name=checker_name, progress_every=cli.progress_every)
    seconds = time.perf_counter() - started
    summary = write_grid_report(
        cli.output_prefix,
        {
            "config": config.config_path,
            "model_path": config.model_path,
            "mesh_path": mesh_path,
            "mesh_watertight": topology["mesh_watertight"],
            "mesh_component_count": topology["component_count"],
            "mesh_watertight_component_count": topology["watertight_component_count"],
            "gt_backend": grid.backend,
            **checker_fields,
            "voxel_alpha_min": float(config.voxel_alpha_min),
            "voxel_alpha_aggregation": config.voxel_alpha_aggregation,
            "estimated_checker_resolution": float(checker.resolution),
            "sphere_radius": float(cli.sphere_radius),
            "grid_resolution": float(cli.grid_resolution),
        },
        grid, estimated,
        {
            "estimated_collision": seconds,
            "estimated_collision_per_point": seconds / len(grid.points) if len(grid.points) else 0.0,
        },
        summary_only=cli.summary_only,
        extra_arrays={"raw_alpha": raw_alpha, "tested_alpha": tested_alpha},
        show_plot=not cli.no_visualize)
    if not cli.no_visualize:
        voxels = voxel_mesh_geometry(centers, sizes, max_voxels=cli.max_visualization_voxels)
        visualize_classification_errors(
            mesh,
            [] if voxels is None else [("Estimated occupancy voxels", voxels)],
            grid.points, estimated, grid.collision,
            title="Conservativeness Errors: GT Mesh + Estimated Voxels",
            point_size=cli.error_point_size,
            max_false_positive_labels=cli.max_false_positive_labels,
            max_false_negative_labels=cli.max_false_negative_labels)
    return summary


def parse_voxel_test_args(description: str, argv=None, add_arguments=None):
    """Command line of a voxel-model grid test; add_arguments(parser) adds options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", help="Path to a run_planner.py planning YAML")
    parser.add_argument(
        "--mesh", help="GT mesh path; defaults to <dataset source>/scene_mesh.ply")
    if add_arguments is not None:
        add_arguments(parser)
    add_grid_arguments(parser)
    add_report_arguments(parser, "conservativeness")
    parser.add_argument(
        "--max-visualization-voxels", type=int, default=200_000,
        help="Maximum estimated-occupancy voxels shown; 0 shows all (default: 200000)")
    args = parser.parse_args(argv)
    validate_grid_arguments(parser, args)
    validate_report_arguments(parser, args)
    if args.max_visualization_voxels < 0:
        parser.error("--max-visualization-voxels must be nonnegative")
    return args
