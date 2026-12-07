#!/usr/bin/env python3
"""Brute-force mesh-vs-mesh collision conservativeness evaluation.

The ground-truth label tests a sphere centered at each grid point against a
watertight scene mesh.  The estimated label tests the point itself against an
already-inflated PURR mesh, so the PURR mesh is never inflated a second time.

Example:
    python test_conservativeness.py \
        --gt-mesh data/colmap/sim_box/scene_mesh.ply \
        --estimated-mesh catnips_data/sim_box/purr/purr.ply \
        --sphere-radius 0.0433705 \
        --grid-min -3.2 -3.2 -3.2 \
        --grid-max 3.2 3.2 3.2 \
        --grid-resolution 0.1 \
        --output-prefix results/sim_box_conservativeness
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import trimesh

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - exercised by the CLI preflight
    o3d = None


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def make_grid(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    resolution: float,
    max_points: int = 2_000_000,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Create an inclusive, axis-aligned grid with ``ij`` indexing."""
    bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
    bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(bounds_min)) or not np.all(np.isfinite(bounds_max)):
        raise ValueError("grid bounds must be finite")
    if np.any(bounds_max < bounds_min):
        raise ValueError("every grid maximum must be >= its minimum")
    if not math.isfinite(float(resolution)) or resolution <= 0.0:
        raise ValueError("grid resolution must be finite and positive")
    if int(max_points) < 0:
        raise ValueError("max grid points must be nonnegative")

    counts = (
        np.floor((bounds_max - bounds_min) / float(resolution)).astype(np.int64)
        + 1
    )
    point_count = int(np.prod(counts, dtype=np.int64))
    if max_points > 0 and point_count > max_points:
        raise ValueError(
            f"grid contains {point_count:,} points, exceeding --max-grid-points "
            f"{max_points:,}; increase --grid-resolution, tighten the bounds, "
            "or set --max-grid-points 0"
        )

    axes = [
        bounds_min[axis]
        + float(resolution) * np.arange(counts[axis], dtype=np.float64)
        for axis in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return points.astype(np.float32), tuple(int(value) for value in counts)


def load_triangle_mesh(mesh_path: str | os.PathLike, label: str) -> trimesh.Trimesh:
    path = os.path.abspath(os.fspath(mesh_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{label} mesh not found: {path}")
    loaded = trimesh.load(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(
            f"expected a triangle mesh at {path}, got {type(loaded).__name__}"
        )
    if len(loaded.faces) == 0:
        raise ValueError(f"{label} mesh has no faces: {path}")
    if not np.all(np.isfinite(loaded.vertices)):
        raise ValueError(f"{label} mesh contains non-finite vertices: {path}")
    return loaded


def validate_watertight_mesh(mesh: trimesh.Trimesh, label: str) -> dict[str, int]:
    """Validate that solid containment queries are meaningful."""
    if not mesh.is_watertight:
        raise ValueError(
            f"{label} mesh is not watertight; closed surfaces are required "
            "for solid collision classification"
        )
    component_count = int(mesh.body_count)
    return {
        "component_count": component_count,
        "watertight_component_count": component_count,
        "non_watertight_component_count": 0,
    }


def load_dataparser_transform(
    transform_path: str | os.PathLike,
) -> tuple[np.ndarray, dict]:
    """Load a Nerfstudio data-to-model transform and homogeneous matrix."""
    path = os.path.abspath(os.fspath(transform_path))
    with open(path, "r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    raw_transform = np.asarray(metadata.get("transform"), dtype=np.float64)
    if raw_transform.shape == (3, 4):
        homogeneous = np.eye(4, dtype=np.float64)
        homogeneous[:3, :] = raw_transform
    elif raw_transform.shape == (4, 4):
        homogeneous = raw_transform.copy()
    else:
        raise ValueError(
            f"{path} transform must have shape (3, 4) or (4, 4)"
        )
    scale = float(metadata.get("scale", 1.0))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{path} scale must be finite and positive")
    if not np.all(np.isfinite(homogeneous)):
        raise ValueError(f"{path} transform must be finite")

    model_transform = np.eye(4, dtype=np.float64)
    model_transform[:3, :] = scale * homogeneous[:3, :]
    summary = {
        "path": path,
        "transform": homogeneous[:3, :].tolist(),
        "scale": scale,
        "model_transform": model_transform.tolist(),
    }
    return model_transform, summary


def transform_gt_mesh(
    mesh: trimesh.Trimesh,
    transform_path: str | os.PathLike,
) -> tuple[trimesh.Trimesh, dict]:
    model_transform, summary = load_dataparser_transform(transform_path)
    transformed = mesh.copy()
    transformed.apply_transform(model_transform)
    return transformed, summary


def _require_open3d() -> None:
    if o3d is None:
        raise ImportError(
            "Open3D is required for mesh conservativeness evaluation; "
            "install open3d in the active environment"
        )


def _open3d_scene(mesh: trimesh.Trimesh):
    _require_open3d()
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )
    return scene


def mesh_sphere_collisions(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    sphere_radius: float,
    chunk_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return GT sphere collisions and unsigned center-to-surface distance."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("GT query points must be finite")
    if not math.isfinite(float(sphere_radius)) or sphere_radius <= 0.0:
        raise ValueError("sphere radius must be finite and positive")
    if int(chunk_size) <= 0:
        raise ValueError("mesh chunk size must be positive")

    collisions = np.zeros(len(points), dtype=bool)
    distances = np.empty(len(points), dtype=np.float64)
    if not len(points):
        return collisions, distances

    distance_scene = _open3d_scene(mesh)
    components = (
        [mesh]
        if int(mesh.body_count) <= 1
        else mesh.split(only_watertight=False, repair=False)
    )
    if any(not component.is_watertight for component in components):
        raise ValueError("a connected GT mesh component is not watertight")
    component_scenes = [
        (_open3d_scene(component), np.asarray(component.bounds, dtype=np.float32))
        for component in components
    ]
    tolerance = max(1e-9, 1e-7 * float(sphere_radius))

    for start in range(0, len(points), int(chunk_size)):
        end = min(start + int(chunk_size), len(points))
        batch = np.asarray(points[start:end], dtype=np.float32)
        query = o3d.core.Tensor(batch)
        batch_distances = distance_scene.compute_distance(query).numpy()
        distances[start:end] = batch_distances
        batch_collision = batch_distances <= float(sphere_radius) + tolerance

        for component_scene, bounds in component_scenes:
            candidates = (
                ~batch_collision
                & np.all(batch >= bounds[0], axis=1)
                & np.all(batch <= bounds[1], axis=1)
            )
            if not np.any(candidates):
                continue
            indices = np.flatnonzero(candidates)
            inside = (
                component_scene.compute_occupancy(
                    o3d.core.Tensor(batch[indices])
                ).numpy()
                > 0.5
            )
            batch_collision[indices[inside]] = True
        collisions[start:end] = batch_collision

    return collisions, distances


def mesh_point_collisions(
    mesh: trimesh.Trimesh,
    points: np.ndarray,
    chunk_size: int = 100_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify centers inside or on the already-inflated estimated mesh."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("estimated-mesh query points must be finite")
    if int(chunk_size) <= 0:
        raise ValueError("mesh chunk size must be positive")

    collisions = np.zeros(len(points), dtype=bool)
    distances = np.empty(len(points), dtype=np.float64)
    if not len(points):
        return collisions, distances

    scene = _open3d_scene(mesh)
    scale = max(1.0, float(np.max(np.ptp(mesh.bounds, axis=0))))
    surface_tolerance = max(1e-9, 1e-7 * scale)
    bounds = np.asarray(mesh.bounds, dtype=np.float32)

    for start in range(0, len(points), int(chunk_size)):
        end = min(start + int(chunk_size), len(points))
        batch = np.asarray(points[start:end], dtype=np.float32)
        query = o3d.core.Tensor(batch)
        batch_distances = scene.compute_distance(query).numpy()
        distances[start:end] = batch_distances
        on_surface = batch_distances <= surface_tolerance
        within_bounds = np.all(batch >= bounds[0], axis=1) & np.all(
            batch <= bounds[1], axis=1
        )
        occupancy = np.zeros(len(batch), dtype=bool)
        indices = np.flatnonzero(within_bounds & ~on_surface)
        if len(indices):
            occupancy[indices] = (
                scene.compute_occupancy(o3d.core.Tensor(batch[indices])).numpy()
                > 0.5
            )
        collisions[start:end] = on_surface | occupancy

    return collisions, distances


def confusion_metrics(
    estimated_collision: np.ndarray,
    gt_collision: np.ndarray,
) -> dict[str, int | float | bool]:
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    gt = np.asarray(gt_collision, dtype=bool).reshape(-1)
    if estimated.shape != gt.shape:
        raise ValueError("estimated and GT collision arrays must have equal shape")

    tp = int(np.count_nonzero(estimated & gt))
    tn = int(np.count_nonzero(~estimated & ~gt))
    fp = int(np.count_nonzero(estimated & ~gt))
    fn = int(np.count_nonzero(~estimated & gt))

    def ratio(numerator: int, denominator: int) -> float:
        return float(numerator / denominator) if denominator else 0.0

    return {
        "total": int(len(gt)),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": ratio(tp + tn, len(gt)),
        "precision": ratio(tp, tp + fp),
        "collision_recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "false_positive_rate": ratio(fp, fp + tn),
        "false_negative_rate": ratio(fn, fn + tp),
        "collision_iou": ratio(tp, tp + fp + fn),
        "exact_match": fp == 0 and fn == 0,
        "conservative": fn == 0,
    }


def classification_error_masks(
    estimated_collision: np.ndarray,
    gt_collision: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    gt = np.asarray(gt_collision, dtype=bool).reshape(-1)
    if estimated.shape != gt.shape:
        raise ValueError("estimated and GT collision arrays must have equal shape")
    return estimated & ~gt, ~estimated & gt


def distance_summary(mask: np.ndarray, distances: np.ndarray) -> dict:
    selected = np.asarray(distances, dtype=np.float64).reshape(-1)[
        np.asarray(mask, dtype=bool).reshape(-1)
    ]
    return {
        "count": int(len(selected)),
        "mean": float(selected.mean()) if len(selected) else None,
        "min": float(selected.min()) if len(selected) else None,
        "max": float(selected.max()) if len(selected) else None,
    }


def print_distance_summary(label: str, summary: dict) -> None:
    if summary["mean"] is None:
        print(f"[{label}] count=0, mean=n/a")
        return
    print(
        f"[{label}] nearest GT surface distance: "
        f"count={summary['count']:,}, mean={summary['mean']:.6f}, "
        f"min={summary['min']:.6f}, max={summary['max']:.6f}"
    )


def save_distance_violinplot(
    estimated_positive_distances: np.ndarray,
    estimated_negative_distances: np.ndarray,
    output_path: str | os.PathLike,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/catnips-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("Estimated collision", estimated_positive_distances, "#60a5fa"),
        ("Estimated free", estimated_negative_distances, "#4ade80"),
    ]
    fig, axis = plt.subplots(figsize=(8.5, 6.0))
    tick_labels = []
    for position, (label, raw_values, color) in enumerate(groups, start=1):
        values = np.asarray(raw_values, dtype=np.float64).reshape(-1)
        values = values[np.isfinite(values)]
        density_values = values
        if len(values) > 100_000:
            indices = np.linspace(0, len(values) - 1, 100_000, dtype=np.int64)
            density_values = values[indices]
        tick_labels.append(f"{label}\n(n={len(values):,})")
        if len(density_values) >= 2 and np.ptp(density_values) > 1e-12:
            violin = axis.violinplot(
                [density_values],
                positions=[position],
                widths=0.75,
                showmeans=True,
                showmedians=True,
                showextrema=True,
            )
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_alpha(0.8)
        elif len(values):
            axis.scatter([position], [values[0]], color=color, marker="D")
        else:
            axis.text(
                position,
                0.5,
                "No queries",
                transform=axis.get_xaxis_transform(),
                ha="center",
            )
    axis.set_xticks([1, 2])
    axis.set_xticklabels(tick_labels)
    axis.set_title("Estimated Classification Distance to Nearest GT Surface")
    axis.set_ylabel("Unsigned center-to-surface distance")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _legacy_open3d_mesh(mesh: trimesh.Trimesh, color: list[float]):
    result = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(mesh.faces, dtype=np.int32)),
    )
    result.paint_uniform_color(color)
    result.compute_vertex_normals()
    return result


def _select_labels(mask: np.ndarray, maximum: int) -> np.ndarray:
    indices = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    if maximum == 0 or len(indices) <= maximum:
        return indices
    selected = np.linspace(0, len(indices) - 1, maximum, dtype=np.int64)
    return indices[selected]


def visualize_classification_errors(
    gt_mesh: trimesh.Trimesh,
    estimated_mesh: trimesh.Trimesh,
    points: np.ndarray,
    estimated_collision: np.ndarray,
    gt_collision: np.ndarray,
    point_size: float = 9.0,
    max_false_positive_labels: int = 500,
    max_false_negative_labels: int = 500,
) -> None:
    _require_open3d()
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    false_positive, false_negative = classification_error_masks(
        estimated_collision, gt_collision
    )
    geometries = [
        _legacy_open3d_mesh(gt_mesh, [0.72, 0.72, 0.72]),
        _legacy_open3d_mesh(estimated_mesh, [0.25, 0.65, 0.95]),
    ]
    names = ["GT mesh", "Estimated PURR mesh"]

    for mask, color, name in (
        (false_positive, [1.0, 0.55, 0.0], "False positives"),
        (false_negative, [1.0, 0.0, 0.85], "False negatives"),
    ):
        if np.any(mask):
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points[mask])
            cloud.paint_uniform_color(color)
            geometries.append(cloud)
            names.append(name)

    fp_labels = _select_labels(false_positive, max_false_positive_labels)
    fn_labels = _select_labels(false_negative, max_false_negative_labels)
    print(
        "[VIS] orange=false positive, magenta=false negative; "
        f"FP={int(false_positive.sum()):,}, FN={int(false_negative.sum()):,}"
    )

    if hasattr(o3d.visualization, "draw") and hasattr(
        o3d.visualization, "O3DVisualizer"
    ):
        named = [
            {"name": name, "geometry": geometry}
            for name, geometry in zip(names, geometries)
        ]

        def add_labels(window) -> None:
            for local_index, query_index in enumerate(fp_labels):
                window.add_3d_label(
                    points[query_index].astype(np.float32), f"FP {local_index}"
                )
            for local_index, query_index in enumerate(fn_labels):
                window.add_3d_label(
                    points[query_index].astype(np.float32), f"FN {local_index}"
                )

        o3d.visualization.draw(
            geometry=named,
            title="CATNIPS Mesh Conservativeness Errors",
            width=1400,
            height=900,
            bg_color=(1.0, 1.0, 1.0, 1.0),
            show_ui=True,
            point_size=max(1, int(round(point_size))),
            on_init=add_labels,
        )
        return

    o3d.visualization.draw_geometries(
        geometries, window_name="CATNIPS Mesh Conservativeness Errors"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare GT sphere-mesh collisions with point occupancy in an "
            "already-inflated estimated collision mesh."
        )
    )
    parser.add_argument("--gt-mesh", required=True, help="Watertight GT mesh")
    parser.add_argument(
        "--estimated-mesh", required=True, help="Watertight, inflated PURR mesh"
    )
    parser.add_argument(
        "--sphere-radius",
        required=True,
        type=positive_float,
        help="Robot collision-sphere radius in the evaluation frame",
    )
    parser.add_argument(
        "--grid-min",
        required=True,
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--grid-max",
        required=True,
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--grid-resolution", required=True, type=positive_float
    )
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument(
        "--gt-transform-json",
        help=(
            "Optional Nerfstudio dataparser_transforms.json used to map the "
            "GT mesh from data frame to model/PURR frame"
        ),
    )
    parser.add_argument("--mesh-chunk-size", type=int, default=100_000)
    parser.add_argument("--max-grid-points", type=int, default=2_000_000)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--no-visualize", action="store_true")
    parser.add_argument("--error-point-size", type=positive_float, default=9.0)
    parser.add_argument("--max-false-positive-labels", type=int, default=500)
    parser.add_argument("--max-false-negative-labels", type=int, default=500)
    parsed = parser.parse_args(argv)
    if parsed.mesh_chunk_size <= 0:
        parser.error("--mesh-chunk-size must be positive")
    if parsed.max_grid_points < 0:
        parser.error("--max-grid-points must be nonnegative")
    if parsed.max_false_positive_labels < 0:
        parser.error("--max-false-positive-labels must be nonnegative")
    if parsed.max_false_negative_labels < 0:
        parser.error("--max-false-negative-labels must be nonnegative")
    return parsed


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    _require_open3d()

    gt_path = os.path.abspath(os.fspath(args.gt_mesh))
    estimated_path = os.path.abspath(os.fspath(args.estimated_mesh))
    print(f"[GT] loading {gt_path}")
    gt_mesh = load_triangle_mesh(gt_path, "GT")
    transform_summary = None
    if args.gt_transform_json:
        gt_mesh, transform_summary = transform_gt_mesh(
            gt_mesh, args.gt_transform_json
        )
        print(f"[GT] applied transform {transform_summary['path']}")
    print(f"[Estimated] loading {estimated_path}")
    estimated_mesh = load_triangle_mesh(estimated_path, "estimated")

    gt_topology = validate_watertight_mesh(gt_mesh, "GT")
    estimated_topology = validate_watertight_mesh(estimated_mesh, "estimated")
    print(
        f"[GT] components={gt_topology['component_count']:,}, "
        f"faces={len(gt_mesh.faces):,}"
    )
    print(
        f"[Estimated] components={estimated_topology['component_count']:,}, "
        f"faces={len(estimated_mesh.faces):,}"
    )

    bounds_min = np.asarray(args.grid_min, dtype=np.float64)
    bounds_max = np.asarray(args.grid_max, dtype=np.float64)
    points, grid_shape = make_grid(
        bounds_min,
        bounds_max,
        args.grid_resolution,
        max_points=args.max_grid_points,
    )
    print(
        f"[GRID] min={bounds_min.tolist()}, max={bounds_max.tolist()}, "
        f"resolution={args.grid_resolution}, shape={grid_shape}, "
        f"points={len(points):,}"
    )

    started = time.perf_counter()
    gt_collision, gt_surface_distance = mesh_sphere_collisions(
        gt_mesh,
        points,
        args.sphere_radius,
        chunk_size=args.mesh_chunk_size,
    )
    gt_seconds = time.perf_counter() - started

    started = time.perf_counter()
    estimated_collision, estimated_surface_distance = mesh_point_collisions(
        estimated_mesh, points, chunk_size=args.mesh_chunk_size
    )
    estimated_seconds = time.perf_counter() - started

    metrics = confusion_metrics(estimated_collision, gt_collision)
    false_positive, false_negative = classification_error_masks(
        estimated_collision, gt_collision
    )
    estimated_positive = estimated_collision
    estimated_negative = ~estimated_collision
    false_positive_distance_summary = distance_summary(
        false_positive, gt_surface_distance
    )
    false_negative_distance_summary = distance_summary(
        false_negative, gt_surface_distance
    )
    estimated_positive_distance_summary = distance_summary(
        estimated_positive, gt_surface_distance
    )
    estimated_negative_distance_summary = distance_summary(
        estimated_negative, gt_surface_distance
    )
    output_prefix = os.path.abspath(os.fspath(args.output_prefix))
    Path(output_prefix).parent.mkdir(parents=True, exist_ok=True)
    plot_path = output_prefix + "_gt_surface_distance_violinplot.png"
    save_distance_violinplot(
        gt_surface_distance[estimated_positive],
        gt_surface_distance[estimated_negative],
        plot_path,
    )

    summary = {
        "gt_mesh_path": gt_path,
        "estimated_mesh_path": estimated_path,
        "gt_transform": transform_summary,
        "sphere_radius": float(args.sphere_radius),
        "grid_min": bounds_min.tolist(),
        "grid_max": bounds_max.tolist(),
        "grid_resolution": float(args.grid_resolution),
        "grid_shape": list(grid_shape),
        "query_count": int(len(points)),
        "gt_mesh": {
            **gt_topology,
            "vertices": int(len(gt_mesh.vertices)),
            "faces": int(len(gt_mesh.faces)),
        },
        "estimated_mesh": {
            **estimated_topology,
            "vertices": int(len(estimated_mesh.vertices)),
            "faces": int(len(estimated_mesh.faces)),
        },
        "metrics": metrics,
        "false_positive_gt_surface_distance": false_positive_distance_summary,
        "false_negative_gt_surface_distance": false_negative_distance_summary,
        "estimated_positive_gt_surface_distance": (
            estimated_positive_distance_summary
        ),
        "estimated_negative_gt_surface_distance": (
            estimated_negative_distance_summary
        ),
        "timing_seconds": {
            "ground_truth": float(gt_seconds),
            "estimated_collision": float(estimated_seconds),
            "total_collision_queries": float(gt_seconds + estimated_seconds),
        },
        "gt_surface_distance_violinplot": plot_path,
    }
    json_path = output_prefix + ".json"
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    if not args.summary_only:
        npz_path = output_prefix + ".npz"
        np.savez_compressed(
            npz_path,
            points=points,
            gt_collision=gt_collision,
            estimated_collision=estimated_collision,
            gt_surface_distance=gt_surface_distance.astype(np.float32),
            estimated_surface_distance=estimated_surface_distance.astype(np.float32),
            false_positive_indices=np.flatnonzero(false_positive).astype(np.int64),
            false_positive_points=points[false_positive],
            false_positive_gt_surface_distance=(
                gt_surface_distance[false_positive].astype(np.float32)
            ),
            false_negative_indices=np.flatnonzero(false_negative).astype(np.int64),
            false_negative_points=points[false_negative],
            false_negative_gt_surface_distance=(
                gt_surface_distance[false_negative].astype(np.float32)
            ),
            estimated_positive_indices=np.flatnonzero(estimated_positive).astype(
                np.int64
            ),
            estimated_positive_points=points[estimated_positive],
            estimated_positive_gt_collision=gt_collision[estimated_positive],
            estimated_positive_gt_surface_distance=(
                gt_surface_distance[estimated_positive].astype(np.float32)
            ),
            estimated_negative_indices=np.flatnonzero(estimated_negative).astype(
                np.int64
            ),
            estimated_negative_points=points[estimated_negative],
            estimated_negative_gt_collision=gt_collision[estimated_negative],
            estimated_negative_gt_surface_distance=(
                gt_surface_distance[estimated_negative].astype(np.float32)
            ),
        )
        print(f"[OUTPUT] query data: {npz_path}")

    print(json.dumps(metrics, indent=2))
    print(
        f"[RESULT] conservative={metrics['conservative']}, "
        f"exact_match={metrics['exact_match']}"
    )
    print_distance_summary("FP Distance", false_positive_distance_summary)
    print_distance_summary("FN Distance", false_negative_distance_summary)
    print_distance_summary(
        "Estimated+ Distance", estimated_positive_distance_summary
    )
    print_distance_summary(
        "Estimated- Distance", estimated_negative_distance_summary
    )
    print(f"[OUTPUT] summary: {json_path}")
    print(f"[OUTPUT] plot: {plot_path}")

    if not args.no_visualize:
        visualize_classification_errors(
            gt_mesh,
            estimated_mesh,
            points,
            estimated_collision,
            gt_collision,
            point_size=args.error_point_size,
            max_false_positive_labels=args.max_false_positive_labels,
            max_false_negative_labels=args.max_false_negative_labels,
        )
    return summary


if __name__ == "__main__":
    main()
