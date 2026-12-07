#!/usr/bin/env python3
"""Evaluate Gaussian sphere-collision conservativeness against a GT mesh.

Example:
    conda run -n splatnav python test_conservativeness.py \
        outputs/sim_box/splatfacto/2026-08-17_131418/config.yml \
        --mesh data/sim_box/scene_mesh.ply \
        --sphere-radius 0.1 \
        --voxel-min -1.33 -0.5 -0.17 \
        --voxel-max 1.0 0.5 0.26 \
        --voxel-resolution 10 \
        --grid-resolution 0.02 \
        --output-prefix results/sim_box_conservativeness
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import trimesh

if TYPE_CHECKING:
    from initialization.grid_utils import GSplatVoxel


try:
    import open3d as o3d
except ImportError:
    o3d = None


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("value must be finite and positive")
    return parsed


def scale_gaussian_extent(gsplat, extent: float):
    """Return a geometry view with axes scaled by extent; keep the model unchanged."""
    extent = positive_float(extent)
    if extent == 1.0:
        return gsplat  # Preserve the native evaluator exactly at the nominal extent.
    scaled = copy.copy(gsplat)
    with torch.no_grad():
        scaled.scales = gsplat.scales * extent
        scaled.covs = gsplat.covs * extent * extent
        scaled.covs_inv = gsplat.covs_inv / extent / extent
        for value in (scaled.scales, scaled.covs, scaled.covs_inv):
            if not torch.isfinite(value).all():
                raise ValueError("Gaussian extent produced nonfinite geometry")
        if torch.any(scaled.scales <= 0) or torch.any(torch.diagonal(scaled.covs, dim1=-2, dim2=-1) <= 0):
            raise ValueError("Gaussian extent produced degenerate geometry")
    return scaled


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def normalize_voxel_resolution(values: list[int]) -> np.ndarray:
    if len(values) == 1:
        return np.repeat(np.asarray(values, dtype=np.int64), 3)
    if len(values) == 3:
        return np.asarray(values, dtype=np.int64)
    raise ValueError("voxel resolution requires either one or three integers")


def validate_voxel_bounds(
    bounds_min: np.ndarray, bounds_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
    bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
    if (
        not np.all(np.isfinite(bounds_min))
        or not np.all(np.isfinite(bounds_max))
    ):
        raise ValueError("voxel bounds must be finite")
    if np.any(bounds_max <= bounds_min):
        raise ValueError("every voxel maximum must be greater than its minimum")
    return bounds_min, bounds_max


def validate_grid_within_voxel_bounds(
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    voxel_min: np.ndarray,
    voxel_max: np.ndarray,
) -> None:
    scale = max(1.0, float(np.max(np.abs(np.concatenate([voxel_min, voxel_max])))))
    tolerance = 1e-7 * scale
    if np.any(grid_min < voxel_min - tolerance) or np.any(
        grid_max > voxel_max + tolerance
    ):
        raise ValueError(
            "conservativeness grid bounds must lie inside the GSplatVoxel "
            f"domain [{voxel_min.tolist()}, {voxel_max.tolist()}]"
        )


def map_points_to_voxel_indices(points: np.ndarray, voxel: GSplatVoxel) -> np.ndarray:
    """Map points using the round-and-clamp convention of Voxel.get_indices."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    first_center = voxel.grid_centers[0, 0, 0].detach().cpu().numpy()
    cell_sizes = voxel.cell_sizes.detach().cpu().numpy()
    shape = np.asarray(voxel.non_navigable_grid.shape, dtype=np.int64)
    indices = np.rint((points - first_center) / cell_sizes).astype(np.int64)
    return np.clip(indices, 0, shape - 1)


def make_grid(
    bounds_min: np.ndarray,
    bounds_max: np.ndarray,
    resolution: float,
    max_points: int = 2_000_000,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    bounds_min = np.asarray(bounds_min, dtype=np.float64).reshape(3)
    bounds_max = np.asarray(bounds_max, dtype=np.float64).reshape(3)
    if max_points < 0:
        raise ValueError("max_points must be nonnegative")
    if (
        not np.all(np.isfinite(bounds_min))
        or not np.all(np.isfinite(bounds_max))
    ):
        raise ValueError("grid bounds must be finite")
    if np.any(bounds_max < bounds_min):
        raise ValueError("every grid maximum must be >= its minimum")
    if not math.isfinite(float(resolution)) or resolution <= 0.0:
        raise ValueError("grid resolution must be finite and positive")

    counts = np.floor((bounds_max - bounds_min) / resolution).astype(np.int64) + 1
    point_count = int(np.prod(counts, dtype=np.int64))
    if max_points > 0 and point_count > max_points:
        raise ValueError(
            f"grid contains {point_count:,} points, exceeding the "
            f"--max-grid-points limit of {max_points:,}; increase "
            "--grid-resolution, tighten the bounds, or set the limit to 0"
        )

    axes = [
        bounds_min[axis]
        + resolution * np.arange(counts[axis], dtype=np.float64)
        for axis in range(3)
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    points = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    return points.astype(np.float32), tuple(int(value) for value in counts)


def load_ground_truth_mesh(mesh_path: Path | str) -> trimesh.Trimesh:
    loaded = trimesh.load(os.fspath(mesh_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(
            f"expected a triangle mesh at {mesh_path}, got "
            f"{type(loaded).__name__}"
        )
    if len(loaded.faces) == 0:
        raise ValueError(f"ground-truth mesh has no faces: {mesh_path}")
    return loaded


def validate_watertight_components(mesh: trimesh.Trimesh) -> dict[str, int]:
    if len(mesh.faces) == 0:
        raise ValueError("ground-truth mesh has no connected triangle components")
    if not mesh.is_watertight:
        raise ValueError(
            "ground-truth mesh is not watertight; closed obstacle surfaces "
            "are required to label sphere centers inside an obstacle"
        )
    component_count = int(mesh.body_count)
    return {
        "component_count": component_count,
        "watertight_component_count": component_count,
        "non_watertight_component_count": 0,
    }


def load_dataparser_transform(config_path: Path | str) -> dict:
    transform_path = Path(config_path).resolve().parent / "dataparser_transforms.json"
    if not transform_path.is_file():
        raise FileNotFoundError(
            "source-frame mesh conversion requires Nerfstudio's "
            f"dataparser transform file: {transform_path}; use "
            "--mesh-frame model only if the mesh is already transformed"
        )
    with transform_path.open("r", encoding="utf-8") as stream:
        metadata = json.load(stream)

    transform = np.asarray(metadata.get("transform"), dtype=np.float64)
    if transform.shape == (3, 4):
        homogeneous = np.eye(4, dtype=np.float64)
        homogeneous[:3, :] = transform
    elif transform.shape == (4, 4):
        homogeneous = transform.copy()
    else:
        raise ValueError(
            f"{transform_path} transform must have shape (3, 4) or (4, 4)"
        )
    scale = float(metadata.get("scale", 1.0))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"{transform_path} scale must be finite and positive")
    if not np.all(np.isfinite(homogeneous)):
        raise ValueError(f"{transform_path} transform must be finite")

    model_transform = np.eye(4, dtype=np.float64)
    model_transform[:3, :] = scale * homogeneous[:3, :]
    return {
        "path": str(transform_path),
        "transform": homogeneous[:3, :].tolist(),
        "scale": scale,
        "model_transform": model_transform.tolist(),
    }


def transform_mesh_to_model(
    mesh: trimesh.Trimesh, config_path: Path | str
) -> tuple[trimesh.Trimesh, dict]:
    transform_metadata = load_dataparser_transform(config_path)
    transformed = mesh.copy()
    transformed.apply_transform(
        np.asarray(transform_metadata["model_transform"], dtype=np.float64)
    )
    return transformed, transform_metadata


def _open3d_scene(mesh: trimesh.Trimesh):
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
    backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return solid-mesh sphere collisions and unsigned surface distances."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("ground-truth query points must be finite")
    if not math.isfinite(float(sphere_radius)) or sphere_radius <= 0.0:
        raise ValueError("sphere radius must be finite and positive")
    if int(chunk_size) <= 0:
        raise ValueError("mesh chunk size must be positive")
    if backend == "auto":
        backend = "open3d" if o3d is not None else "trimesh"
    if backend not in {"open3d", "trimesh"}:
        raise ValueError(f"unknown ground-truth backend: {backend}")
    if backend == "open3d" and o3d is None:
        raise ImportError("Open3D ground-truth backend requested but unavailable")

    collisions = np.zeros(len(points), dtype=bool)
    distances = np.empty(len(points), dtype=np.float64)
    tolerance = max(1e-9, 1e-7 * float(sphere_radius))
    components = (
        [mesh]
        if int(mesh.body_count) <= 1
        else mesh.split(only_watertight=False, repair=False)
    )
    if any(not component.is_watertight for component in components):
        raise ValueError("a ground-truth mesh component is not watertight")

    if backend == "open3d":
        distance_scene = _open3d_scene(mesh)
        for start in range(0, len(points), int(chunk_size)):
            end = min(start + int(chunk_size), len(points))
            batch = np.asarray(points[start:end], dtype=np.float32)
            query = o3d.core.Tensor(batch)
            batch_distance = distance_scene.compute_distance(query).numpy()
            distances[start:end] = batch_distance
            collisions[start:end] = (
                batch_distance <= float(sphere_radius) + tolerance
            )
        del distance_scene

        # Do not retain one RaycastingScene per connected component. Large
        # meshes can contain hundreds of components, and Open3D may segfault
        # while constructing that many native scenes concurrently. Query one
        # component at a time to preserve union-of-solids occupancy semantics.
        for component in components:
            bounds = np.asarray(component.bounds, dtype=np.float32)
            candidates = (
                ~collisions
                & np.all(points >= bounds[0], axis=1)
                & np.all(points <= bounds[1], axis=1)
            )
            candidate_indices = np.flatnonzero(candidates)
            if not len(candidate_indices):
                continue
            component_scene = _open3d_scene(component)
            for start in range(0, len(candidate_indices), int(chunk_size)):
                indices = candidate_indices[start : start + int(chunk_size)]
                inside = (
                    component_scene.compute_occupancy(
                        o3d.core.Tensor(
                            np.asarray(points[indices], dtype=np.float32)
                        )
                    ).numpy()
                    > 0.5
                )
                collisions[indices[inside]] = True
            del component_scene
        return collisions, distances

    proximity = trimesh.proximity.ProximityQuery(mesh)
    fallback_chunk = min(int(chunk_size), 256)
    for start in range(0, len(points), fallback_chunk):
        end = min(start + fallback_chunk, len(points))
        batch = points[start:end]
        _, batch_distance, _ = proximity.on_surface(batch)
        distances[start:end] = batch_distance
        batch_collision = batch_distance <= float(sphere_radius) + tolerance
        for component in components:
            candidates = (
                ~batch_collision
                & np.all(batch >= component.bounds[0], axis=1)
                & np.all(batch <= component.bounds[1], axis=1)
            )
            if not np.any(candidates):
                continue
            candidate_indices = np.flatnonzero(candidates)
            inside = component.contains(batch[candidate_indices])
            batch_collision[candidate_indices[inside]] = True
        collisions[start:end] = batch_collision
    return collisions, distances


def resolve_gt_backend(requested: str) -> str:
    if requested == "auto":
        return "open3d" if o3d is not None else "trimesh"
    return requested


def confusion_metrics(estimated_collision, gt_collision) -> dict:
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    gt = np.asarray(gt_collision, dtype=bool).reshape(-1)
    if estimated.shape != gt.shape:
        raise ValueError("estimated and ground-truth labels must have equal shape")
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


def classification_error_masks(estimated_collision, gt_collision):
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    gt = np.asarray(gt_collision, dtype=bool).reshape(-1)
    if estimated.shape != gt.shape:
        raise ValueError("estimated and ground-truth labels must have equal shape")
    return estimated & ~gt, ~estimated & gt


def distance_report(mask, distances):
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    distances = np.asarray(distances, dtype=np.float64).reshape(-1)
    if len(mask) != len(distances):
        raise ValueError("distance and classification arrays must have equal length")
    indices = np.flatnonzero(mask)
    values = distances[indices]
    return indices, values, {
        "count": int(len(values)),
        "mean": float(values.mean()) if len(values) else None,
        "min": float(values.min()) if len(values) else None,
        "max": float(values.max()) if len(values) else None,
    }


def print_distance_summary(label: str, summary: dict) -> None:
    """Print one nearest-GT-surface distance summary like SVRaster."""
    if summary["mean"] is None:
        print(f"[{label}] count=0, mean=n/a")
        return
    print(
        f"[{label}] nearest GT surface distance: "
        f"count={summary['count']:,}, mean={summary['mean']:.6f}, "
        f"min={summary['min']:.6f}, max={summary['max']:.6f}"
    )


def save_distance_violinplot(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
    output_path: Path | str,
    show: bool = False,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [
        ("Estimated +", np.asarray(positive_distances), "#60a5fa"),
        ("Estimated -", np.asarray(negative_distances), "#4ade80"),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    labels = []
    for position, (name, values, color) in enumerate(groups, start=1):
        finite_values = values[np.isfinite(values)]
        if len(finite_values) > 100_000:
            indices = np.linspace(
                0, len(finite_values) - 1, 100_000, dtype=np.int64
            )
            density_values = finite_values[indices]
        else:
            density_values = finite_values
        labels.append(f"{name}\n(n={len(finite_values):,})")
        if len(density_values) >= 2 and np.ptp(density_values) > 1e-12:
            violin = ax.violinplot(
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
        elif len(finite_values):
            ax.scatter([position], [finite_values[0]], color=color, marker="D")
        else:
            ax.text(
                position,
                0.5,
                "No queries",
                transform=ax.get_xaxis_transform(),
                ha="center",
            )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_title(
        "Estimated Collision Classification Distance\n"
        "to Nearest Ground-Truth Surface"
    )
    ax.set_ylabel("Unsigned center-to-surface distance")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def select_error_label_entries(
    error_mask: np.ndarray,
    max_labels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return error-local label numbers and their original query indices."""
    query_indices = np.flatnonzero(
        np.asarray(error_mask, dtype=bool).reshape(-1)
    )
    label_numbers = np.arange(len(query_indices), dtype=np.int64)
    max_labels = int(max_labels)
    if max_labels < 0:
        raise ValueError("max_labels must be nonnegative")
    if max_labels == 0 or len(query_indices) <= max_labels:
        return label_numbers, query_indices
    selected = np.linspace(
        0, len(query_indices) - 1, max_labels, dtype=np.int64
    )
    return label_numbers[selected], query_indices[selected]


def select_visualization_ellipsoid_indices(
    means: np.ndarray,
    covariances: np.ndarray,
    voxel_min: np.ndarray,
    voxel_max: np.ndarray,
    max_ellipsoids: int = 50_000,
) -> tuple[np.ndarray, int]:
    """Select one-sigma Gaussian AABBs overlapping the voxel domain."""
    means = np.asarray(means, dtype=np.float64)
    covariances = np.asarray(covariances, dtype=np.float64)
    if means.ndim != 2 or means.shape[1] != 3:
        raise ValueError("ellipsoid means must have shape (N, 3)")
    if covariances.shape != (len(means), 3, 3):
        raise ValueError("ellipsoid covariances must have shape (N, 3, 3)")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariances)):
        raise ValueError("ellipsoid means and covariances must be finite")
    if int(max_ellipsoids) < 0:
        raise ValueError("max_ellipsoids must be nonnegative")

    voxel_min, voxel_max = validate_voxel_bounds(voxel_min, voxel_max)
    diagonal = np.diagonal(covariances, axis1=1, axis2=2)
    if np.any(diagonal < -1e-12):
        raise ValueError("ellipsoid covariance diagonals must be nonnegative")
    axis_aligned_radii = np.sqrt(np.maximum(diagonal, 0.0))
    lower = means - axis_aligned_radii
    upper = means + axis_aligned_radii
    overlap = np.all(upper >= voxel_min, axis=1) & np.all(
        lower <= voxel_max, axis=1
    )
    candidates = np.flatnonzero(overlap)
    candidate_count = int(len(candidates))
    if max_ellipsoids > 0 and candidate_count > max_ellipsoids:
        selected = np.linspace(
            0, candidate_count - 1, int(max_ellipsoids), dtype=np.int64
        )
        candidates = candidates[selected]
    return candidates.astype(np.int64, copy=False), candidate_count


def quaternion_wxyz_to_rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Convert finite, nonzero WXYZ quaternions to rotation matrices."""
    quaternions = np.asarray(quaternions, dtype=np.float64)
    if quaternions.ndim != 2 or quaternions.shape[1] != 4:
        raise ValueError("ellipsoid quaternions must have shape (N, 4)")
    if not np.all(np.isfinite(quaternions)):
        raise ValueError("ellipsoid quaternions must be finite")
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("ellipsoid quaternions must be nonzero")
    normalized = quaternions / norms[:, None]
    w, x, y, z = normalized.T
    rotations = np.empty((len(quaternions), 3, 3), dtype=np.float64)
    rotations[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotations[:, 0, 1] = 2.0 * (x * y - z * w)
    rotations[:, 0, 2] = 2.0 * (x * z + y * w)
    rotations[:, 1, 0] = 2.0 * (x * y + z * w)
    rotations[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotations[:, 1, 2] = 2.0 * (y * z - x * w)
    rotations[:, 2, 0] = 2.0 * (x * z - y * w)
    rotations[:, 2, 1] = 2.0 * (y * z + x * w)
    rotations[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rotations


def build_ellipsoid_visualization_mesh(
    means: np.ndarray,
    rotations: np.ndarray,
    scales: np.ndarray,
    resolution: int = 4,
):
    """Build one vectorized Open3D mesh for one-sigma ellipsoids."""
    if o3d is None:
        raise RuntimeError("Open3D is required to build the ellipsoid mesh")
    means = np.asarray(means, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    scales = np.asarray(scales, dtype=np.float64)
    if means.ndim != 2 or means.shape[1] != 3:
        raise ValueError("ellipsoid means must have shape (N, 3)")
    if rotations.shape != (len(means), 3, 3):
        raise ValueError("ellipsoid rotations must have shape (N, 3, 3)")
    if scales.shape != means.shape:
        raise ValueError("ellipsoid scales must have shape (N, 3)")
    if not (
        np.all(np.isfinite(means))
        and np.all(np.isfinite(rotations))
        and np.all(np.isfinite(scales))
    ):
        raise ValueError("ellipsoid geometry must be finite")
    if np.any(scales <= 0.0):
        raise ValueError("ellipsoid scales must be positive")
    if int(resolution) < 2:
        raise ValueError("ellipsoid mesh resolution must be at least 2")
    if len(means) == 0:
        return None

    sphere = o3d.geometry.TriangleMesh.create_sphere(resolution=int(resolution))
    unit_vertices = np.asarray(sphere.vertices, dtype=np.float64)
    unit_triangles = np.asarray(sphere.triangles, dtype=np.int64)
    local_vertices = unit_vertices[None, :, :] * scales[:, None, :]
    vertices = (
        np.einsum("nij,nvj->nvi", rotations, local_vertices)
        + means[:, None, :]
    ).reshape(-1, 3)
    vertex_count = len(unit_vertices)
    triangle_offsets = (
        vertex_count * np.arange(len(means), dtype=np.int64)
    )[:, None, None]
    triangles = (
        unit_triangles[None, :, :] + triangle_offsets
    ).reshape(-1, 3)

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(vertices),
        o3d.utility.Vector3iVector(triangles.astype(np.int32)),
    )
    mesh.paint_uniform_color([0.20, 0.60, 0.95])
    mesh.compute_vertex_normals()
    return mesh


def _transparent_material(rgb: tuple[float, float, float], alpha: float):
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultLitTransparency"
    material.base_color = [*rgb, float(alpha)]
    return material


def validate_visualization_environment() -> None:
    """Fail early when the requested interactive viewer cannot be opened."""
    if o3d is None:
        raise RuntimeError(
            "--visualize requires Open3D; install it in the splatnav environment"
        )
    if not (
        hasattr(o3d.visualization, "draw")
        and hasattr(o3d.visualization, "O3DVisualizer")
    ):
        raise RuntimeError(
            "--visualize requires an Open3D version with O3DVisualizer support"
        )
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise RuntimeError(
            "--visualize requires a graphical display; set DISPLAY/WAYLAND_DISPLAY "
            "or omit --visualize for a headless run"
        )


def visualize_classification_errors(
    gt_mesh: trimesh.Trimesh,
    gsplat,
    voxel_min: np.ndarray,
    voxel_max: np.ndarray,
    query_points: np.ndarray,
    estimated_collision: np.ndarray,
    gt_collision: np.ndarray,
    max_ellipsoids: int = 50_000,
    point_size: float = 9.0,
    max_false_positive_labels: int = 500,
    max_false_negative_labels: int = 500,
) -> None:
    """Show the GT mesh, Gaussian ellipsoids, and FP/FN query points."""
    validate_visualization_environment()

    query_points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    false_positive, false_negative = classification_error_masks(
        estimated_collision, gt_collision
    )
    if len(query_points) != len(false_positive):
        raise ValueError("query points and collision labels must have equal length")

    means = gsplat.means.detach().cpu().numpy()
    covariances = gsplat.covs.detach().cpu().numpy()
    ellipsoid_indices, overlapping_count = select_visualization_ellipsoid_indices(
        means,
        covariances,
        voxel_min,
        voxel_max,
        max_ellipsoids=max_ellipsoids,
    )
    if len(ellipsoid_indices) < overlapping_count:
        print(
            f"[VIS][WARN] displaying {len(ellipsoid_indices):,}/"
            f"{overlapping_count:,} voxel-overlapping ellipsoids."
        )

    selected = torch.as_tensor(
        ellipsoid_indices, dtype=torch.int64, device=gsplat.means.device
    )
    rotations = quaternion_wxyz_to_rotation_matrices(
        gsplat.rots[selected].detach().cpu().numpy()
    )
    ellipsoid_mesh = build_ellipsoid_visualization_mesh(
        gsplat.means[selected].detach().cpu().numpy(),
        rotations,
        gsplat.scales[selected].detach().cpu().numpy(),
    )

    scene_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(
            np.asarray(gt_mesh.vertices, dtype=np.float64)
        ),
        o3d.utility.Vector3iVector(
            np.asarray(gt_mesh.faces, dtype=np.int32)
        ),
    )
    scene_mesh.paint_uniform_color([0.72, 0.72, 0.72])
    scene_mesh.compute_vertex_normals()

    geometries = [
        {
            "name": "GT mesh",
            "geometry": scene_mesh,
            "material": _transparent_material((0.72, 0.72, 0.72), 0.45),
            "group": "Context",
        }
    ]
    if ellipsoid_mesh is not None:
        geometries.append(
            {
                "name": "Gaussian ellipsoids",
                "geometry": ellipsoid_mesh,
                "material": _transparent_material((0.20, 0.60, 0.95), 0.35),
                "group": "Context",
            }
        )

    def add_error_points(mask: np.ndarray, color: list[float], name: str) -> None:
        if not np.any(mask):
            return
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(query_points[mask])
        cloud.paint_uniform_color(color)
        geometries.append(
            {"name": name, "geometry": cloud, "group": "Errors"}
        )

    add_error_points(false_positive, [1.0, 0.55, 0.0], "False positives")
    add_error_points(false_negative, [1.0, 0.0, 0.85], "False negatives")
    fp_label_numbers, fp_query_indices = select_error_label_entries(
        false_positive, max_false_positive_labels
    )
    fn_label_numbers, fn_query_indices = select_error_label_entries(
        false_negative, max_false_negative_labels
    )
    print(
        "[VIS] legend: GT mesh=gray, Gaussian ellipsoids=blue, "
        f"false positives=orange({int(false_positive.sum()):,}), "
        f"false negatives=magenta({int(false_negative.sum()):,})."
    )
    print(
        f"[VIS] ellipsoids={len(ellipsoid_indices):,}/{overlapping_count:,}; "
        f"labels: FP={len(fp_query_indices):,}/"
        f"{int(false_positive.sum()):,}, FN={len(fn_query_indices):,}/"
        f"{int(false_negative.sum()):,}."
    )

    def add_error_labels(window) -> None:
        window.clear_3d_labels()
        for label_number, query_index in zip(fp_label_numbers, fp_query_indices):
            window.add_3d_label(
                query_points[query_index].astype(np.float32),
                f"FP {int(label_number)}",
            )
        for label_number, query_index in zip(fn_label_numbers, fn_query_indices):
            window.add_3d_label(
                query_points[query_index].astype(np.float32),
                f"FN {int(label_number)}",
            )

    context_names = ["GT mesh"]
    if ellipsoid_mesh is not None:
        context_names.append("Gaussian ellipsoids")

    def hide_context(window) -> None:
        for name in context_names:
            window.show_geometry(name, False)

    def show_context(window) -> None:
        for name in context_names:
            window.show_geometry(name, True)

    def hide_labels(window) -> None:
        window.clear_3d_labels()

    try:
        o3d.visualization.draw(
            geometry=geometries,
            title="SplatNav Conservativeness: Ellipsoids + GT Mesh",
            width=1400,
            height=900,
            bg_color=(1.0, 1.0, 1.0, 1.0),
            show_ui=True,
            point_size=max(1, int(round(point_size))),
            actions=[
                ("Errors only (hide mesh/ellipsoids)", hide_context),
                ("Show mesh + ellipsoids", show_context),
                ("Hide labels", hide_labels),
                ("Show labels", add_error_labels),
            ],
            on_init=add_error_labels,
        )
    except Exception as exc:
        raise RuntimeError(
            "Open3D could not open the conservativeness viewer; verify that "
            "a graphical display is available"
        ) from exc


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    return torch.device(requested)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare SplatPlan's GSplatVoxel occupancy against a watertight "
            "ground-truth mesh over an independently sampled 3D grid."
        )
    )
    parser.add_argument("config", help="Path to a Nerfstudio config.yml")
    parser.add_argument("--mesh", required=True, help="Ground-truth mesh path")
    parser.add_argument(
        "--mesh-frame",
        choices=("source", "model"),
        default="source",
        help=(
            "Mesh coordinate frame; source applies dataparser_transforms.json "
            "and model leaves vertices unchanged (default: source)"
        ),
    )
    parser.add_argument("--sphere-radius", type=positive_float, required=True)
    parser.add_argument(
        "--gaussian-extent", type=positive_float, default=1.0,
        help="Gaussian axis multiplier (k standard deviations); default 1 reproduces native A* occupancy; robot radius stays fixed",
    )
    parser.add_argument(
        "--voxel-min",
        nargs=3,
        type=float,
        required=True,
        metavar=("X", "Y", "Z"),
        help="GSplatVoxel lower bounds",
    )
    parser.add_argument(
        "--voxel-max",
        nargs=3,
        type=float,
        required=True,
        metavar=("X", "Y", "Z"),
        help="GSplatVoxel upper bounds",
    )
    parser.add_argument(
        "--voxel-resolution",
        nargs="+",
        type=positive_int,
        required=True,
        metavar="N",
        help="GSplatVoxel cell counts: one value or three XYZ values",
    )
    parser.add_argument("--grid-resolution", type=positive_float, required=True)
    parser.add_argument("--grid-min", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--grid-max", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument(
        "--max-grid-points",
        type=int,
        default=2_000_000,
        help="Safety cap; 0 disables it (default: 2000000)",
    )
    parser.add_argument(
        "--gt-backend",
        choices=("auto", "open3d", "trimesh"),
        default="auto",
    )
    parser.add_argument("--mesh-chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    parser.add_argument(
        "--output-prefix", default="conservativeness", help="Output file prefix"
    )
    parser.add_argument(
        "--summary-only", action="store_true", help="Skip per-query NPZ output"
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Open an interactive ellipsoid/GT-mesh error viewer",
    )
    parser.add_argument(
        "--max-visualization-ellipsoids",
        type=int,
        default=50_000,
        help="Maximum displayed ellipsoids; 0 shows all (default: 50000)",
    )
    parser.add_argument(
        "--error-point-size",
        type=positive_float,
        default=9.0,
        help="Open3D FP/FN point size (default: 9)",
    )
    parser.add_argument(
        "--max-false-positive-labels",
        type=int,
        default=500,
        help="Maximum numbered FP labels; 0 labels all (default: 500)",
    )
    parser.add_argument(
        "--max-false-negative-labels",
        type=int,
        default=500,
        help="Maximum numbered FN labels; 0 labels all (default: 500)",
    )
    parsed = parser.parse_args(argv)

    if (parsed.grid_min is None) != (parsed.grid_max is None):
        parser.error("--grid-min and --grid-max must be provided together")
    if parsed.max_grid_points < 0:
        parser.error("--max-grid-points must be nonnegative")
    if parsed.mesh_chunk_size <= 0:
        parser.error("--mesh-chunk-size must be positive")
    if parsed.max_visualization_ellipsoids < 0:
        parser.error("--max-visualization-ellipsoids must be nonnegative")
    if parsed.max_false_positive_labels < 0:
        parser.error("--max-false-positive-labels must be nonnegative")
    if parsed.max_false_negative_labels < 0:
        parser.error("--max-false-negative-labels must be nonnegative")
    if len(parsed.voxel_resolution) not in {1, 3}:
        parser.error("--voxel-resolution requires either one or three integers")
    return parsed


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).resolve()
    mesh_path = Path(args.mesh).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Nerfstudio config not found: {config_path}")
    if not mesh_path.is_file():
        raise FileNotFoundError(f"ground-truth mesh not found: {mesh_path}")
    if args.visualize:
        validate_visualization_environment()

    device = resolve_device(args.device)
    voxel_bounds_min, voxel_bounds_max = validate_voxel_bounds(
        args.voxel_min, args.voxel_max
    )
    voxel_resolution = normalize_voxel_resolution(args.voxel_resolution)

    if args.grid_min is None:
        bounds_min = voxel_bounds_min.copy()
        bounds_max = voxel_bounds_max.copy()
        bounds_source = "voxel_bounds"
    else:
        bounds_min = np.asarray(args.grid_min, dtype=np.float64)
        bounds_max = np.asarray(args.grid_max, dtype=np.float64)
        bounds_source = "command_line"
    validate_grid_within_voxel_bounds(
        bounds_min,
        bounds_max,
        voxel_bounds_min,
        voxel_bounds_max,
    )

    print(f"[CONFIG] model={config_path}, device={device}")
    print(f"[GT] loading mesh: {mesh_path}")
    mesh = load_ground_truth_mesh(mesh_path)
    if args.mesh_frame == "source":
        mesh, transform_metadata = transform_mesh_to_model(mesh, config_path)
        print(f"[GT] transformed source mesh using {transform_metadata['path']}")
    else:
        transform_metadata = None
        print("[GT] mesh is already in the model frame")
    topology = validate_watertight_components(mesh)
    print(
        f"[GT] watertight components={topology['component_count']:,}, "
        f"faces={len(mesh.faces):,}, vertices={len(mesh.vertices):,}"
    )

    points, grid_shape = make_grid(
        bounds_min,
        bounds_max,
        args.grid_resolution,
        max_points=args.max_grid_points,
    )
    print(
        f"[GRID] source={bounds_source}, min={bounds_min.tolist()}, "
        f"max={bounds_max.tolist()}, shape={grid_shape}, points={len(points):,}"
    )

    gt_start = time.perf_counter()
    gt_backend = resolve_gt_backend(args.gt_backend)
    gt_collision, gt_surface_distance = mesh_sphere_collisions(
        mesh,
        points,
        args.sphere_radius,
        chunk_size=args.mesh_chunk_size,
        backend=gt_backend,
    )
    gt_seconds = time.perf_counter() - gt_start
    print(
        f"[GT] backend={gt_backend}, collisions={int(gt_collision.sum()):,}/"
        f"{len(points):,}, time={gt_seconds:.3f}s"
    )

    # Importing the loader initializes Nerfstudio, so keep it out of module
    # import paths used for lightweight geometry/metric checks.
    from splat.splat_utils import GSplatLoader
    from initialization.grid_utils import GSplatVoxel

    model_load_start = time.perf_counter()
    gsplat = GSplatLoader(config_path, device)
    model_load_seconds = time.perf_counter() - model_load_start

    extent_start = time.perf_counter()
    gsplat = scale_gaussian_extent(gsplat, args.gaussian_extent)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    extent_seconds = time.perf_counter() - extent_start
    print(f"[Gaussian] extent={args.gaussian_extent:g}, opacity_filter=none")

    voxel_lower = torch.as_tensor(
        voxel_bounds_min,
        dtype=gsplat.means.dtype,
        device=device,
    )
    voxel_upper = torch.as_tensor(
        voxel_bounds_max,
        dtype=gsplat.means.dtype,
        device=device,
    )
    if len(args.voxel_resolution) == 1:
        voxel_resolution_arg = int(args.voxel_resolution[0])
    else:
        voxel_resolution_arg = torch.as_tensor(
            voxel_resolution,
            dtype=torch.int64,
            device=device,
        )

    voxel_start = time.perf_counter()
    gsplat_voxel = GSplatVoxel(
        gsplat,
        lower_bound=voxel_lower,
        upper_bound=voxel_upper,
        resolution=voxel_resolution_arg,
        radius=args.sphere_radius,
        device=device,
    )
    voxel_seconds = time.perf_counter() - voxel_start
    occupied_grid = gsplat_voxel.non_navigable_grid.detach().cpu().numpy()
    occupied_count = int(np.count_nonzero(occupied_grid))
    print(
        f"[VOXEL] shape={tuple(occupied_grid.shape)}, "
        f"occupied={occupied_count:,}/{occupied_grid.size:,}, "
        f"cell_sizes={gsplat_voxel.cell_sizes.detach().cpu().tolist()}, "
        f"build={voxel_seconds:.3f}s"
    )

    estimated_start = time.perf_counter()
    voxel_indices = map_points_to_voxel_indices(points, gsplat_voxel)
    estimated_collision = occupied_grid[
        voxel_indices[:, 0], voxel_indices[:, 1], voxel_indices[:, 2]
    ]
    estimated_seconds = time.perf_counter() - estimated_start

    metrics = confusion_metrics(estimated_collision, gt_collision)
    false_positive, false_negative = classification_error_masks(
        estimated_collision, gt_collision
    )
    false_positive_indices, false_positive_distances, fp_summary = distance_report(
        false_positive, gt_surface_distance
    )
    false_negative_indices = np.flatnonzero(false_negative)
    positive_indices, positive_distances, positive_summary = distance_report(
        estimated_collision, gt_surface_distance
    )
    negative_indices, negative_distances, negative_summary = distance_report(
        ~estimated_collision, gt_surface_distance
    )

    output_prefix = Path(args.output_prefix).resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(str(output_prefix) + ".json")
    npz_path = Path(str(output_prefix) + ".npz")
    plot_path = Path(
        str(output_prefix)
        + "_estimated_collision_gt_surface_distance_violinplot.png"
    )
    summary = {
        "config": str(config_path),
        "mesh_path": str(mesh_path),
        "mesh_input_frame": args.mesh_frame,
        "dataparser_transform": transform_metadata,
        "mesh_watertight": bool(mesh.is_watertight),
        "mesh_component_count": topology["component_count"],
        "mesh_vertex_count": int(len(mesh.vertices)),
        "mesh_face_count": int(len(mesh.faces)),
        "device": str(device),
        "estimated_collision_source": "gsplat_voxel",
        "voxel_query_mapping": "nearest_center_round_clamp",
        "gaussian_count": int(len(gsplat.means)),
        "gaussian_opacity_filter": None,
        "gaussian_extent": float(args.gaussian_extent),
        "grid_points_sha256": hashlib.sha256(points.tobytes()).hexdigest(),
        "gt_labels_sha256": hashlib.sha256(gt_collision.tobytes()).hexdigest(),
        "sphere_radius": float(args.sphere_radius),
        "voxel_min": voxel_bounds_min.tolist(),
        "voxel_max": voxel_bounds_max.tolist(),
        "voxel_resolution": voxel_resolution.tolist(),
        "voxel_shape": list(occupied_grid.shape),
        "voxel_cell_sizes": (
            gsplat_voxel.cell_sizes.detach().cpu().tolist()
        ),
        "voxel_occupied_count": occupied_count,
        "voxel_occupied_fraction": float(occupied_count / occupied_grid.size),
        "voxel_robot_kernel_shape": list(gsplat_voxel.robot_mask.shape),
        "voxel_robot_kernel_active_count": int(
            gsplat_voxel.robot_mask.count_nonzero().detach().cpu().item()
        ),
        "grid_resolution": float(args.grid_resolution),
        "grid_min": bounds_min.tolist(),
        "grid_max": bounds_max.tolist(),
        "grid_bounds_source": bounds_source,
        "grid_shape": list(grid_shape),
        "gt_backend": gt_backend,
        "metrics": metrics,
        "false_positive_gt_surface_distance": fp_summary,
        "estimated_positive_gt_surface_distance": positive_summary,
        "estimated_negative_gt_surface_distance": negative_summary,
        "timing_seconds": {
            "ground_truth": float(gt_seconds),
            "model_load": float(model_load_seconds),
            "gaussian_extent": float(extent_seconds),
            "voxel_generation": float(voxel_seconds),
            "voxel_label_lookup": float(estimated_seconds),
            "voxel_label_lookup_per_point": (
                float(estimated_seconds / len(points)) if len(points) else 0.0
            ),
        },
        "estimated_collision_gt_surface_distance_violinplot": str(plot_path),
    }
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)

    if not args.summary_only:
        np.savez_compressed(
            npz_path,
            points=points,
            voxel_indices=voxel_indices,
            voxel_shape=np.asarray(occupied_grid.shape, dtype=np.int64),
            voxel_cell_sizes=(
                gsplat_voxel.cell_sizes.detach().cpu().numpy()
            ),
            gt_collision=gt_collision,
            estimated_collision=estimated_collision,
            gt_surface_distance=gt_surface_distance.astype(np.float32),
            false_positive_indices=false_positive_indices.astype(np.int64),
            false_positive_points=points[false_positive_indices],
            false_positive_gt_surface_distance=(
                false_positive_distances.astype(np.float32)
            ),
            false_negative_indices=false_negative_indices.astype(np.int64),
            estimated_positive_indices=positive_indices.astype(np.int64),
            estimated_positive_points=points[positive_indices],
            estimated_positive_gt_collision=gt_collision[positive_indices],
            estimated_positive_gt_surface_distance=(
                positive_distances.astype(np.float32)
            ),
            estimated_negative_indices=negative_indices.astype(np.int64),
            estimated_negative_gt_collision=gt_collision[negative_indices],
            estimated_negative_gt_surface_distance=(
                negative_distances.astype(np.float32)
            ),
        )
    save_distance_violinplot(
        positive_distances,
        negative_distances,
        plot_path,
        show=args.visualize,
    )

    print(json.dumps(metrics, indent=2))
    print_distance_summary("FP Distance", fp_summary)
    print_distance_summary("Estimated+ Distance", positive_summary)
    print_distance_summary("Estimated− Distance", negative_summary)
    print(
        f"[RESULT] conservative={metrics['conservative']}, "
        f"exact_match={metrics['exact_match']}"
    )
    print(f"[OUTPUT] summary: {json_path}")
    if not args.summary_only:
        print(f"[OUTPUT] per-query data: {npz_path}")
    print(f"[OUTPUT] distance plot: {plot_path}")
    if args.visualize:
        visualize_classification_errors(
            mesh,
            gsplat,
            voxel_bounds_min,
            voxel_bounds_max,
            points,
            estimated_collision,
            gt_collision,
            max_ellipsoids=args.max_visualization_ellipsoids,
            point_size=args.error_point_size,
            max_false_positive_labels=args.max_false_positive_labels,
            max_false_negative_labels=args.max_false_negative_labels,
        )


if __name__ == "__main__":
    main()
