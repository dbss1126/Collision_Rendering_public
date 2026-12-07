"""Ground-truth mesh evaluation helpers for collision conservativeness."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import trimesh

try:
    import open3d as o3d
except ImportError:
    o3d = None


def load_ground_truth_mesh(mesh_path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(mesh_path, process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.to_mesh()
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(
            f"expected a triangle mesh at {mesh_path}, got "
            f"{type(loaded).__name__}")
    if len(loaded.faces) == 0:
        raise ValueError(f"ground-truth mesh has no faces: {mesh_path}")
    return loaded


def _mesh_is_watertight_memory_bounded(mesh: trimesh.Trimesh) -> bool:
    """Check triangle edge multiplicity without building a component graph."""
    faces = np.asarray(mesh.faces)
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        return False
    if np.any(faces < 0):
        return False
    if np.any(
            (faces[:, 0] == faces[:, 1]) |
            (faces[:, 1] == faces[:, 2]) |
            (faces[:, 2] == faces[:, 0])):
        return False
    if int(faces.max()) >= 2**32:
        raise ValueError(
            "[GT] watertightness reporting supports fewer than 2^32 vertices")

    edge_keys = np.empty(len(faces) * 3, dtype=np.uint64)
    for edge_idx, (first, second) in enumerate(((0, 1), (1, 2), (2, 0))):
        low = np.minimum(faces[:, first], faces[:, second]).astype(
            np.uint64, copy=False)
        high = np.maximum(faces[:, first], faces[:, second]).astype(
            np.uint64, copy=False)
        edge_keys[edge_idx * len(faces):(edge_idx + 1) * len(faces)] = (
            (low << np.uint64(32)) | high)
    edge_keys.sort()
    group_starts = np.concatenate((
        np.array([0], dtype=np.int64),
        np.flatnonzero(edge_keys[1:] != edge_keys[:-1]) + 1,
        np.array([len(edge_keys)], dtype=np.int64)))
    return bool(np.all(np.diff(group_starts) == 2))


def validate_watertight_components(
        mesh: trimesh.Trimesh) -> dict[str, int | bool | None]:
    """Report global watertightness without building component adjacency."""
    if len(mesh.faces) == 0:
        raise ValueError("[GT] mesh contains no connected triangle components")
    return {
        "mesh_watertight": _mesh_is_watertight_memory_bounded(mesh),
        # Component topology is deliberately skipped: Trimesh body_count and
        # split build a large face graph and can exhaust RAM after the voxel
        # model has already been loaded.
        "component_count": None,
        "watertight_component_count": None,
        "non_watertight_component_count": None,
    }


def _open3d_scene(mesh: trimesh.Trimesh):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)))
    return scene


def mesh_sphere_collisions(
        mesh: trimesh.Trimesh,
        points: np.ndarray,
        sphere_radius: float,
        chunk_size: int = 100_000,
        backend: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Return sphere-to-surface collisions and unsigned surface distances.

    GT collision is intentionally based only on whether the query sphere
    reaches the triangle surface. Mesh containment is not evaluated, so a
    sphere wholly inside a closed component without touching its surface is
    classified as free.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if chunk_size <= 0:
        raise ValueError("GT mesh chunk size must be positive")
    if backend == "auto":
        backend = "open3d" if o3d is not None else "trimesh"
    if backend not in {"open3d", "trimesh"}:
        raise ValueError(f"unknown GT backend: {backend}")
    if backend == "open3d" and o3d is None:
        raise ImportError("Open3D GT backend requested but open3d is unavailable")

    collisions = np.zeros(len(points), dtype=bool)
    distances = np.empty(len(points), dtype=np.float64)
    if not len(points):
        return collisions, distances

    tolerance = max(1e-9, 1e-7 * float(sphere_radius))

    if backend == "open3d":
        distance_scene = _open3d_scene(mesh)
        for start in range(0, len(points), int(chunk_size)):
            end = min(start + int(chunk_size), len(points))
            batch = np.asarray(points[start:end], dtype=np.float32)
            query = o3d.core.Tensor(batch)
            batch_distance = distance_scene.compute_distance(query).numpy()
            distances[start:end] = batch_distance
            collisions[start:end] = (
                batch_distance <= float(sphere_radius) + tolerance)
        return collisions, distances

    proximity = trimesh.proximity.ProximityQuery(mesh)
    fallback_chunk = min(int(chunk_size), 256)
    for start in range(0, len(points), fallback_chunk):
        end = min(start + fallback_chunk, len(points))
        batch = points[start:end]
        _, batch_distance, _ = proximity.on_surface(batch)
        distances[start:end] = batch_distance
        collisions[start:end] = (
            batch_distance <= float(sphere_radius) + tolerance)
    return collisions, distances


def confusion_metrics(estimated_collision, gt_collision) -> dict:
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    gt = np.asarray(gt_collision, dtype=bool).reshape(-1)
    if estimated.shape != gt.shape:
        raise ValueError("estimated and GT collision arrays must have equal shape")
    tp = int(np.count_nonzero(estimated & gt))
    tn = int(np.count_nonzero(~estimated & ~gt))
    fp = int(np.count_nonzero(estimated & ~gt))
    fn = int(np.count_nonzero(~estimated & gt))

    def ratio(a, b):
        return float(a / b) if b else 0.0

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
        raise ValueError("estimated and GT collision arrays must have equal shape")
    return estimated & ~gt, ~estimated & gt


def _distance_report(mask, distances):
    indices = np.flatnonzero(np.asarray(mask, dtype=bool).reshape(-1))
    values = np.asarray(distances, dtype=np.float64).reshape(-1)[indices]
    return indices, values, {
        "count": int(len(values)),
        "mean": float(values.mean()) if len(values) else None,
        "min": float(values.min()) if len(values) else None,
        "max": float(values.max()) if len(values) else None,
    }


def false_positive_surface_distance_report(
        estimated_collision, gt_collision, gt_surface_distance):
    false_positive, _ = classification_error_masks(
        estimated_collision, gt_collision)
    return _distance_report(false_positive, gt_surface_distance)


def estimated_positive_surface_distance_report(
        estimated_collision, gt_surface_distance):
    return _distance_report(
        np.asarray(estimated_collision, dtype=bool), gt_surface_distance)


def estimated_negative_surface_distance_report(
        estimated_collision, gt_surface_distance):
    return _distance_report(
        ~np.asarray(estimated_collision, dtype=bool), gt_surface_distance)


def save_estimated_distance_comparison_violinplot(
        estimated_positive_distances: np.ndarray,
        estimated_negative_distances: np.ndarray,
        output_path: str,
        show: bool = False) -> None:
    groups = [
        (
            "Estimated +",
            np.asarray(
                estimated_positive_distances, dtype=np.float64).reshape(-1),
            "#60a5fa",
            "#1d4ed8",
        ),
        (
            "Estimated −",
            np.asarray(
                estimated_negative_distances, dtype=np.float64).reshape(-1),
            "#4ade80",
            "#15803d",
        ),
    ]
    max_density_samples = 100_000

    mpl_config_dir = os.path.join("/tmp", "matplotlib")
    os.makedirs(mpl_config_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_config_dir)
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    tick_labels = []
    for position, (label, values, face_color, edge_color) in enumerate(
            groups, start=1):
        finite_values = values[np.isfinite(values)]
        if len(finite_values) > max_density_samples:
            sample_indices = np.linspace(
                0,
                len(finite_values) - 1,
                max_density_samples,
                dtype=np.int64)
            density_values = finite_values[sample_indices]
            sample_suffix = (
                f"\n(density sample={len(density_values):,})")
        else:
            density_values = finite_values
            sample_suffix = ""
        tick_labels.append(
            f"{label}\n(n={len(finite_values):,}){sample_suffix}")

        if len(density_values) >= 2 and np.ptp(density_values) > 1e-12:
            violin = ax.violinplot(
                [density_values],
                positions=[position],
                widths=0.75,
                showmeans=True,
                showmedians=True,
                showextrema=True)
            for body in violin["bodies"]:
                body.set_facecolor(face_color)
                body.set_edgecolor(edge_color)
                body.set_alpha(0.8)
            violin["cmeans"].set_color("#ef4444")
            violin["cmeans"].set_linewidth(2.0)
            violin["cmedians"].set_color("#111827")
            violin["cmedians"].set_linewidth(2.0)
            for key in ("cbars", "cmins", "cmaxes"):
                violin[key].set_color(edge_color)
                violin[key].set_linewidth(1.2)
        elif len(finite_values):
            ax.scatter(
                [position],
                [finite_values[0]],
                marker="D",
                s=55,
                color="#ef4444",
                edgecolor="#991b1b",
                zorder=3)
        else:
            ax.text(
                position,
                0.5,
                "No queries",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="center")

        if len(finite_values):
            horizontal = "left" if position == 1 else "right"
            x_position = 0.02 if position == 1 else 0.98
            ax.text(
                x_position,
                0.98,
                f"{label}\n"
                f"mean={finite_values.mean():.6f}\n"
                f"median={np.median(finite_values):.6f}",
                transform=ax.transAxes,
                ha=horizontal,
                va="top",
                bbox={
                    "boxstyle": "round,pad=0.35",
                    "facecolor": "white",
                    "edgecolor": edge_color,
                    "alpha": 0.9,
                })

    ax.set_xticks([1, 2])
    ax.set_xticklabels(tick_labels)
    ax.set_title(
        "Estimated Collision Classification Distance\n"
        "to Nearest GT Surface")
    ax.set_ylabel("Unsigned center-to-surface distance")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _print_distance(label, summary):
    if summary["mean"] is None:
        print(f"[{label}] count=0, mean=n/a")
    else:
        print(
            f"[{label}] nearest GT surface distance: "
            f"count={summary['count']:,}, mean={summary['mean']:.6f}, "
            f"min={summary['min']:.6f}, max={summary['max']:.6f}")


def evaluate_recorded_queries(
        mesh: trimesh.Trimesh,
        mesh_path: str,
        query_points,
        estimated_collision,
        sphere_radius: float,
        output_prefix: str,
        backend: str = "auto",
        chunk_size: int = 100_000,
        metadata: dict | None = None,
) -> dict:
    """Evaluate, print, and save an initial-planning query batch."""
    points = np.asarray(query_points, dtype=np.float64).reshape(-1, 3)
    estimated = np.asarray(estimated_collision, dtype=bool).reshape(-1)
    if len(points) != len(estimated):
        raise ValueError("collision query point/result counts do not match")

    start = time.perf_counter()
    gt_collision, distances = mesh_sphere_collisions(
        mesh, points, sphere_radius, chunk_size=chunk_size, backend=backend)
    elapsed = time.perf_counter() - start
    resolved_backend = (
        "open3d" if backend == "auto" and o3d is not None
        else "trimesh" if backend == "auto" else backend)
    metrics = confusion_metrics(estimated, gt_collision)
    fp_indices, fp_distances, fp_summary = (
        false_positive_surface_distance_report(
            estimated, gt_collision, distances))
    positive_indices, positive_distances, positive_summary = (
        estimated_positive_surface_distance_report(estimated, distances))
    negative_indices, negative_distances, negative_summary = (
        estimated_negative_surface_distance_report(estimated, distances))
    _, fn_mask = classification_error_masks(estimated, gt_collision)
    fn_indices = np.flatnonzero(fn_mask)

    prefix = os.path.abspath(os.fspath(output_prefix))
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    plot_path = (
        prefix + "_estimated_collision_gt_surface_distance_violinplot.png")
    summary = {
        **(metadata or {}),
        "mesh_path": os.path.abspath(mesh_path),
        "mesh_watertight": _mesh_is_watertight_memory_bounded(mesh),
        "mesh_component_count": None,
        "gt_backend": resolved_backend,
        "sphere_radius": float(sphere_radius),
        "query_count": int(len(points)),
        "metrics": metrics,
        "false_positive_gt_surface_distance": fp_summary,
        "estimated_positive_gt_surface_distance": positive_summary,
        "estimated_negative_gt_surface_distance": negative_summary,
        "gt_evaluation_seconds": float(elapsed),
        "estimated_collision_gt_surface_distance_violinplot": plot_path,
    }
    json_path = prefix + ".json"
    npz_path = prefix + ".npz"
    with open(json_path, "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    np.savez_compressed(
        npz_path,
        points=points.astype(np.float32),
        estimated_collision=estimated,
        gt_collision=gt_collision,
        gt_surface_distance=distances.astype(np.float32),
        false_positive_indices=fp_indices.astype(np.int64),
        false_negative_indices=fn_indices.astype(np.int64),
        estimated_positive_indices=positive_indices.astype(np.int64),
        estimated_negative_indices=negative_indices.astype(np.int64))
    save_estimated_distance_comparison_violinplot(
        positive_distances, negative_distances, plot_path, show=False)

    print(
        "[Conservativeness] "
        f"queries={metrics['total']:,}, TP={metrics['true_positive']:,}, "
        f"TN={metrics['true_negative']:,}, FP={metrics['false_positive']:,}, "
        f"FN={metrics['false_negative']:,}, "
        f"accuracy={metrics['accuracy']:.6f}, "
        f"precision={metrics['precision']:.6f}, "
        f"recall={metrics['collision_recall']:.6f}, "
        f"specificity={metrics['specificity']:.6f}, "
        f"FPR={metrics['false_positive_rate']:.6f}, "
        f"FNR={metrics['false_negative_rate']:.6f}, "
        f"IoU={metrics['collision_iou']:.6f}")
    _print_distance("FP Distance", fp_summary)
    _print_distance("Estimated+ Distance", positive_summary)
    _print_distance("Estimated− Distance", negative_summary)
    print(
        f"[Conservativeness] conservative={metrics['conservative']}, "
        f"exact_match={metrics['exact_match']}, GT time={elapsed:.3f}s")
    print(f"[OUTPUT] conservativeness summary: {json_path}")
    print(f"[OUTPUT] conservativeness queries: {npz_path}")
    print(f"[OUTPUT] conservativeness violin plot: {plot_path}")

    return {
        "summary": summary,
        "points": points,
        "estimated_collision": estimated,
        "gt_collision": gt_collision,
        "gt_surface_distance": distances,
        "false_positive_indices": fp_indices,
        "false_negative_indices": fn_indices,
    }
