"""Standalone benchmark utilities adapted from run_antipodal_svr.py.

Reports support continuous swept-mesh audits. Legacy sampling and sampled-surface
helpers remain for compatibility; the runner uses swept_mesh_collision instead.
No runtime dependency on svraster_path is needed.
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import statistics

import numpy as np
from splatplan.query_timing import QUERY_TYPES


def _as_finite_vector(name: str, values) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values")
    return vector


def validate_sampling_parameters(
        shape: str,
        center,
        radius: float,
        normal=None) -> tuple[np.ndarray, float, np.ndarray | None]:
    """Validate and normalize geometric sampling parameters."""
    center_arr = _as_finite_vector("center", center)
    radius = float(radius)
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError("radius must be finite and greater than zero")
    if shape not in {"sphere", "circle"}:
        raise ValueError("shape must be 'sphere' or 'circle'")

    normal_arr = None
    if shape == "circle":
        if normal is None:
            raise ValueError("normal is required when shape is circle")
        normal_arr = _as_finite_vector("normal", normal)
        normal_norm = float(np.linalg.norm(normal_arr))
        if normal_norm <= 1.0e-12:
            raise ValueError("circle normal must be nonzero")
        normal_arr = normal_arr / normal_norm
    return center_arr, radius, normal_arr


def _circle_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.zeros(3, dtype=np.float64)
    reference[int(np.argmin(np.abs(normal)))] = 1.0
    axis_u = np.cross(normal, reference)
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(normal, axis_u)
    return axis_u, axis_v


def sample_antipodal_pair(
        rng: np.random.Generator,
        shape: str,
        center,
        radius: float,
        normal=None) -> tuple[np.ndarray, np.ndarray]:
    """Sample a uniform surface/circumference point and its antipode."""
    center_arr, radius, normal_arr = validate_sampling_parameters(
        shape, center, radius, normal)
    if shape == "sphere":
        while True:
            direction = rng.normal(size=3)
            norm = float(np.linalg.norm(direction))
            if norm > 1.0e-12:
                direction /= norm
                break
    else:
        axis_u, axis_v = _circle_basis(normal_arr)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        direction = math.cos(angle) * axis_u + math.sin(angle) * axis_v

    offset = radius * direction
    return center_arr + offset, center_arr - offset


def _sample_final_trajectory(result: dict) -> np.ndarray:
    path = np.asarray(result["final_trajectory"], dtype=np.float64)
    resolution = float(result["planning_resolution"])
    configured_spacing = result.get("collision_check_resolution")
    spacing = (
        resolution * 0.5
        if configured_spacing is None else float(configured_spacing))
    spacing = max(spacing, 1.0e-4)
    segments = []
    for segment_index, (start, end) in enumerate(zip(path[:-1], path[1:])):
        length = float(np.linalg.norm(end - start))
        sample_count = (
            1 if length < 1.0e-9
            else max(2, int(np.ceil(length / spacing)) + 1))
        samples = np.linspace(start, end, sample_count, dtype=np.float32)
        if segment_index:
            samples = samples[1:]
        if len(samples):
            segments.append(samples)
    return (
        np.concatenate(segments, axis=0)
        if segments else np.empty((0, 3), dtype=np.float32))


def _numeric_summary(values) -> dict:
    finite = [float(value) for value in values
              if value is not None and math.isfinite(float(value))]
    if not finite:
        return {"count": 0, "mean": None, "median": None,
                "min": None, "max": None}
    return {
        "count": len(finite),
        "mean": float(statistics.fmean(finite)),
        "median": float(statistics.median(finite)),
        "min": float(min(finite)),
        "max": float(max(finite)),
    }


def summarize_manifest(manifest: dict) -> dict:
    results = [run.get("result") for run in manifest["runs"]]
    structured = [result for result in results if isinstance(result, dict)]
    planning = [result.get("planning_runtime_s") for result in structured]
    optimizer = [result.get("optimizer_runtime_s") for result in structured
                 if result.get("optimization_attempted")]
    total = [run.get("duration_s") for run in manifest["runs"]]
    successful = sum(
        result.get("status") == "success" for result in structured)
    audited = [run["gt_collision"] for run in manifest["runs"]
               if isinstance(run.get("gt_collision"), dict)]
    collision_free = sum(not item["collided"] for item in audited)
    return {
        "attempted_runs": len(manifest["runs"]),
        "successful_runs": successful,
        "planning_success_rate": (
            float(successful / len(manifest["runs"]))
            if manifest["runs"] else None),
        "audited_trajectories": len(audited),
        "collision_free_trajectories": collision_free,
        "collision_free_rate": (
            float(collision_free / len(audited)) if audited else None),
        "planning_runtime_s": _numeric_summary(planning),
        "optimizer_runtime_s": _numeric_summary(optimizer),
        "process_runtime_s": _numeric_summary(total),
    }


def _csv_value(value):
    return "" if value is None else value


def report_spec(manifest):
    if manifest.get("method") == "nerfnav":
        return {
            "name": "NeRFNav", "query_types": ("nerf_density",),
            "planner_label": "Planner (A* + initialization smoothing)",
            "planning_definition": "Planner time = A* endpoint handling/search + initialization smoothing; "
                                   "voxel preparation and optimizer are separate.",
            "phases": (("Model/planner construction", "initialization_runtime_s"),
                       ("Voxel preparation", "voxel_preparation_runtime_s"),
                       ("A* endpoint handling/search", "times_astar"),
                       ("Initialization smoothing", "initialization_smoothing_runtime_s"),
                       ("A* initialization (total)", "astar_initialization_runtime_s"),
                       ("Planner", "planning_runtime_s"),
                       ("Optimizer", "optimizer_runtime_s"),
                       ("Pipeline (construction + preparation + planner + optimizer)", "pipeline_runtime_s"),
                       ("Subprocess", "process_runtime_s")),
        }
    return {
        "name": "SplatPlan", "query_types": QUERY_TYPES,
        "planner_label": "Planner (A* + collision sets + polytopes)",
        "planning_definition": "Planner time = A* + collision-set construction + polytope construction; optimizer is separate.",
        "phases": (("Initialization", "initialization_runtime_s"),
                   ("Generate path (total)", "generate_path_runtime_s"),
                   ("Planner", "planning_runtime_s"), ("A*", "times_astar"),
                   ("Collision set", "times_collision_set"), ("Polytopes", "times_polytope"),
                   ("Optimizer", "optimizer_runtime_s"), ("Subprocess", "process_runtime_s")),
    }


def write_csv_report(path: Path, manifest: dict) -> None:
    spec = report_spec(manifest)
    audit_fields = {
        "gt_method": "method", "gt_backend": "backend",
        "gt_segment_count": "segment_count", "gt_collision_segment_count": "collision_segment_count",
        "gt_first_collision_segment_index": "first_collision_segment_index",
        "gt_first_collision_point": "first_collision_point",
        "gt_first_collision_mesh_point": "first_collision_mesh_point",
        "gt_effective_robot_radius_m": "effective_robot_radius_m",
    }
    extra_fields = [
        "initialization_runtime_s", "generate_path_runtime_s", "times_astar",
        "times_collision_set", "times_polytope", "times_opt", "actual_start",
        "actual_end", "start_error_m", "end_error_m", "endpoint_match",
        "endpoint_tolerance_m", "raw_output_json",
    ]
    if manifest.get("method") == "nerfnav":
        extra_fields = [key for key in extra_fields if key not in {
            "generate_path_runtime_s", "times_collision_set", "times_polytope", "times_opt"}]
        extra_fields += ["voxel_preparation_runtime_s", "initialization_smoothing_runtime_s",
                         "astar_initialization_runtime_s", "pipeline_runtime_s", "seed_path_json", "planner_feasible"]
    density_phase_fields = [f"nerf_density_{phase}_{metric}" for phase in
                            ("voxel_preparation", "optimization") for metric in ("count", "total_s")
                            if manifest.get("method") == "nerfnav"]
    fields = [
        "index", "source_row", "source_index", "status", "start", "end", "trajectory_source",
        "trajectory_points", "path_length_m", "planning_runtime_s",
        "optimizer_runtime_s", "process_runtime_s", "optimization_accepted",
        "gt_collided", "gt_sample_count", "gt_collision_sample_count",
        "gt_minimum_surface_distance_m", "log", "run_result_json",
    ] + list(audit_fields) + ["gt_audit_error", "gt_evaluation_runtime_s"] + extra_fields + ["collision_query_log"] + [
        f"{kind}_query_{metric}" for kind in spec["query_types"] for metric in ("count", "total_s")] + density_phase_fields
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in manifest["runs"]:
            result = run.get("result") or {}
            gt = run.get("gt_collision") or {}
            query_timing = result.get("collision_query_timing", {})
            writer.writerow({
                "index": run["index"],
                "source_row": _csv_value(run.get("source_row")),
                "source_index": _csv_value(run.get("source_index")),
                "status": run["status"],
                "start": json.dumps(run["start"]),
                "end": json.dumps(run["end"]),
                "trajectory_source": _csv_value(
                    result.get("final_trajectory_source")),
                "trajectory_points": _csv_value(
                    result.get("final_trajectory_point_count")),
                "path_length_m": _csv_value(result.get("final_path_length_m")),
                "planning_runtime_s": _csv_value(
                    result.get("planning_runtime_s")),
                "optimizer_runtime_s": _csv_value(
                    result.get("optimizer_runtime_s")),
                "process_runtime_s": _csv_value(run.get("duration_s")),
                "optimization_accepted": _csv_value(
                    result.get("optimization_accepted")),
                **{column: _csv_value(json.dumps(gt[key]) if isinstance(gt.get(key), list)
                                     else gt.get(key)) for column, key in audit_fields.items()},
                "gt_audit_error": _csv_value(run.get("gt_audit_error")),
                "gt_evaluation_runtime_s": _csv_value(run.get("gt_audit_runtime_s")),
                "gt_collided": _csv_value(gt.get("collided")),
                "gt_sample_count": _csv_value(gt.get("sample_count")),
                "gt_collision_sample_count": _csv_value(
                    gt.get("collision_sample_count")),
                "gt_minimum_surface_distance_m": _csv_value(
                    gt.get("minimum_center_to_surface_distance_m")),
                "log": _csv_value(run.get("log")),
                "run_result_json": _csv_value(run.get("run_result_json")),
                **{key: _csv_value(json.dumps(result[key]) if key in {"actual_start", "actual_end"}
                                   and result.get(key) is not None else result.get(key))
                   for key in extra_fields},
                "collision_query_log": _csv_value(query_timing.get("log_path")),
                **{f"{kind}_query_{metric}": _csv_value(
                    query_timing.get("per_type", {}).get(kind, {}).get(metric))
                   for kind in spec["query_types"] for metric in ("count", "total_s")},
                **{f"nerf_density_{phase}_{metric}": _csv_value(
                    query_timing.get("per_phase", {}).get(phase, {}).get(metric))
                   for phase in ("voxel_preparation", "optimization") for metric in ("count", "total_s")
                   if manifest.get("method") == "nerfnav"},
            })


def _format_metric(value, digits=3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def write_markdown_report(path: Path, manifest: dict) -> None:
    spec = report_spec(manifest)
    is_nerfnav = manifest.get("method") == "nerfnav"
    summary = manifest["summary"]
    gt = manifest.get("gt_audit", {})
    lines = [
        f"# Antipodal {spec['name']} Batch Report",
        "",
        f"- Config: `{manifest['config']}`",
        f"- Source CSV: `{manifest.get('source_csv', {}).get('path', 'unavailable')}`",
        f"- Source CSV SHA-256: `{manifest.get('source_csv', {}).get('sha256', 'unavailable')}`",
        f"- Source rows: {manifest.get('source_csv', {}).get('row_count', 'n/a')} (replayed in CSV order)",
        f"- GT mesh: `{gt.get('mesh_path', 'unavailable')}`",
        f"- Runs: {summary['successful_runs']}/{summary['attempted_runs']} successful",
        "- Collision-free: "
        f"{summary['collision_free_trajectories']}/"
        f"{summary['audited_trajectories']} audited",
        f"- GT audit status: `{gt.get('status', 'not_run')}`",
        f"- GT rule: `{gt.get('audit_definition', 'unknown')}`",
        f"- Planning success rate: {_format_metric(summary['planning_success_rate'])}",
        f"- Collision-free rate among audited paths: {_format_metric(summary['collision_free_rate'])}",
        "- Endpoint-matched collision-free success: "
        f"{summary['endpoint_matched_collision_free_runs']}/{summary['attempted_runs']}; "
        f"rate={_format_metric(summary['endpoint_matched_collision_free_success_rate'])}",
        ("- NeRFNav success means completed optimization with finite output, not certified feasibility. "
         "Endpoints and lengths use dataset coordinates/meters; baseline snapping is preserved." if is_nerfnav else
         "- Endpoints and lengths use dataset coordinates/meters. Planner feasibility preserves baseline snapping."),
        "- " + spec["planning_definition"],
        "- GT checks continuous capsule–triangle contact along every saved polyline segment. "
        "It does not certify the curved spline between vertices or test solid containment.",
        f"- GT backend: `{gt.get('backend', 'unknown')}`; mesh chunk size: {gt.get('chunk_size', 'n/a')}.",
        "- YAML gt_backend and collision_check_resolution are retained for compatibility and do not control this audit.",
        f"- Checker source: `{gt.get('checker_provenance', {}).get('source', 'unknown')}`; "
        f"SHA-256: `{gt.get('checker_provenance', {}).get('source_sha256', 'unknown')}`.",
        f"- GT initialization time (s): {_format_metric(gt.get('initialization_runtime_s'))}.",
        f"- GT error: {gt.get('error', 'none')}",
        "- Witnesses are closest points on the first colliding segment, not exact first-contact locations.",
        "- Missing timings/audits are n/a; runtime summaries use only available measurements.",
        "",
        "## Runtime Summary",
        "",
        "| Phase | Count | Mean (s) | Median (s) | Min (s) | Max (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in spec["phases"]:
        stats = summary[key]
        lines.append(
            f"| {label} | {stats['count']} | {_format_metric(stats['mean'])} | "
            f"{_format_metric(stats['median'])} | {_format_metric(stats['min'])} | "
            f"{_format_metric(stats['max'])} |")
    if manifest.get("log_collision_queries", False):
        lines.extend([
            "", "## Collision Query Timing", "",
            ("Profiling enabled: each query is one existing NeRF density batch; point counts are recorded, "
             "without dividing batch time among points." if is_nerfnav else
             "Profiling enabled: each query is one existing GPU batch, not one Gaussian."),
            "CUDA synchronization adds overhead to planning. Query durations are already components "
            "of the phase timings and must not be added again to total planning time.",
            ("Counts include failed calls and measured failures. Density calls cover voxel preparation and "
             "optimization; model loading, A* occupancy lookups, and GT audits are excluded." if is_nerfnav else
             "Counts include failed calls; duration statistics include only measured calls, "
             "including measured failures. Initialization, A* occupancy lookups, and GT audits are excluded."),
            "", "| Query type | Count | Timed | Failed | Total (s) | Mean (s) | Median (s) | Min (s) | Max (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for kind in spec["query_types"]:
            stats = summary["collision_query_timing"][kind]
            values = " | ".join(_format_metric(stats[key], 6) for key in
                                ("total_s", "mean_s", "median_s", "min_s", "max_s"))
            lines.append(f"| {kind} | {stats['count']} | {stats['timed_count']} | "
                         f"{stats['failed_count']} | {values} |")
        if is_nerfnav:
            lines.extend(["", "| Density phase | Count | Total (s) |", "|---|---:|---:|"])
            for phase, stats in summary["density_query_phases"].items():
                lines.append(f"| {phase} | {stats['count']} | {_format_metric(stats['total_s'], 6)} |")
    lines.extend([
        "",
        "## Runs",
        "",
        "| Run | Status | Path source | Points | Length (m) | Planner (s) | "
        "Optimizer (s) | GT collision | Segments | Colliding segments | Min GT distance (m) | Start error (m) | End error (m) | Endpoints match |",
        "|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for run in manifest["runs"]:
        result = run.get("result") or {}
        gt_result = run.get("gt_collision")
        gt_label = (
            "yes" if isinstance(gt_result, dict) and gt_result["collided"]
            else "no" if isinstance(gt_result, dict) else "n/a")
        lines.append(
            f"| {run['index']} | {run['status']} | "
            f"{result.get('final_trajectory_source') or 'n/a'} | "
            f"{result.get('final_trajectory_point_count') or 0} | "
            f"{_format_metric(result.get('final_path_length_m'))} | "
            f"{_format_metric(result.get('planning_runtime_s'))} | "
            f"{_format_metric(result.get('optimizer_runtime_s'))} | "
            f"{gt_label} | "
            f"{(gt_result or {}).get('segment_count', 'n/a')} | "
            f"{(gt_result or {}).get('collision_segment_count', 'n/a')} | "
            f"{_format_metric((gt_result or {}).get('minimum_center_to_surface_distance_m'))} | "
            f"{_format_metric(result.get('start_error_m'), 6)} | "
            f"{_format_metric(result.get('end_error_m'), 6)} | {result.get('endpoint_match', 'n/a')} |")
    errors = [run for run in manifest["runs"] if run.get("gt_audit_error")]
    if errors:
        lines.extend(["", "## GT audit errors", ""])
        lines.extend(f"- Run {run['index']}: {run['gt_audit_error']}" for run in errors)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_plot(path: Path, manifest: dict) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = manifest["runs"]
    indices = np.arange(len(runs))
    planning = np.array([
        (run.get("result") or {}).get("planning_runtime_s", np.nan)
        for run in runs], dtype=float)
    optimizer = np.array([
        (run.get("result") or {}).get("optimizer_runtime_s", np.nan)
        for run in runs], dtype=float)
    lengths = np.array([
        (run.get("result") or {}).get("final_path_length_m", np.nan)
        for run in runs], dtype=float)
    colors = []
    for run in runs:
        gt_result = run.get("gt_collision")
        if not isinstance(gt_result, dict):
            colors.append("#9ca3af")
        else:
            colors.append(
                "#ef4444" if gt_result["collided"] else "#22c55e")

    fig, (runtime_ax, length_ax) = plt.subplots(
        2, 1, figsize=(max(9.0, len(runs) * 0.45), 8.0), sharex=True)
    width = 0.38
    runtime_ax.bar(indices - width / 2, planning, width,
                   label=report_spec(manifest)["planner_label"], color="#3b82f6")
    runtime_ax.bar(indices + width / 2, optimizer, width,
                   label="Optimizer", color="#f59e0b")
    runtime_ax.set_ylabel("Runtime (s)")
    runtime_ax.set_title("Planner and Optimizer Runtime by Run")
    runtime_ax.grid(axis="y", alpha=0.25)
    runtime_ax.legend()

    length_ax.bar(indices, lengths, color=colors)
    length_ax.set_xlabel("Run index")
    length_ax.set_ylabel("Final path length (m)")
    length_ax.set_title(
        "Final Path Length (green=free, red=collision, gray=not audited)")
    length_ax.set_xticks(indices)
    length_ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def load_ground_truth_mesh(mesh_path: str) -> trimesh.Trimesh:
    import trimesh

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
    import open3d as o3d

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
    import trimesh
    try:
        import open3d as o3d
    except ImportError:
        o3d = None

    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(points)):
        raise ValueError("GT query points must be finite")
    if not math.isfinite(sphere_radius) or sphere_radius <= 0:
        raise ValueError("sphere radius must be finite and positive")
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
