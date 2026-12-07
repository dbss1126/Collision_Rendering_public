#!/usr/bin/env python3
"""Run run_planner.py for uniformly sampled antipodal point pairs.

The scene and planner settings come from an octomap planning YAML. Start
points are sampled uniformly on a sphere surface or circle circumference;
each end point is the reflection of its start point through the supplied
center. Every child writes a structured final trajectory and phase timings.
After planning, trajectories are checked as continuous robot-sphere sweeps against the
dataset's scene_mesh.ply and summarized in manifest.json, runs.csv, report.md,
and summary.png. Every individual collision check (planning and optimizer
hard checks) is timed and collected in collisions.csv.

Examples:
--visualize --debug

python run_antipodal_svr.py cfg/planning/forest.yaml \
    --shape circle --center 0 0.3 0 --normal 0 1 0 --radius 2.5 --iterations 20

python run_antipodal_svr.py cfg/planning/pavilion.yaml \
    --shape circle --center 0 2 0 --normal 0 1 0 --radius 5 --iterations 20

python run_antipodal_svr.py cfg/planning/statues.yaml \
    --shape circle --center 0 0.5 0 --normal 0 1 0 --radius 2.7 --iterations 20

python run_antipodal_svr.py cfg/planning/stonehenge.yaml \
    --shape circle --center -0.59 0.5 0.46 --normal 0 1 0 --radius 5 --iterations 20
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_collision.planning_config import load_planning_config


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


def _coordinate_args(point: np.ndarray) -> list[str]:
    return [format(float(value), ".17g") for value in point]


def build_octomap_command(
        python_executable: str,
        octomap_script: Path,
        config_path: Path,
        start: np.ndarray,
        end: np.ndarray,
        *,
        run_result_json: Path | None = None,
        collision_timing_csv: Path | None = None,
        visualize: bool = False,
        debug: bool = False,
        export_path_mesh: bool = False,
        bspline_fit_without_optimization: bool = True) -> list[str]:
    """Build one child-process command with CLI waypoints overriding YAML."""
    command = [
        python_executable,
        str(octomap_script),
        str(config_path),
        "--waypoint",
        *_coordinate_args(start),
        "--waypoint",
        *_coordinate_args(end),
    ]
    if run_result_json is not None:
        command.extend(["--run-result-json", str(run_result_json)])
    if collision_timing_csv is not None:
        command.extend(["--collision-timing-csv", str(collision_timing_csv)])
    if not visualize:
        command.append("--no-visualize")
    if debug:
        command.append("--visualize-on-failure")
    if not export_path_mesh:
        command.append("--no-path-mesh-export")
    if bspline_fit_without_optimization:
        command.append("--bspline-fit-without-optimization")
    return command


def resolve_ground_truth_mesh_path(config_path: Path) -> Path:
    """Resolve the dataset's fixed scene_mesh.ply from planning/model YAML."""
    planning = load_planning_config(config_path)
    model_config_path = Path(planning.model_path) / "config.yaml"
    if not model_config_path.is_file():
        raise FileNotFoundError(f"model config not found: {model_config_path}")
    with model_config_path.open("r", encoding="utf-8") as stream:
        model_config = yaml.safe_load(stream) or {}
    try:
        source_path = Path(model_config["data"]["source_path"]).expanduser()
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"model config has no data.source_path: {model_config_path}") from error
    if not source_path.is_absolute():
        source_path = Path.cwd() / source_path
    return (source_path / "scene_mesh.ply").resolve()


def _read_run_result(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError("run result root must be a JSON object")
    if result.get("status") not in {"success", "planning_failed"}:
        raise ValueError(f"invalid run result status: {result.get('status')!r}")
    trajectory = result.get("final_trajectory")
    if result["status"] == "success":
        points = np.asarray(trajectory, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 2 or
                not np.all(np.isfinite(points))):
            raise ValueError("successful run result has an invalid trajectory")
    elif trajectory is not None:
        raise ValueError("failed run result must not contain a trajectory")
    return result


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


def audit_final_trajectories(
        manifest: dict,
        mesh_path: Path,
        backend: str = "auto",
        chunk_size: int = 100_000) -> dict:
    """Continuously audit saved paths; backend is a legacy compatibility argument."""
    from robot_collision.conservativeness import (
        load_ground_truth_mesh,
        validate_watertight_components,
    )
    from robot_collision.swept_mesh_collision import (
        AUDIT_METHOD, BACKEND, SweptMeshCollisionChecker,
    )

    mesh_path = Path(mesh_path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"ground-truth mesh not found: {mesh_path}")
    started = time.perf_counter()
    mesh = load_ground_truth_mesh(str(mesh_path))
    topology = validate_watertight_components(mesh)
    checker = SweptMeshCollisionChecker(mesh, chunk_size=chunk_size)
    audited = colliding = collision_free = errors = 0
    for record in manifest["runs"]:
        result = record.get("result")
        previous_audit = record.get("gt_collision")
        record["gt_collision"] = None
        record.pop("gt_audit_error", None)
        if not isinstance(result, dict) or result.get("final_trajectory") is None:
            reason = record.get("result_load_error") or "no final trajectory"
            record["gt_audit_error"] = reason
            if record.get("result_load_error") or (isinstance(result, dict) and result.get("status") == "success"):
                errors += 1
            print(f"[AntipodalRun][GT] Run {record.get('index')}: not audited ({reason})")
            continue
        radius = result.get("effective_robot_radius")
        if radius is None and isinstance(previous_audit, dict):
            radius = previous_audit.get("effective_robot_radius_m")
        evaluation_start = time.perf_counter()
        try:
            audit = checker.audit_path(result["final_trajectory"], radius)
        except (ValueError, TypeError, OverflowError) as error:
            errors += 1
            record["gt_audit_error"] = str(error)
            print(f"[AntipodalRun][GT] Run {record.get('index')}: not audited ({error})")
            continue
        audit["evaluation_runtime_s"] = time.perf_counter() - evaluation_start
        record["gt_collision"] = audit
        audited += 1
        if audit["collided"]:
            colliding += 1
        else:
            collision_free += 1
    return {
        "status": "partial_error" if errors else "success",
        "method": AUDIT_METHOD,
        "mesh_path": str(mesh_path.resolve()),
        "mesh_watertight": bool(topology["mesh_watertight"]),
        "backend": BACKEND,
        "chunk_size": int(chunk_size),
        "audited_trajectories": audited,
        "unaudited_trajectories": len(manifest["runs"]) - audited,
        "audit_errors": errors,
        "colliding_trajectories": colliding,
        "collision_free_trajectories": collision_free,
        "collision_free_rate": (
            float(collision_free / audited) if audited else None),
        "runtime_s": time.perf_counter() - started,
    }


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
    bspline_fit = [result.get("bspline_fit_runtime_s") for result in structured]
    total = [run.get("duration_s") for run in manifest["runs"]]
    successful = sum(
        result.get("status") == "success" for result in structured)
    audited = [run["gt_collision"] for run in manifest["runs"]
               if isinstance(run.get("gt_collision"), dict)]
    collision_free = sum(not item["collided"] for item in audited)
    collision_timing = {}
    for phase in COLLISION_TIMING_PHASES:
        collision_timing[phase] = {
            "mean_check_s": _numeric_summary(
                _run_collision_timing(run, phase, "mean_s")
                for run in manifest["runs"]),
            "checks_per_run": _numeric_summary(
                _run_collision_timing(run, phase, "count")
                for run in manifest["runs"]),
            "total_s_per_run": _numeric_summary(
                _run_collision_timing(run, phase, "total_s")
                for run in manifest["runs"]),
        }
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
        "bspline_fit_runtime_s": _numeric_summary(bspline_fit),
        "process_runtime_s": _numeric_summary(total),
        "collision_timing": collision_timing,
    }


COLLISION_TIMING_PHASES = ("planning", "optimizer", "all")


def _run_collision_timing(run: dict, phase: str, key: str):
    """One value of a run's per-collision-check timing summary, or None."""
    timing = (run.get("result") or {}).get("collision_timing")
    if not isinstance(timing, dict) or not isinstance(timing.get(phase), dict):
        return None
    return timing[phase].get(key)


def write_collision_timing_report(path: Path, manifest: dict) -> int:
    """Merge every run's per-collision-check CSV into one file."""
    rows = 0
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for run in manifest["runs"]:
            source = run.get("collision_timing_csv")
            if not source or not Path(source).is_file():
                continue
            with Path(source).open(newline="", encoding="utf-8") as run_stream:
                reader = csv.DictReader(run_stream)
                if writer is None:
                    writer = csv.DictWriter(
                        stream, fieldnames=["run_index", *reader.fieldnames])
                    writer.writeheader()
                for row in reader:
                    writer.writerow({"run_index": run["index"], **row})
                    rows += 1
        if writer is None:
            csv.writer(stream).writerow([
                "run_index", "query_index", "phase", "time_s", "cache_hit",
                "occupied", "x", "y", "z"])
    return rows


def _csv_value(value):
    return "" if value is None else value


def write_csv_report(path: Path, manifest: dict) -> None:
    fields = [
        "index", "status", "start", "end", "trajectory_source",
        "trajectory_points", "path_length_m", "planning_runtime_s",
        "optimizer_runtime_s", "bspline_fit_runtime_s", "process_runtime_s",
        "optimization_accepted",
        "gt_collided", "gt_sample_count", "gt_collision_sample_count",
        "gt_minimum_surface_distance_m", "gt_method", "gt_segment_count",
        "gt_collision_segment_count", "gt_audit_error", "log", "run_result_json",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in manifest["runs"]:
            result = run.get("result") or {}
            gt = run.get("gt_collision") or {}
            writer.writerow({
                "index": run["index"],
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
                "bspline_fit_runtime_s": _csv_value(
                    result.get("bspline_fit_runtime_s")),
                "process_runtime_s": _csv_value(run.get("duration_s")),
                "optimization_accepted": _csv_value(
                    result.get("optimization_accepted")),
                "gt_collided": _csv_value(gt.get("collided")),
                "gt_method": _csv_value(gt.get("method")),
                "gt_segment_count": _csv_value(gt.get("segment_count")),
                "gt_collision_segment_count": _csv_value(gt.get("collision_segment_count")),
                "gt_audit_error": _csv_value(run.get("gt_audit_error")),
                "gt_sample_count": _csv_value(gt.get("sample_count")),
                "gt_collision_sample_count": _csv_value(
                    gt.get("collision_sample_count")),
                "gt_minimum_surface_distance_m": _csv_value(
                    gt.get("minimum_center_to_surface_distance_m")),
                "log": _csv_value(run.get("log")),
                "run_result_json": _csv_value(run.get("run_result_json")),
            })


def _format_metric(value, digits=3) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _format_point(point) -> str:
    return "n/a" if point is None else "(" + ", ".join(
        f"{float(coordinate):.6f}" for coordinate in point) + ")"


def _format_ms(seconds) -> str:
    return "n/a" if seconds is None else f"{1e3 * float(seconds):.3f}"


def _collision_timing_markdown(manifest: dict) -> list[str]:
    timing = manifest["summary"].get("collision_timing") or {}
    lines = [
        "",
        "## Collision Check Timing",
        "",
        "Time of each individual collision check (one robot-sphere query, "
        "including cache hits), split into planning and optimizer hard "
        "checks. Every check is listed in "
        f"`{(manifest.get('reports') or {}).get('collisions_csv', 'collisions.csv')}`.",
        "",
        "| Run | Planning checks | Planning mean (ms) | Optimizer checks | "
        "Optimizer mean (ms) | All checks | Mean per check (ms) | "
        "Collision time (s) | Cache hits |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in manifest["runs"]:
        def value(phase, key):
            return _run_collision_timing(run, phase, key)
        total_checks = value("all", "count")
        cache_hits = value("all", "cache_hits")
        lines.append(
            f"| {run['index']} | {value('planning', 'count') or 0} | "
            f"{_format_ms(value('planning', 'mean_s'))} | "
            f"{value('optimizer', 'count') or 0} | "
            f"{_format_ms(value('optimizer', 'mean_s'))} | "
            f"{total_checks or 0} | {_format_ms(value('all', 'mean_s'))} | "
            f"{_format_metric(value('all', 'total_s'))} | "
            + (f"{cache_hits}/{total_checks} |" if total_checks else "n/a |"))

    def avg(phase, key):
        return ((timing.get(phase) or {}).get(key) or {}).get("mean")

    def avg_count(phase):
        count = avg(phase, "checks_per_run")
        return "n/a" if count is None else f"{count:.1f}"

    lines.append(
        f"| **Average per run** | {avg_count('planning')} | "
        f"{_format_ms(avg('planning', 'mean_check_s'))} | "
        f"{avg_count('optimizer')} | "
        f"{_format_ms(avg('optimizer', 'mean_check_s'))} | "
        f"{avg_count('all')} | {_format_ms(avg('all', 'mean_check_s'))} | "
        f"{_format_metric(avg('all', 'total_s_per_run'))} | |")
    return lines


def write_markdown_report(path: Path, manifest: dict) -> None:
    summary = manifest["summary"]
    gt = manifest.get("gt_audit", {})
    lines = [
        "# Antipodal OctoMap Batch Report",
        "",
        f"- Config: `{manifest['config']}`",
        f"- GT mesh: `{gt.get('mesh_path', 'unavailable')}`",
        f"- Runs: {summary['successful_runs']}/{summary['attempted_runs']} successful",
        "- Collision-free: "
        f"{summary['collision_free_trajectories']}/"
        f"{summary['audited_trajectories']} audited",
        f"- GT audit status: `{gt.get('status', 'not_run')}`",
        f"- GT audit method: `{gt.get('method', 'sampled_spheres (legacy)')}`",
        "- Continuous audits measure minimum centerline-to-surface distance over entire segments; containment alone is not collision.",
        "- Collision witnesses are closest points on the first colliding segment, not exact first-contact locations.",
        "",
        "## Runtime Summary",
        "",
        "| Phase | Count | Mean (s) | Median (s) | Min (s) | Max (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("Planner", "planning_runtime_s"),
                       ("Optimizer", "optimizer_runtime_s"),
                       ("Subprocess", "process_runtime_s")):
        stats = summary[key]
        lines.append(
            f"| {label} | {stats['count']} | {_format_metric(stats['mean'])} | "
            f"{_format_metric(stats['median'])} | {_format_metric(stats['min'])} | "
            f"{_format_metric(stats['max'])} |")
    lines.extend(_collision_timing_markdown(manifest))
    lines.extend([
        "",
        "## Runs",
        "",
        "| Run | Status | Start (x, y, z) [m] | End (x, y, z) [m] | Path source | Points | Length (m) | Planner (s) | "
        "Optimizer (s) | GT collision | Segments | Colliding segments | Min GT distance (m) |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ])
    for run in manifest["runs"]:
        result = run.get("result") or {}
        gt_result = run.get("gt_collision")
        gt_label = (
            "yes" if isinstance(gt_result, dict) and gt_result["collided"]
            else "no" if isinstance(gt_result, dict) else "n/a")
        lines.append(
            f"| {run['index']} | {run['status']} | "
            f"{_format_point(run.get('start'))} | {_format_point(run.get('end'))} | "
            f"{result.get('final_trajectory_source') or 'n/a'} | "
            f"{result.get('final_trajectory_point_count') or 0} | "
            f"{_format_metric(result.get('final_path_length_m'))} | "
            f"{_format_metric(result.get('planning_runtime_s'))} | "
            f"{_format_metric(result.get('optimizer_runtime_s'))} | "
            f"{gt_label} | "
            f"{(gt_result or {}).get('segment_count', 'n/a')} | "
            f"{(gt_result or {}).get('collision_segment_count', 'n/a')} | "
            f"{_format_metric((gt_result or {}).get('minimum_center_to_surface_distance_m'))} |")
    unaudited = [run for run in manifest["runs"] if run.get("gt_audit_error")]
    if unaudited:
        lines.extend(["", "## Unaudited Runs", ""])
        lines.extend(f"- Run {run['index']}: {run['gt_audit_error']}" for run in unaudited)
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
                   label="Planner", color="#3b82f6")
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


def _default_output_dir(config_path: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("antipodal_runs") / f"{config_path.stem}_{timestamp}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Sample antipodal waypoint pairs and run run_planner.py for each "
            "pair using the scene and planner settings from YAML."))
    parser.add_argument("config", type=Path, help="octomap planning YAML")
    parser.add_argument(
        "--shape", choices=("sphere", "circle"), required=True,
        help="sample on a sphere surface or circle circumference")
    parser.add_argument(
        "--center", type=float, nargs=3, required=True,
        metavar=("X", "Y", "Z"), help="sphere/circle center")
    parser.add_argument(
        "--normal", type=float, nargs=3, metavar=("NX", "NY", "NZ"),
        help="circle plane normal; required for --shape circle")
    parser.add_argument(
        "--radius", type=float, required=True, help="sampling radius")
    parser.add_argument(
        "--iterations", type=int, default=10,
        help="number of independently sampled planner runs (default: 10)")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="NumPy random seed for reproducible pairs (default: 0)")
    parser.add_argument(
        "--output-dir", type=Path,
        help="logs and manifest directory (default: antipodal_runs/<scene>_<time>)")
    parser.add_argument(
        "--octomap-script", type=Path,
        default="run_planner.py",
        help="path to run_planner.py")
    parser.add_argument(
        "--visualize", action="store_true",
        help="show the blocking Open3D window after every run")
    parser.add_argument(
        "--debug", action="store_true",
        help=(
            "keep successful runs headless but show the 3D scene and collision "
            "queries when planning fails"))
    parser.add_argument(
        "--export-path-mesh", action="store_true",
        help="allow each run to generate the YAML-configured path mesh")
    parser.add_argument(
        "--fail-fast", action="store_true",
        help="stop after the first failed planner process")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="sample pairs and write the manifest without launching planners")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.config = args.config.expanduser().resolve()
    args.octomap_script = args.octomap_script.expanduser().resolve()
    if not args.config.is_file():
        parser.error(f"config does not exist: {args.config}")
    if not args.octomap_script.is_file():
        parser.error(f"run_planner.py does not exist: {args.octomap_script}")
    if args.iterations <= 0:
        parser.error("--iterations must be greater than zero")
    try:
        center, radius, normal = validate_sampling_parameters(
            args.shape, args.center, args.radius, args.normal)
    except ValueError as error:
        parser.error(str(error))
    args.center = center
    args.radius = radius
    args.normal = normal
    args.output_dir = (
        _default_output_dir(args.config)
        if args.output_dir is None else args.output_dir.expanduser())
    args.output_dir = args.output_dir.resolve()
    return args


def _write_manifest(path: Path, manifest: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    temporary.replace(path)


def run_automation(args: argparse.Namespace) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    rng = np.random.default_rng(args.seed)
    manifest = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "octomap_script": str(args.octomap_script),
        "shape": args.shape,
        "center": args.center.tolist(),
        "normal": None if args.normal is None else args.normal.tolist(),
        "radius": args.radius,
        "iterations_requested": args.iterations,
        "seed": args.seed,
        "dry_run": args.dry_run,
        "debug": bool(getattr(args, "debug", False)),
        "runs": [],
    }
    _write_manifest(manifest_path, manifest)

    failed = 0
    for run_index in range(args.iterations):
        start, end = sample_antipodal_pair(
            rng, args.shape, args.center, args.radius, args.normal)
        result_path = args.output_dir / f"run_{run_index:04d}_result.json"
        collision_timing_path = (
            args.output_dir / f"run_{run_index:04d}_collisions.csv")
        command = build_octomap_command(
            sys.executable,
            args.octomap_script,
            args.config,
            start,
            end,
            run_result_json=result_path,
            collision_timing_csv=collision_timing_path,
            visualize=args.visualize,
            debug=bool(getattr(args, "debug", False)),
            export_path_mesh=args.export_path_mesh)
        record = {
            "index": run_index,
            "start": start.tolist(),
            "end": end.tolist(),
            "command": command,
            "run_result_json": str(result_path),
            "collision_timing_csv": str(collision_timing_path),
        }
        print(
            f"[AntipodalRun {run_index + 1}/{args.iterations}] "
            f"start={start.tolist()} end={end.tolist()}")
        print(f"[AntipodalRun] {shlex.join(command)}")

        if args.dry_run:
            record.update({"status": "dry_run", "returncode": None})
        else:
            log_path = args.output_dir / f"run_{run_index:04d}.log"
            started = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    command,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False)
            duration = time.perf_counter() - started
            result = None
            result_error = None
            if result_path.is_file():
                try:
                    result = _read_run_result(result_path)
                except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
                    result_error = str(error)
            elif completed.returncode == 0:
                result_error = "child process did not create its run result JSON"

            if completed.returncode != 0:
                status = "process_error"
            elif result is None:
                status = "result_error"
            else:
                status = result["status"]
            record.update({
                "status": status,
                "returncode": completed.returncode,
                "duration_s": duration,
                "log": str(log_path),
                "result": result,
                "result_error": result_error,
            })
            print(
                f"[AntipodalRun] status={status}, "
                f"returncode={completed.returncode}, duration={duration:.3f}s, "
                f"log={log_path}")
            if status != "success":
                failed += 1

        manifest["runs"].append(record)
        _write_manifest(manifest_path, manifest)
        if failed and args.fail_fast:
            break

    manifest["iterations_completed"] = len(manifest["runs"])
    manifest["successful_runs"] = sum(
        run["status"] == "success" for run in manifest["runs"])
    manifest["dry_runs"] = sum(
        run["status"] == "dry_run" for run in manifest["runs"])
    manifest["failed_runs"] = failed
    gt_failed = False
    if args.dry_run:
        manifest["gt_audit"] = {
            "status": "skipped_dry_run",
            "mesh_path": None,
        }
    else:
        try:
            planning = load_planning_config(args.config)
            mesh_path = resolve_ground_truth_mesh_path(args.config)
            manifest["gt_audit"] = audit_final_trajectories(
                manifest,
                mesh_path,
                chunk_size=planning.conservativeness_mesh_chunk_size)
            gt_failed = manifest["gt_audit"]["status"] != "success"
            print(
                "[AntipodalRun][GT] "
                f"audited={manifest['gt_audit']['audited_trajectories']}, "
                f"collision_free={manifest['gt_audit']['collision_free_trajectories']}, "
                f"colliding={manifest['gt_audit']['colliding_trajectories']}, "
                f"mesh={mesh_path}")
        except Exception as error:
            gt_failed = True
            manifest["gt_audit"] = {
                "status": "error",
                "mesh_path": (
                    str(mesh_path) if "mesh_path" in locals() else None),
                "error": f"{type(error).__name__}: {error}",
            }
            print(f"[AntipodalRun][GT][ERROR] {error}")

    manifest["summary"] = summarize_manifest(manifest)
    report_paths = {
        "csv": args.output_dir / "runs.csv",
        "collisions_csv": args.output_dir / "collisions.csv",
        "markdown": args.output_dir / "report.md",
        "plot": args.output_dir / "summary.png",
    }
    manifest["reports"] = {
        name: str(path) for name, path in report_paths.items()
    }
    _write_manifest(manifest_path, manifest)
    write_csv_report(report_paths["csv"], manifest)
    write_collision_timing_report(report_paths["collisions_csv"], manifest)
    write_markdown_report(report_paths["markdown"], manifest)
    write_summary_plot(report_paths["plot"], manifest)
    print(
        f"[AntipodalRun] completed={manifest['iterations_completed']}, "
        f"successful={manifest['successful_runs']}, "
        f"dry_runs={manifest['dry_runs']}, failed={failed}, "
        f"manifest={manifest_path}, report={report_paths['markdown']}, "
        f"plot={report_paths['plot']}")
    return 1 if failed or gt_failed else 0


def main(argv=None) -> int:
    return run_automation(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
