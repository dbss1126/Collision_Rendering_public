#!/usr/bin/env python3
"""Benchmark CatNIPS by replaying start/end pairs from a reference runs.csv.

Coordinates and physical dimensions supplied here are in the dataset frame.
The worker converts them to Nerfstudio's model frame; reports use dataset units.
See BENCHMARK.md for a complete Stonehenge example. PURR parameters and the
corridor radius retain CatNIPS' native model units.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

from catnips_benchmark import benchmark_utils as report
from catnips_benchmark.coordinate_utils import load_transform, transform_points, transform_bounds
from catnips_benchmark.query_timing import summarize_queries
from catnips_benchmark.adapter import CatnipsAdapter

PROJECT_ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = PROJECT_ROOT.parents[2] / "svraster_path"
AUDIT_DEFINITION = "continuous_capsule_triangle"
AUDIT_BACKEND = "numpy_float64_rtree"
CHECKER_PROVENANCE = json.loads(
    (PROJECT_ROOT / "catnips_benchmark/swept_mesh_collision.provenance.json").read_text())


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_mapping(path):
    with Path(path).open() as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping: {path}")
    return data


def read_reference_runs(path):
    """Validate all CSV rows and retain the exact bytes used for replay."""
    path = Path(path).expanduser().resolve()
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    fields = reader.fieldnames or []
    if any(fields.count(name) != 1 for name in ("start", "end")):
        raise ValueError(f"{path}: header must contain exactly one start and one end column")
    rows = []

    def csv_rows():
        try:
            yield from reader
        except csv.Error as error:
            raise ValueError(f"{path}: row {len(rows) + 1} (line {reader.line_num}): malformed CSV: {error}") from error

    for source_row, row in enumerate(csv_rows(), start=1):
        pair = {}
        for name in ("start", "end"):
            try:
                values = json.loads(row[name])
                if (not isinstance(values, list) or len(values) != 3
                        or any(type(value) not in (int, float) for value in values)):
                    raise ValueError("expected a JSON array of exactly three finite numbers")
                values = [float(value) for value in values]
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("coordinates must be finite")
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"{path}: row {source_row} (line {reader.line_num}), {name}: {error}") from error
            pair[name] = values
        if None in row:
            raise ValueError(f"{path}: row {source_row} (line {reader.line_num}) has extra CSV fields")
        rows.append(dict(pair, source_row=source_row, source_index=row.get("index")))
    if not rows:
        raise ValueError(f"{path}: CSV contains no start/end rows")
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(),
            "row_count": len(rows), "rows": rows, "content": content}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="reference method's planning YAML")
    parser.add_argument("--nerf-config", type=Path, required=True, help="trained NeRF config.yml")
    parser.add_argument("--voxel-resolution", type=positive_int, required=True,
                        help="scalar native CatNIPS discretization (N samples per axis, N >= 2)")
    parser.add_argument("--runs-csv", type=Path, required=True,
                        help="reference runs.csv containing dataset-frame start/end JSON arrays; every row is replayed")
    parser.add_argument("--seed", type=int, default=0,
                        help="planner random seed only; does not change the imported endpoints (default: 0)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--mesh", type=Path, help="override dataset-frame GT mesh")
    parser.add_argument("--sigma", type=positive_float, default=0.99)
    parser.add_argument("--aaux", type=positive_float, default=1e-8, help="reference particle area in model units")
    parser.add_argument("--dt", type=positive_float, default=0.01, help="reference particle depth in model units")
    parser.add_argument("--purr-vmax", type=positive_float, default=5e-6,
                        help="allowed interpenetration volume in model units (not a velocity limit)")
    parser.add_argument("--gamma", type=positive_float, default=1.0)
    parser.add_argument("--density-factor", type=positive_float, default=1.0)
    parser.add_argument("--corridor-radius", type=positive_float, default=0.1, help="model units")
    parser.add_argument("--num-sections", type=positive_int, default=20)
    parser.add_argument("--endpoint-tolerance", type=positive_float, default=0.001,
                        help="requested endpoint match tolerance in meters (default: 0.001)")
    parser.add_argument("--log-collision-queries", action="store_true",
                        help="profile individual planner collision batches (adds CUDA synchronization overhead)")
    for option in ("visualize", "debug", "export-path-mesh", "fail-fast", "dry-run"):
        parser.add_argument("--" + option, action="store_true")
    return parser


def resolve_settings(args):
    config = read_mapping(args.config)
    planning = config.get("planning", {})
    voxel = config.get("voxel", {})
    audit = config.get("conservativeness", {})
    robot_radius = positive_float(planning["robot_radius"])
    lower = report._as_finite_vector("voxel.crop_min", voxel["crop_min"]) - 1
    upper = report._as_finite_vector("voxel.crop_max", voxel["crop_max"]) + 1
    if np.any(upper <= lower):
        raise ValueError("every voxel.crop_max must exceed voxel.crop_min")
    transform = load_transform(args.nerf_config)
    model_lower, model_upper = transform_bounds(lower, upper, transform["model_transform"])
    cell_sizes = (model_upper - model_lower) / args.voxel_resolution
    source_cell_sizes = cell_sizes / transform["scale"]
    grid_spacing = (model_upper - model_lower) / (args.voxel_resolution - 1)
    half_extents = np.array([1., 1., .3])
    half_extents *= robot_radius * transform["scale"] / np.linalg.norm(half_extents)
    if not np.all(np.isfinite(grid_spacing)) or np.any(grid_spacing <= 0):
        raise ValueError("transformed grid must have finite positive spacing")
    if not np.all(np.isfinite(half_extents)) or np.any(half_extents <= 0):
        raise ValueError("transformed robot must have finite positive dimensions")
    spacing = planning.get("collision_check_resolution")
    spacing = max(1e-4, float(source_cell_sizes.min()) / 2 if spacing is None else positive_float(spacing))
    backend = audit.get("gt_backend", "auto")
    if backend not in {"auto", "open3d", "trimesh"}:
        raise ValueError("conservativeness.gt_backend must be auto, open3d, or trimesh")
    if args.mesh:
        mesh_path = args.mesh.expanduser().resolve()
    else:
        model_path = Path(config["model"]["model_path"]).expanduser()
        if not model_path.is_absolute():
            model_path = args.config.parent / model_path
        model_config = read_mapping(model_path / "config.yaml")
        source_path = Path(model_config["data"]["source_path"]).expanduser()
        if not source_path.is_absolute():
            source_path = args.reference_root / source_path
        mesh_path = (source_path / "scene_mesh.ply").resolve()
    return {
        "nerf_config": str(args.nerf_config), "mesh_path": str(mesh_path),
        "robot_radius": robot_radius,
        "model_robot_radius": robot_radius * transform["scale"],
        "model_agent_body": np.column_stack([-half_extents, half_extents]).tolist(),
        "lower_bound": lower.tolist(), "upper_bound": upper.tolist(),
        "model_lower_bound": model_lower.tolist(), "model_upper_bound": model_upper.tolist(),
        "voxel_resolution": args.voxel_resolution, "model_cell_sizes": cell_sizes.tolist(),
        "source_cell_sizes": source_cell_sizes.tolist(), "transform": transform,
        "model_grid_spacing": grid_spacing.tolist(),
        "source_grid_spacing": (grid_spacing / transform["scale"]).tolist(),
        "spline_degree": 8, "spline_samples_per_section": 10,
        "planning_resolution": float(grid_spacing.min() / transform["scale"]),
        "sigma": args.sigma, "Aaux": args.aaux, "dt": args.dt, "Vmax": args.purr_vmax,
        "gamma": args.gamma, "density_factor": args.density_factor,
        "corridor_radius": args.corridor_radius, "num_sections": args.num_sections,
        "purr_parameter_units": "model",
        "collision_check_resolution": spacing, "gt_backend": backend,
        "mesh_chunk_size": positive_int(audit.get("mesh_chunk_size", 100_000)),
        "endpoint_tolerance_m": args.endpoint_tolerance,
        "coordinate_frame": "dataset", "audit_definition": AUDIT_DEFINITION,
        "seed": args.seed,
        "log_collision_queries": args.log_collision_queries,
    }


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.config = args.config.expanduser().resolve()
        args.nerf_config = args.nerf_config.expanduser().resolve()
        args.reference_root = args.reference_root.expanduser().resolve()
        for path in (args.config, args.nerf_config):
            if not path.is_file():
                raise ValueError(f"config does not exist: {path}")
        if args.nerf_config.name != "config.yml":
            raise ValueError("--nerf-config must point to the model's config.yml")
        if args.voxel_resolution < 2:
            raise ValueError("--voxel-resolution must be at least 2")
        if args.sigma > 1:
            raise ValueError("--sigma must be in (0, 1]")
        args.runs_csv = args.runs_csv.expanduser().resolve()
        args.csv_source = read_reference_runs(args.runs_csv)
        if args.seed < 0:
            raise ValueError("--seed must be nonnegative")
        args.settings = resolve_settings(args)
    except (ValueError, TypeError, KeyError, OSError, csv.Error, yaml.YAMLError,
            argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.output_dir = Path("antipodal_runs") / f"{args.config.stem}_catnips_{stamp}"
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def normalize_output(raw, start, end, settings):
    if not raw.get("feasible"):
        raise ValueError("CatNIPS reported an infeasible trajectory")
    trajectory = np.asarray(raw["traj"], dtype=np.float64)
    if (trajectory.ndim != 2 or trajectory.shape[1] != 12 or len(trajectory) < 2
            or not np.all(np.isfinite(trajectory))):
        raise ValueError("CatNIPS trajectory must be a finite N x 12 array with N >= 2")
    positions = transform_points(trajectory[:, :3], settings["transform"]["source_transform"])
    start_error = float(np.linalg.norm(positions[0] - start))
    end_error = float(np.linalg.norm(positions[-1] - end))
    phase_keys = ("times_astar", "times_corridor", "times_opt")
    phases = {key: float(raw[key]) for key in phase_keys}
    if any(not math.isfinite(value) or value < 0 for value in phases.values()):
        raise ValueError("CatNIPS returned invalid phase timings")
    return {
        "status": "success", "final_trajectory": positions.tolist(),
        "final_trajectory_source": "catnips_spline", "final_trajectory_point_count": len(positions),
        "final_path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "actual_start": positions[0].tolist(), "actual_end": positions[-1].tolist(),
        "start_error_m": start_error, "end_error_m": end_error,
        "endpoint_match": max(start_error, end_error) <= settings["endpoint_tolerance_m"],
        "planning_runtime_s": sum(phases[key] for key in phase_keys[:2]),
        "optimizer_runtime_s": phases["times_opt"], **phases,
        "optimization_accepted": True,
    }


def run_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    settings = request["settings"]
    start, end = request["start"], request["end"]
    result_path, raw_path = Path(request["result_path"]), Path(request["raw_path"])
    result = {
        "schema_version": 1, "planner": "catnips", "status": "process_error",
        "requested_start": start, "requested_end": end, "coordinate_frame": "dataset",
        "source_row": request.get("source_row"), "source_index": request.get("source_index"),
        "final_trajectory": None, "final_trajectory_source": None,
        "final_trajectory_point_count": 0, "final_path_length_m": None,
        "planning_runtime_s": None, "optimizer_runtime_s": None,
        "optimization_requested": True, "optimization_attempted": False,
        "optimization_accepted": False, "endpoint_match": False,
        "effective_robot_radius": settings["robot_radius"],
        "planning_resolution": settings["planning_resolution"],
        "collision_check_resolution": settings["collision_check_resolution"],
        "endpoint_tolerance_m": settings["endpoint_tolerance_m"],
        "raw_output_json": None,
        "collision_query_timing": {"enabled": settings["log_collision_queries"]},
    }
    adapter = CatnipsAdapter(settings)
    initializing = True
    try:
        adapter.initialize(purr_output_dir=result_path.parent / "purr")
        initializing = False
        raw = adapter.generate_path(start, end)
        result.update(normalize_output(raw, start, end, settings))
    except Exception as error:
        result.update(status="process_error" if initializing else "planning_failed",
                      failure_phase=adapter.phase, error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        print(result["traceback"], file=sys.stderr)
    finally:
        result.update(adapter.timings)
        result["purr_mesh_path"] = adapter.purr_mesh_path
        result["purr_coordinate_frame"] = "model" if adapter.purr_mesh_path else None
        result["optimization_attempted"] = adapter.optimization_attempted
        result["optimizer_runtime_s"] = adapter.timings.get("times_opt")
        planning_times = [adapter.timings.get(key) for key in ("times_astar", "times_corridor")]
        result["planning_runtime_s"] = (sum(value for value in planning_times if value is not None)
                                        if any(value is not None for value in planning_times) else None)
        # Save partial geometry even if corridor creation or optimization failed.
        try:
            if adapter.raw:
                write_json(raw_path, adapter.raw)
                result["raw_output_json"] = str(raw_path)
            if adapter.query_logger is not None:
                result["collision_query_timing"] = adapter.query_logger.save(result_path.parent / "collision_queries.csv")
        except Exception as error:
            result.update(status="process_error", artifact_error=f"{type(error).__name__}: {error}")
            print(f"[CatNIPS][Artifacts] {error}", file=sys.stderr)
        if result["status"] != "success":
            result.update(final_trajectory=None, final_trajectory_source=None,
                          final_trajectory_point_count=0, final_path_length_m=None,
                          endpoint_match=False, optimization_accepted=False)
        write_json(result_path, result)
    return int(result["status"] == "process_error")

def read_run_result(path):
    result = json.loads(Path(path).read_text())
    if not isinstance(result, dict) or result.get("status") not in {
            "success", "planning_failed", "process_error"}:
        raise ValueError("invalid structured run status")
    if result["status"] == "success":
        trajectory = np.asarray(result.get("final_trajectory"), dtype=np.float64)
        if (trajectory.ndim != 2 or trajectory.shape[1] != 3 or len(trajectory) < 2
                or not np.all(np.isfinite(trajectory))):
            raise ValueError("successful run has an invalid trajectory")
        for key in ("effective_robot_radius", "planning_resolution", "collision_check_resolution"):
            positive_float(result[key])
    elif result.get("final_trajectory") is not None:
        raise ValueError("failed run must not contain a final trajectory")
    return result


def execute_trial(command, log_path, result_path):
    started = time.perf_counter()
    result, error, returncode = None, None, None
    try:
        with log_path.open("w") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                       check=False, text=True, cwd=result_path.parent)
        returncode = completed.returncode
        try:
            result = read_run_result(result_path)
        except (OSError, ValueError, TypeError, KeyError, argparse.ArgumentTypeError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        status = ("process_error" if returncode != 0 else
                  "result_error" if result is None else result["status"])
        if returncode != 0 and result is not None and result["status"] == "success":
            error = "child exited unsuccessfully after writing a success result; trajectory not accepted"
            result = None
    except OSError as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = "process_error"
    return {"status": status, "returncode": returncode, "result": result,
            "result_error": error, "duration_s": time.perf_counter() - started,
            "log": str(log_path)}


def audit_record(record, checker, settings):
    """Audit the complete saved polyline in dataset coordinates, without sampling."""
    record["gt_collision"] = None
    if record["status"] != "success":
        return
    result = record["result"]
    started = time.perf_counter()
    try:
        audit = checker.audit_path(result["final_trajectory"], result["effective_robot_radius"])
    finally:
        record["gt_audit_runtime_s"] = time.perf_counter() - started
    audit["evaluation_runtime_s"] = record["gt_audit_runtime_s"]
    record["gt_collision"] = audit


def polytope_wireframe(halfspaces, source_transform):
    """Reconstruct saved A x <= b polytopes and display their edges in dataset coordinates."""
    import open3d as o3d
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    halfspaces = np.asarray(halfspaces, dtype=np.float64)
    if (halfspaces.ndim != 2 or halfspaces.shape[1] != 4
            or not np.all(np.isfinite(halfspaces))):
        raise ValueError("polytope must contain finite [Ax, Ay, Az, b] rows")
    normals, offsets = halfspaces[:, :3], halfspaces[:, 3]
    norms = np.linalg.norm(normals, axis=1)
    # The Chebyshev center supplies the strict interior point required by Qhull.
    interior = linprog([0, 0, 0, -1], A_ub=np.column_stack([normals, norms]),
                       b_ub=offsets, bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if not interior.success or interior.x[3] <= 0:
        raise ValueError("polytope has no bounded, strictly positive interior sphere")
    vertices = HalfspaceIntersection(
        np.column_stack([normals, -offsets]), interior.x[:3]).intersections
    hull = ConvexHull(vertices)
    edges = set()
    for face_index, triangle in enumerate(hull.simplices):
        for opposite_vertex, neighbor in enumerate(hull.neighbors[face_index]):
            # Adjacent coplanar triangles share a face diagonal, not a polytope edge.
            if neighbor >= 0 and np.allclose(hull.equations[face_index], hull.equations[neighbor],
                                             rtol=1e-7, atol=1e-9):
                continue
            edges.add(tuple(sorted(np.delete(triangle, opposite_vertex).tolist())))
    geometry = o3d.geometry.LineSet(
        o3d.utility.Vector3dVector(transform_points(vertices, source_transform)),
        o3d.utility.Vector2iVector(np.asarray(sorted(edges), dtype=np.int32).reshape(-1, 2)))
    return geometry


def visualize_record(record, mesh, settings, export=False, show=False):
    import open3d as o3d

    result = record.get("result") or {}
    trajectory = result.get("final_trajectory")
    geometries = []
    if mesh is not None:
        geometry = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
        geometry.compute_vertex_normals()
        geometry.paint_uniform_color([0.65, 0.65, 0.65])
        geometries.append(geometry)

    def line(points, color):
        points = np.asarray(points)
        lines = np.column_stack([np.arange(len(points) - 1), np.arange(1, len(points))])
        geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),
                                      o3d.utility.Vector2iVector(lines))
        geometry.paint_uniform_color(color)
        geometries.append(geometry)

    def marker(point, color, radius=None):
        sphere = o3d.geometry.TriangleMesh.create_sphere(
            radius=settings["robot_radius"] if radius is None else radius)
        sphere.translate(point)
        sphere.paint_uniform_color(color)
        geometries.append(sphere)

    marker(record["start"], [0.1, 0.3, 1])
    marker(record["end"], [1, 0.5, 0.1])
    raw_path = result.get("raw_output_json")
    if raw_path:
        raw = json.loads(Path(raw_path).read_text())
        if raw.get("path"):
            line(transform_points(raw["path"], settings["transform"]["source_transform"]), [0.6, 0.4, 0.8])
        if show:
            palette = ([0.1, 0.7, 1.0], [1.0, 0.3, 0.7], [1.0, 0.75, 0.1])
            for index, halfspaces in enumerate(raw.get("polytopes", [])):
                try:
                    geometry = polytope_wireframe(halfspaces, settings["transform"]["source_transform"])
                    geometry.paint_uniform_color(palette[index % len(palette)])
                    geometries.append(geometry)
                except Exception as error:
                    message = f"polytope {index}: {type(error).__name__}: {error}"
                    record.setdefault("polytope_visualization_errors", []).append(message)
                    print(f"[CatNIPS][Visualization] {message}", file=sys.stderr)
    if trajectory is not None:
        points = np.asarray(trajectory)
        line(points, [0.1, 0.8, 0.2])
        marker(points[0], [0.1, 0.8, 0.8])
        marker(points[-1], [0.8, 0.8, 0.1])
        if export:
            tube = o3d.geometry.TriangleMesh()
            for start, end in zip(points[:-1], points[1:]):
                delta = end - start
                length = np.linalg.norm(delta)
                if length < 1e-12:
                    continue
                cylinder = o3d.geometry.TriangleMesh.create_cylinder(
                    radius=settings["robot_radius"], height=float(length), resolution=12)
                axis = delta / length
                rotation_axis = np.cross([0, 0, 1], axis)
                norm = np.linalg.norm(rotation_axis)
                if norm > 1e-12:
                    rotation_vector = rotation_axis / norm * math.acos(float(np.clip(axis[2], -1, 1)))
                else:
                    rotation_vector = np.array([math.pi if axis[2] < 0 else 0, 0, 0])
                cylinder.rotate(o3d.geometry.get_rotation_matrix_from_axis_angle(rotation_vector), center=(0, 0, 0))
                cylinder.translate((start + end) / 2)
                tube += cylinder
            output = Path(record["run_result_json"]).parent / "path_mesh.ply"
            if not o3d.io.write_triangle_mesh(str(output), tube):
                raise OSError(f"could not write {output}")
            record["path_mesh"] = str(output)
    audit = record.get("gt_collision") or {}
    segment = audit.get("first_collision_segment_index")
    title = f"CatNIPS trial {record['index']}: {record['status']}"
    if segment is not None and trajectory is not None:
        line(np.asarray(trajectory)[segment:segment + 2], [1, 0, 0])
        center, surface = audit["first_collision_point"], audit["first_collision_mesh_point"]
        line([center, surface], [1, 0, 1])
        witness_radius = max(settings["robot_radius"] * .15, 1e-4)
        marker(center, [1, 0, 0], witness_radius)
        marker(surface, [1, 0, 1], witness_radius)
        title += " | red segment/center, magenta surface: closest points on first colliding segment (not earliest contact)"
    if show:
        o3d.visualization.draw_geometries(geometries, window_name=title)


def summarize_manifest(manifest):
    # A process error cannot count as success even if it left a result behind.
    normalized = dict(manifest, runs=[dict(run, result=run.get("result") if run["status"] == "success"
                                         else dict(run.get("result") or {}, status=run["status"]))
                                     for run in manifest["runs"]])
    summary = report.summarize_manifest(normalized)
    executed = [run for run in manifest["runs"] if run["status"] != "dry_run"]
    summary["attempted_runs"] = len(executed)
    summary["planning_success_rate"] = summary["successful_runs"] / len(executed) if executed else None
    matches = sum(run["status"] == "success" and (run.get("result") or {}).get("endpoint_match", False)
                  for run in executed)
    matched_free = sum(run["status"] == "success" and (run.get("result") or {}).get("endpoint_match", False)
                       and isinstance(run.get("gt_collision"), dict) and not run["gt_collision"]["collided"]
                       for run in executed)
    missing_matched_audit = any(
        run["status"] == "success" and (run.get("result") or {}).get("endpoint_match", False)
        and run.get("gt_collision") is None for run in executed)
    summary.update(endpoint_matched_runs=matches, endpoint_matched_collision_free_runs=matched_free,
                   endpoint_matched_collision_free_success_rate=(
                       matched_free / len(executed) if executed and not missing_matched_audit else None))
    for key in ("initialization_runtime_s", "generate_path_runtime_s", "times_astar", "purr_runtime_s",
                "times_corridor", "times_opt", "start_error_m", "end_error_m"):
        summary[key] = report._numeric_summary((run.get("result") or {}).get(key) for run in executed)
    query_records = [query for run in executed
                     for query in (run.get("result") or {}).get("collision_query_timing", {}).get("queries", [])]
    summary["collision_query_timing"] = summarize_queries(query_records)
    return summary


def run_automation(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if (manifest_path.exists() or any(args.output_dir.glob("run_[0-9]*"))
            or (args.output_dir / "runs.csv").exists() or (args.output_dir / "source_runs.csv").exists()):
        raise FileExistsError(f"benchmark output already exists: {args.output_dir}; choose a new --output-dir")
    source = args.csv_source
    snapshot_path = args.output_dir / "source_runs.csv"
    snapshot_path.write_bytes(source["content"])
    manifest = {
        "schema_version": 4, "method": "catnips", "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config), "nerf_config": str(args.nerf_config),
        "reference_root": str(args.reference_root), "settings": args.settings,
        "source_csv": {"path": source["path"], "sha256": source["sha256"],
                       "row_count": source["row_count"], "snapshot_path": str(snapshot_path)},
        "seed": args.seed, "iterations_requested": source["row_count"], "dry_run": args.dry_run,
        "debug": args.debug, "runs": [],
        "log_collision_queries": args.settings.get("log_collision_queries", False),
    }
    mesh = None
    checker = None
    gt_runtime = 0.0
    gt = {"status": "skipped_dry_run" if args.dry_run else "success",
          "mesh_path": args.settings["mesh_path"], "audit_definition": AUDIT_DEFINITION,
          "method": AUDIT_DEFINITION, "backend": AUDIT_BACKEND,
          "checker_provenance": CHECKER_PROVENANCE,
          "configured_gt_backend": args.settings["gt_backend"],
          "configured_collision_check_resolution": args.settings["collision_check_resolution"],
          "chunk_size": args.settings["mesh_chunk_size"]}
    if not args.dry_run:
        started = time.perf_counter()
        try:
            mesh = report.load_ground_truth_mesh(gt["mesh_path"])
            gt.update(report.validate_watertight_components(mesh))
            from catnips_benchmark.swept_mesh_collision import SweptMeshCollisionChecker
            checker = SweptMeshCollisionChecker(mesh, chunk_size=gt["chunk_size"])
        except Exception as error:
            gt.update(status="error", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
            print(f"[CatNIPS][GT] {gt['error']}", file=sys.stderr)
        gt["initialization_runtime_s"] = time.perf_counter() - started
        gt_runtime += gt["initialization_runtime_s"]
    manifest["gt_audit"] = gt
    write_json(manifest_path, manifest)
    failed = 0
    for index, pair in enumerate(source["rows"]):
        start, end = pair["start"], pair["end"]
        directory = args.output_dir / f"run_{index:04d}"
        directory.mkdir()
        result_path = directory / "result.json"
        request_path = directory / "request.json"
        write_json(request_path, {"settings": args.settings, "start": start, "end": end,
                                  "source_row": pair["source_row"], "source_index": pair["source_index"],
                                  "result_path": str(result_path), "raw_path": str(directory / "catnips_output.json")})
        command = [sys.executable, str(Path(__file__).resolve()), "--worker-request", str(request_path)]
        record = {"index": index, "start": start, "end": end, "command": command,
                  "source_row": pair["source_row"], "source_index": pair["source_index"],
                  "run_result_json": str(result_path), "gt_collision": None, "status": "running"}
        manifest["runs"].append(record)
        write_json(manifest_path, manifest)
        print(f"[CatNIPS {index + 1}/{source['row_count']}] {shlex.join(command)}", flush=True)
        if args.dry_run:
            record.update(status="dry_run", returncode=None)
        else:
            record.update(execute_trial(command, directory / "run.log", result_path))
            write_json(manifest_path, manifest)
            failed += record["status"] != "success"
            if checker is not None:
                started = time.perf_counter()
                try:
                    audit_record(record, checker, args.settings)
                except Exception as error:
                    record["gt_audit_error"] = f"{type(error).__name__}: {error}"
                    record["gt_audit_traceback"] = traceback.format_exc()
                    gt.update(status="error", error="one or more trajectory audits failed; see runs")
                    print(f"[CatNIPS][GT] trial {index}: {record['gt_audit_error']}", file=sys.stderr)
                gt_runtime += time.perf_counter() - started
            elif record["status"] == "success":
                record["gt_audit_error"] = "GT checker initialization failed: " + gt["error"]
            # Store the parent-process audit alongside the isolated worker result.
            if record.get("result") is not None:
                record["result"]["gt_collision"] = record["gt_collision"]
                for key in ("gt_audit_error", "gt_audit_traceback", "gt_audit_runtime_s"):
                    if key in record:
                        record["result"][key] = record[key]
                write_json(result_path, record["result"])
            show = args.visualize or (args.debug and record["status"] != "success")
            write_json(manifest_path, manifest)
            if show or args.export_path_mesh:
                try:
                    visualize_record(record, mesh, args.settings,
                                     export=args.export_path_mesh, show=show)
                except Exception as error:
                    record["visualization_error"] = f"{type(error).__name__}: {error}"
                    print(f"[CatNIPS][Visualization] trial {index}: {record['visualization_error']}", file=sys.stderr)
            print(f"[CatNIPS] status={record['status']}, log={record['log']}", flush=True)
        write_json(manifest_path, manifest)
        if failed and args.fail_fast:
            break
    manifest.update(iterations_completed=len(manifest["runs"]), failed_runs=failed,
                    dry_runs=sum(run["status"] == "dry_run" for run in manifest["runs"]))
    manifest["summary"] = summarize_manifest(manifest)
    manifest["successful_runs"] = manifest["summary"]["successful_runs"]
    for key in ("audited_trajectories", "collision_free_trajectories", "collision_free_rate"):
        gt[key] = manifest["summary"][key]
    gt["colliding_trajectories"] = gt["audited_trajectories"] - gt["collision_free_trajectories"]
    gt["runtime_s"] = gt_runtime
    manifest["reports"] = {key: str(args.output_dir / name) for key, name in
                           (("csv", "runs.csv"), ("markdown", "report.md"), ("plot", "summary.png"))}
    write_json(manifest_path, manifest)
    report_errors = []
    for kind, writer in (("csv", report.write_csv_report), ("markdown", report.write_markdown_report),
                         ("plot", report.write_summary_plot)):
        try:
            writer(Path(manifest["reports"][kind]), manifest)
        except Exception as error:
            report_errors.append(f"{kind}: {type(error).__name__}: {error}")
            print(f"[CatNIPS][Report] {report_errors[-1]}", file=sys.stderr)
    manifest["report_errors"] = report_errors
    write_json(manifest_path, manifest)
    print(f"[CatNIPS] manifest={manifest_path}, successful={manifest['successful_runs']}, failed={failed}")
    return int(bool(failed or gt["status"] == "error" or report_errors
                    or any(run.get("visualization_error") for run in manifest["runs"])))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        parser = argparse.ArgumentParser(description="Internal isolated CatNIPS worker")
        parser.add_argument("--worker-request", type=Path, required=True)
        return run_worker(parser.parse_args(argv).worker_request)
    args = parse_args(argv)
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            print("CatNIPS requires CUDA; use --dry-run to inspect the benchmark without a GPU", file=sys.stderr)
            return 1
    return run_automation(args)


if __name__ == "__main__":
    raise SystemExit(main())
