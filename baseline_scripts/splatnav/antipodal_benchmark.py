"""Shared CSV replay, isolated execution, GT audit, and artifacts for baseline benchmarks.

Planner entrypoints supply their own worker and normalization; heavy imports stay lazy.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml
from splatplan import benchmark_utils as report
from splatplan.coordinate_utils import transform_points
from splatplan.query_timing import summarize_queries, QUERY_TYPES

PROJECT_ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = PROJECT_ROOT.parent.parent / "svraster_path"
AUDIT_DEFINITION = "continuous_capsule_triangle"
AUDIT_BACKEND = "numpy_float64_rtree"
CHECKER_PROVENANCE = json.loads(
    (PROJECT_ROOT / "splatplan/swept_mesh_collision.provenance.json").read_text())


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

    label = settings.get("display_name", "SplatPlan")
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
    seed_path = result.get("seed_path_json")
    if seed_path:
        seed = json.loads(Path(seed_path).read_text())
        line(seed["dataset_path"], [0.6, 0.4, 0.8])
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
                    print(f"[{label}][Visualization] {message}", file=sys.stderr)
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
    title = f"{label} trial {record['index']}: {record['status']}"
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
    for key in ("initialization_runtime_s", "generate_path_runtime_s", "times_astar", "times_collision_set",
                "times_polytope", "times_opt", "start_error_m", "end_error_m",
                "voxel_preparation_runtime_s", "initialization_smoothing_runtime_s",
                "astar_initialization_runtime_s", "pipeline_runtime_s"):
        summary[key] = report._numeric_summary((run.get("result") or {}).get(key) for run in executed)
    query_records = [query for run in executed
                     for query in (run.get("result") or {}).get("collision_query_timing", {}).get("queries", [])]
    summary["collision_query_timing"] = summarize_queries(query_records, manifest.get("query_types", QUERY_TYPES))
    if manifest.get("method") == "nerfnav":
        summary["density_query_phases"] = {
            phase: summarize_queries([row for row in query_records if row.get("phase") == phase],
                                     ("nerf_density",))["nerf_density"]
            for phase in ("voxel_preparation", "optimization")}
    return summary



def run_automation(args, adapter):
    """The adapter is the entrypoint module, including its injectable worker boundary."""
    method = adapter.METHOD
    label = adapter.DISPLAY_NAME
    execute_trial = adapter.execute_trial
    audit_record = adapter.audit_record
    visualize_record = adapter.visualize_record
    summarize_manifest = adapter.summarize_manifest
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if (manifest_path.exists() or any(args.output_dir.glob("run_[0-9]*"))
            or (args.output_dir / "runs.csv").exists() or (args.output_dir / "source_runs.csv").exists()):
        raise FileExistsError(f"benchmark output already exists: {args.output_dir}; choose a new --output-dir")
    source = args.csv_source
    snapshot_path = args.output_dir / "source_runs.csv"
    snapshot_path.write_bytes(source["content"])
    manifest = {
        "schema_version": 4, "method": method, "created_at": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config), adapter.MODEL_CONFIG_KEY: args.settings[adapter.MODEL_CONFIG_KEY],
        "reference_root": str(args.reference_root), "settings": args.settings,
        "source_csv": {"path": source["path"], "sha256": source["sha256"],
                       "row_count": source["row_count"], "snapshot_path": str(snapshot_path)},
        "seed": args.seed, "iterations_requested": source["row_count"], "dry_run": args.dry_run,
        "debug": args.debug, "runs": [],
        "log_collision_queries": args.settings.get("log_collision_queries", False),
    }
    if method != "splatplan":
        manifest["query_types"] = ["nerf_density"]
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
            from splatplan.swept_mesh_collision import SweptMeshCollisionChecker
            checker = SweptMeshCollisionChecker(mesh, chunk_size=gt["chunk_size"])
        except Exception as error:
            gt.update(status="error", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
            print(f"[{label}][GT] {gt['error']}", file=sys.stderr)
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
                                  "result_path": str(result_path), "raw_path": str(directory / f"{method}_output.json")})
        command = [sys.executable, str(Path(adapter.__file__).resolve()), "--worker-request", str(request_path)]
        record = {"index": index, "start": start, "end": end, "command": command,
                  "source_row": pair["source_row"], "source_index": pair["source_index"],
                  "run_result_json": str(result_path), "gt_collision": None, "status": "running"}
        manifest["runs"].append(record)
        write_json(manifest_path, manifest)
        print(f"[{label} {index + 1}/{source['row_count']}] {shlex.join(command)}", flush=True)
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
                    print(f"[{label}][GT] trial {index}: {record['gt_audit_error']}", file=sys.stderr)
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
                    print(f"[{label}][Visualization] trial {index}: {record['visualization_error']}", file=sys.stderr)
            print(f"[{label}] status={record['status']}, log={record['log']}", flush=True)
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
            print(f"[{label}][Report] {report_errors[-1]}", file=sys.stderr)
    manifest["report_errors"] = report_errors
    write_json(manifest_path, manifest)
    print(f"[{label}] manifest={manifest_path}, successful={manifest['successful_runs']}, failed={failed}")
    return int(bool(failed or gt["status"] == "error" or report_errors
                    or any(run.get("visualization_error") for run in manifest["runs"])))

