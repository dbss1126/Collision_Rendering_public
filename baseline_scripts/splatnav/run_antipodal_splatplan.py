#!/usr/bin/env python3
"""Benchmark SplatPlan by replaying start/end pairs from a reference runs.csv.

Coordinates and physical dimensions supplied here are in the dataset frame.
The worker converts them to Nerfstudio's model frame; reports use dataset units.
See README.md for a complete Stonehenge example.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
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

from splatplan import benchmark_utils as report
from splatplan.coordinate_utils import load_transform, transform_points, transform_bounds
from splatplan.query_timing import CollisionQueryLogger, summarize_queries

import antipodal_benchmark as shared_benchmark
from antipodal_benchmark import (
    PROJECT_ROOT, REFERENCE_ROOT, AUDIT_DEFINITION, AUDIT_BACKEND, CHECKER_PROVENANCE,
    positive_float, positive_int, write_json, read_mapping, read_reference_runs,
    read_run_result, execute_trial, audit_record, polytope_wireframe, visualize_record,
    summarize_manifest,
)

METHOD = "splatplan"
DISPLAY_NAME = "SplatPlan"
MODEL_CONFIG_KEY = "gsplat_config"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="reference method's planning YAML")
    parser.add_argument("--gsplat-config", type=Path, required=True)
    parser.add_argument("--voxel-resolution", type=positive_int, nargs="+", required=True,
                        help="SplatPlan cell counts: one integer or X Y Z")
    parser.add_argument("--runs-csv", type=Path, required=True,
                        help="reference runs.csv containing dataset-frame start/end JSON arrays; every row is replayed")
    parser.add_argument("--seed", type=int, default=0,
                        help="planner random seed only; does not change the imported endpoints (default: 0)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--mesh", type=Path, help="override dataset-frame GT mesh")
    parser.add_argument("--vmax", type=positive_float, default=0.1)
    parser.add_argument("--amax", type=positive_float, default=0.1)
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
    lower = report._as_finite_vector("voxel.crop_min", voxel["crop_min"])
    upper = report._as_finite_vector("voxel.crop_max", voxel["crop_max"])
    if np.any(upper <= lower):
        raise ValueError("every voxel.crop_max must exceed voxel.crop_min")
    transform = load_transform(args.gsplat_config)
    model_lower, model_upper = transform_bounds(lower, upper, transform["model_transform"])
    cell_sizes = (model_upper - model_lower) / args.voxel_resolution
    source_cell_sizes = cell_sizes / transform["scale"]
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
        "gsplat_config": str(args.gsplat_config), "mesh_path": str(mesh_path),
        "robot_radius": robot_radius, "vmax": args.vmax, "amax": args.amax,
        "lower_bound": lower.tolist(), "upper_bound": upper.tolist(),
        "model_lower_bound": model_lower.tolist(), "model_upper_bound": model_upper.tolist(),
        "voxel_resolution": args.voxel_resolution, "model_cell_sizes": cell_sizes.tolist(),
        "source_cell_sizes": source_cell_sizes.tolist(), "transform": transform,
        "spline_degree": 6, "spline_samples_per_section": 10,
        "planning_resolution": float(source_cell_sizes.min()),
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
        args.gsplat_config = args.gsplat_config.expanduser().resolve()
        args.reference_root = args.reference_root.expanduser().resolve()
        for path in (args.config, args.gsplat_config):
            if not path.is_file():
                raise ValueError(f"config does not exist: {path}")
        if len(args.voxel_resolution) == 1:
            args.voxel_resolution *= 3
        if len(args.voxel_resolution) != 3:
            raise ValueError("--voxel-resolution requires one or three integers")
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
        args.output_dir = Path("antipodal_runs") / f"{args.config.stem}_splatplan_{stamp}"
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def normalize_output(raw, start, end, settings):
    if not raw.get("feasible"):
        raise ValueError("SplatPlan reported an infeasible trajectory")
    trajectory = np.asarray(raw["traj"], dtype=np.float64)
    if (trajectory.ndim != 2 or trajectory.shape[1] != 12 or len(trajectory) < 2
            or not np.all(np.isfinite(trajectory))):
        raise ValueError("SplatPlan trajectory must be a finite N x 12 array with N >= 2")
    positions = transform_points(trajectory[:, :3], settings["transform"]["source_transform"])
    start_error = float(np.linalg.norm(positions[0] - start))
    end_error = float(np.linalg.norm(positions[-1] - end))
    phase_keys = ("times_astar", "times_collision_set", "times_polytope", "times_opt")
    phases = {key: float(raw[key]) for key in phase_keys}
    if any(not math.isfinite(value) or value < 0 for value in phases.values()):
        raise ValueError("SplatPlan returned invalid phase timings")
    return {
        "status": "success", "final_trajectory": positions.tolist(),
        "final_trajectory_source": "splatplan_spline", "final_trajectory_point_count": len(positions),
        "final_path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "actual_start": positions[0].tolist(), "actual_end": positions[-1].tolist(),
        "start_error_m": start_error, "end_error_m": end_error,
        "endpoint_match": max(start_error, end_error) <= settings["endpoint_tolerance_m"],
        "planning_runtime_s": sum(phases[key] for key in phase_keys[:3]),
        "optimizer_runtime_s": phases["times_opt"], **phases,
        "optimization_accepted": True,
    }


def initialize_planner(settings):
    # Heavy/GPU imports deliberately stay out of help, dry-run, and reporting.
    import torch
    from splat.splat_utils import GSplatLoader
    from splatplan.splatplan import SplatPlan
    from splatplan.spline_utils import SplinePlanner

    if not torch.cuda.is_available():
        raise RuntimeError("SplatPlan requires CUDA; use --dry-run to inspect pairs without a GPU")
    device = torch.device("cuda")
    torch.serialization.add_safe_globals([np.core.multiarray.scalar])
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"] % (2**32))
    scale = settings["transform"]["scale"]
    robot = {key: settings[key] * scale for key in ("vmax", "amax")}
    robot["radius"] = settings["robot_radius"] * scale
    voxel = {
        "lower_bound": torch.tensor(settings["model_lower_bound"], device=device, dtype=torch.float32),
        "upper_bound": torch.tensor(settings["model_upper_bound"], device=device, dtype=torch.float32),
        "resolution": torch.tensor(settings["voxel_resolution"], device=device),
    }
    # Nerfstudio training configs contain dataset paths relative to splatnav.
    # Restore the isolated trial cwd before planning/debug mesh writes.
    previous_directory = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        gsplat = GSplatLoader(Path(settings["gsplat_config"]), device)
    finally:
        os.chdir(previous_directory)
    spline = SplinePlanner(spline_deg=settings["spline_degree"],
                           N_sec=settings["spline_samples_per_section"], device=device)
    original_optimize = spline.optimize_b_spline
    spline.benchmark_optimization_attempted = False

    def observed_optimize(*args, **kwargs):
        spline.benchmark_optimization_attempted = True
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            return original_optimize(*args, **kwargs)
        finally:
            torch.cuda.synchronize()
            spline.benchmark_optimizer_runtime_s = time.perf_counter() - started

    spline.optimize_b_spline = observed_optimize
    planner = SplatPlan(gsplat, robot, voxel, spline, device)
    torch.cuda.synchronize()
    return planner


def call_planner(planner, start, end, settings):
    import torch
    points = transform_points([start, end], settings["transform"]["model_transform"])
    points = torch.as_tensor(points, dtype=torch.float32, device=planner.device)
    torch.cuda.synchronize()
    started = time.perf_counter()
    try:
        return planner.generate_path(points[0], points[1])
    finally:
        torch.cuda.synchronize()
        # Also retain total elapsed time when the baseline raises an exception.
        planner.benchmark_generate_path_runtime_s = time.perf_counter() - started


def run_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    settings = request["settings"]
    start, end = request["start"], request["end"]
    result_path = Path(request["result_path"])
    raw_path = Path(request["raw_path"])
    result = {
        "schema_version": 1, "planner": "splatplan", "status": "process_error",
        "requested_start": start, "requested_end": end, "coordinate_frame": "dataset",
        "source_row": request.get("source_row"), "source_index": request.get("source_index"),
        "final_trajectory": None, "final_trajectory_source": None,
        "final_trajectory_point_count": 0, "final_path_length_m": None,
        "planning_runtime_s": None, "optimizer_runtime_s": None,
        "generate_path_runtime_s": None, "initialization_runtime_s": None,
        "optimization_requested": True, "optimization_attempted": False,
        "optimization_accepted": False, "endpoint_match": False,
        "effective_robot_radius": settings["robot_radius"],
        "planning_resolution": settings["planning_resolution"],
        "collision_check_resolution": settings["collision_check_resolution"],
        "endpoint_tolerance_m": settings["endpoint_tolerance_m"],
        "raw_output_json": None,
    }
    planner = None
    query_logger = None
    result["collision_query_timing"] = {"enabled": settings.get("log_collision_queries", False)}
    phase = "initialization"
    started = time.perf_counter()
    try:
        planner = initialize_planner(settings)
        result["initialization_runtime_s"] = time.perf_counter() - started
        phase = "planning"
        if settings.get("log_collision_queries", False):
            import torch
            query_logger = CollisionQueryLogger(torch.cuda.synchronize)
        with query_logger.instrument(planner) if query_logger is not None else nullcontext():
            raw = call_planner(planner, start, end, settings)
        result["optimization_attempted"] = True
        write_json(raw_path, raw)
        result["raw_output_json"] = str(raw_path)
        result.update(normalize_output(raw, start, end, settings))
    except Exception as error:
        result.update(status="planning_failed" if phase == "planning" else "process_error",
                      failure_phase=phase, error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        if phase == "initialization":
            result["initialization_runtime_s"] = time.perf_counter() - started
        print(result["traceback"], file=sys.stderr)
    finally:
        if planner is not None:
            result["generate_path_runtime_s"] = getattr(planner, "benchmark_generate_path_runtime_s", None)
            spline = getattr(planner, "spline_planner", None)
            result["optimization_attempted"] = getattr(
                spline, "benchmark_optimization_attempted", result["optimization_attempted"])
            if result["optimizer_runtime_s"] is None:
                result["optimizer_runtime_s"] = getattr(spline, "benchmark_optimizer_runtime_s", None)
        if settings.get("log_collision_queries", False):
            # Save after generate_path and its timer have finished, including failure paths.
            if query_logger is None:
                query_logger = CollisionQueryLogger(lambda: None)
            try:
                result["collision_query_timing"] = query_logger.save(result_path.parent / "collision_queries.csv")
            except OSError as error:
                result["collision_query_timing"].update(error=f"{type(error).__name__}: {error}")
                result.update(status="process_error", final_trajectory=None,
                              final_trajectory_source=None, final_trajectory_point_count=0,
                              final_path_length_m=None, endpoint_match=False, optimization_accepted=False)
                print(f"[SplatPlan][QueryTiming] {error}", file=sys.stderr)
        write_json(result_path, result)
    return 1 if result["status"] == "process_error" else 0


def run_automation(args):
    return shared_benchmark.run_automation(args, sys.modules[__name__])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        parser = argparse.ArgumentParser(description="Internal isolated SplatPlan worker")
        parser.add_argument("--worker-request", type=Path, required=True)
        return run_worker(parser.parse_args(argv).worker_request)
    args = parse_args(argv)
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            print("SplatPlan requires CUDA; use --dry-run to inspect the benchmark without a GPU", file=sys.stderr)
            return 1
    return run_automation(args)


if __name__ == "__main__":
    raise SystemExit(main())
