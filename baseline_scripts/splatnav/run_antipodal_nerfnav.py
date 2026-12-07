#!/usr/bin/env python3
"""Replay reference runs.csv endpoints with the bundled, unchanged NeRFNav baseline.

Input coordinates and GT audits use dataset units; planning uses NeRF model units.
Help and dry-run do not import the GPU planner. See README.md for Stonehenge usage.
"""
import argparse
from contextlib import nullcontext
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import yaml

import antipodal_benchmark as shared_benchmark
from antipodal_benchmark import (
    PROJECT_ROOT, REFERENCE_ROOT, AUDIT_DEFINITION, positive_float, positive_int,
    read_mapping, read_reference_runs, write_json, read_run_result, execute_trial,
    audit_record, visualize_record, summarize_manifest,
)
from splatplan.coordinate_utils import load_transform, transform_points, transform_bounds
from nerfnav.benchmark_timing import DensityQueryLogger, PlannerTiming

METHOD = "nerfnav"
DISPLAY_NAME = "NeRFNav"
MODEL_CONFIG_KEY = "nerf_config"
DEFAULTS = {"T_final": 10., "steps": 100, "lr": 1e-4, "epochs_init": 100,
            "cutoff": .3, "penalty": 100.}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="reference planning YAML; optional nerfnav settings")
    parser.add_argument("--nerf-config", type=Path, required=True, help="trained NeRF config.yml")
    parser.add_argument("--runs-csv", type=Path, required=True, help="dataset-frame start/end JSON arrays")
    parser.add_argument("--voxel-resolution", type=positive_int, required=True,
                        help="one cell count used along each model-frame axis")
    parser.add_argument("--seed", type=int, default=0, help="planner seed only; endpoints are unchanged")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference-root", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--mesh", type=Path, help="override dataset-frame GT mesh")
    parser.add_argument("--endpoint-tolerance", type=positive_float, default=.001,
                        help="endpoint match tolerance in dataset meters")
    parser.add_argument("--log-collision-queries", action="store_true",
                        help="profile existing NeRF density batches; adds CUDA synchronization overhead")
    for option in ("visualize", "debug", "export-path-mesh", "fail-fast", "dry-run"):
        parser.add_argument("--" + option, action="store_true")
    return parser


def resolve_settings(args):
    config = read_mapping(args.config)
    planning, voxel = config.get("planning", {}), config.get("voxel", {})
    audit = config.get("conservativeness", {})
    radius = positive_float(planning["robot_radius"])
    lower = shared_benchmark.report._as_finite_vector("voxel.crop_min", voxel["crop_min"])
    upper = shared_benchmark.report._as_finite_vector("voxel.crop_max", voxel["crop_max"])
    if np.any(upper <= lower):
        raise ValueError("every voxel.crop_max must exceed voxel.crop_min")
    transform = load_transform(args.nerf_config)
    model_lower, model_upper = transform_bounds(lower, upper, transform["model_transform"])
    cells = (model_upper - model_lower) / args.voxel_resolution
    source_cells = cells / transform["scale"]
    spacing = planning.get("collision_check_resolution")
    spacing = max(1e-4, float(source_cells.min()) / 2 if spacing is None else positive_float(spacing))
    backend = audit.get("gt_backend", "auto")
    if backend not in {"auto", "open3d", "trimesh"}:
        raise ValueError("conservativeness.gt_backend must be auto, open3d, or trimesh")
    if args.mesh:
        mesh_path = args.mesh.expanduser().resolve()
    else:
        model_path = Path(config["model"]["model_path"]).expanduser()
        if not model_path.is_absolute():
            model_path = args.config.parent / model_path
        source = Path(read_mapping(model_path / "config.yaml")["data"]["source_path"]).expanduser()
        if not source.is_absolute():
            source = args.reference_root / source
        mesh_path = (source / "scene_mesh.ply").resolve()
    overrides = config.get("nerfnav", {})
    if not isinstance(overrides, dict):
        raise ValueError("nerfnav must be a YAML mapping")
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unsupported nerfnav settings: {sorted(unknown)}")
    planner = dict(DEFAULTS, **overrides)
    for key, value in planner.items():
        if isinstance(value, bool):
            raise ValueError(f"nerfnav.{key} must be a positive number")
        if key in {"steps", "epochs_init"}:
            if not isinstance(value, int):
                raise ValueError(f"nerfnav.{key} must be a positive integer")
            planner[key] = positive_int(value)
        else:
            planner[key] = positive_float(value)
    model_radius = radius * transform["scale"]
    density = .28 / (4. / 3. * np.pi * .25**3)
    mass = (4. / 3. * np.pi * model_radius**3) * density
    planner.update(radius=model_radius, mass=mass,
                   I=np.diag([2/5 * mass * model_radius**2] * 3).tolist(),
                   g=1e-6, epochs_update=250, fade_out_epoch=0, fade_out_sharpness=10,
                   robot_samples_per_axis=10, robot_sample_count=1001,
                   start_orientation=np.eye(3).tolist(), end_orientation=np.eye(3).tolist(),
                   endpoint_linear_velocity=[0., 0., 0.], endpoint_angular_velocity=[0., 0., 0.],
                   resolution=args.voxel_resolution, lower_bound=model_lower.tolist(),
                   upper_bound=model_upper.tolist(), exp_name=args.config.stem)
    return {"nerf_config": str(args.nerf_config), "display_name": DISPLAY_NAME,
            "mesh_path": str(mesh_path), "robot_radius": radius,
            "lower_bound": lower.tolist(), "upper_bound": upper.tolist(),
            "model_lower_bound": model_lower.tolist(), "model_upper_bound": model_upper.tolist(),
            "voxel_resolution": args.voxel_resolution, "model_cell_sizes": cells.tolist(),
            "source_cell_sizes": source_cells.tolist(), "transform": transform,
            "planning_resolution": float(source_cells.min()), "collision_check_resolution": spacing,
            "gt_backend": backend, "mesh_chunk_size": positive_int(audit.get("mesh_chunk_size", 100_000)),
            "endpoint_tolerance_m": args.endpoint_tolerance, "coordinate_frame": "dataset",
            "planner_output_frame": "model", "audit_definition": AUDIT_DEFINITION,
            "seed": args.seed, "log_collision_queries": args.log_collision_queries,
            "nerfnav": planner,
            "planning_time_definition": "A* endpoint handling/search plus initialization smoothing; voxel preparation excluded",
            "success_definition": "completed optimizer with finite output; not a feasibility certificate",
            "dynamics_convention": "run_nerfnav model-frame radius, mass/inertia formulas and fixed gravity parameter"}


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        for key in ("config", "nerf_config", "reference_root", "runs_csv"):
            setattr(args, key, getattr(args, key).expanduser().resolve())
        for path in (args.config, args.nerf_config):
            if not path.is_file():
                raise ValueError(f"config does not exist: {path}")
        if args.nerf_config.name != "config.yml":
            raise ValueError("--nerf-config must point to config.yml (as required by NeRFWrapper)")
        args.csv_source = read_reference_runs(args.runs_csv)
        if args.seed < 0:
            raise ValueError("--seed must be nonnegative")
        args.settings = resolve_settings(args)
    except (ValueError, TypeError, KeyError, OSError, csv.Error, yaml.YAMLError,
            argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        args.output_dir = Path("antipodal_runs") / f"{args.config.stem}_nerfnav_{stamp}"
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def synchronize():
    import torch
    torch.cuda.synchronize()


def initialize_planner(settings, start, end):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("NeRFNav requires CUDA; use --dry-run to inspect requests without a GPU")
    from nerfnav.nav.planner import NerfNav
    from nerfnav.nav.math_utils import sample_sphere
    from nerfnav.nerf.nerf import NeRFWrapper
    torch.manual_seed(settings["seed"])
    np.random.seed(settings["seed"] % (2**32))
    device = torch.device("cuda")
    cfg = dict(settings["nerfnav"])
    for key in ("I", "lower_bound", "upper_bound"):
        cfg[key] = torch.tensor(cfg[key], dtype=torch.float32, device=device)
    cfg["robot_pcd"] = sample_sphere(cfg["radius"], cfg["robot_samples_per_axis"]).to(device)
    points = transform_points([start, end], settings["transform"]["model_transform"])
    states = [torch.tensor(np.r_[p, np.zeros(3), np.eye(3).reshape(-1), np.zeros(3)],
                           dtype=torch.float32, device=device) for p in points]
    cfg["start_state"], cfg["end_state"] = states
    previous = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)  # Nerfstudio configs contain paths relative to the repository.
        nerf = NeRFWrapper(str(Path(settings["nerf_config"]).parent), use_ns_coordinates=True)
    finally:
        os.chdir(previous)
    planner = NerfNav(*states, cfg, nerf.get_density, device)
    planner.basefolder = str(previous)
    synchronize()
    return planner


def normalize_output(raw, start, end, settings):
    if not isinstance(raw, dict):
        raise ValueError("NeRFNav output must be a mapping")
    trajectory = np.asarray(raw.get("traj"), dtype=np.float64)
    if (trajectory.ndim != 2 or trajectory.shape[1] != 9 or len(trajectory) < 2
            or not np.all(np.isfinite(trajectory))):
        raise ValueError("NeRFNav trajectory must be a finite N x 9 array with N >= 2")
    for key, width in (("angular", 15), ("action", 4)):
        values = np.asarray(raw.get(key), dtype=np.float64)
        if values.shape != (len(trajectory), width) or not np.isfinite(values).all():
            raise ValueError(f"NeRFNav {key} must be a finite N x {width} array aligned with traj")
    points = transform_points(trajectory[:, :3], settings["transform"]["source_transform"])
    errors = np.linalg.norm(points[[0, -1]] - np.asarray([start, end]), axis=1)
    return {"status": "success", "final_trajectory": points.tolist(),
            "final_trajectory_source": "nerfnav_learn_init", "final_trajectory_point_count": len(points),
            "final_path_length_m": float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()),
            "actual_start": points[0].tolist(), "actual_end": points[-1].tolist(),
            "start_error_m": float(errors[0]), "end_error_m": float(errors[1]),
            "endpoint_match": bool(errors.max() <= settings["endpoint_tolerance_m"]),
            "optimization_accepted": True, "planner_feasible": None}


def call_planner(planner, settings, result, observer, query_logger):
    from nerfnav.nav.planner import PointCloudVoxel
    with query_logger.instrument(planner) if query_logger is not None else nullcontext():
        observer.initialize_path(planner, PointCloudVoxel)
        result["planning_runtime_s"] = result["times_astar"] + result["initialization_smoothing_runtime_s"]
        result["failure_phase"] = "optimization"
        result["optimization_attempted"] = True
        if query_logger is not None:
            query_logger.phase = "optimization"
        return observer.measure("optimizer_runtime_s", planner.learn_init)


def run_worker(request_path):
    request = json.loads(Path(request_path).read_text())
    settings = request["settings"]
    start, end = request["start"], request["end"]
    result_path, raw_path = Path(request["result_path"]), Path(request["raw_path"])
    result = {"schema_version": 1, "planner": METHOD, "status": "process_error",
              "requested_start": start, "requested_end": end, "coordinate_frame": "dataset",
              "planner_output_frame": "model", "source_row": request.get("source_row"),
              "source_index": request.get("source_index"), "final_trajectory": None,
              "final_trajectory_source": None, "final_trajectory_point_count": 0, "final_path_length_m": None,
              "planning_runtime_s": None, "optimizer_runtime_s": None, "initialization_runtime_s": None,
              "pipeline_runtime_s": None, "voxel_preparation_runtime_s": None, "times_astar": None,
              "astar_initialization_runtime_s": None, "initialization_smoothing_runtime_s": None,
              "optimization_requested": True, "optimization_attempted": False, "optimization_accepted": False,
              "endpoint_match": False, "planner_feasible": None, "effective_robot_radius": settings["robot_radius"],
              "planning_resolution": settings["planning_resolution"],
              "collision_check_resolution": settings["collision_check_resolution"],
              "endpoint_tolerance_m": settings["endpoint_tolerance_m"], "raw_output_json": None,
              "seed_path_json": None, "failure_phase": "initialization",
              "collision_query_timing": {"enabled": settings["log_collision_queries"]}}
    logger = DensityQueryLogger(synchronize) if settings["log_collision_queries"] else None
    observer = PlannerTiming(synchronize, result)
    started = time.perf_counter()
    pipeline_finished = None
    initialized = False
    try:
        planner = initialize_planner(settings, start, end)
        result["initialization_runtime_s"] = time.perf_counter() - started
        initialized = True
        raw = call_planner(planner, settings, result, observer, logger)
        pipeline_finished = time.perf_counter()
        result["failure_phase"] = "output_validation"
        normalized = normalize_output(raw, start, end, settings)
        # Preserve the exact baseline output; never replace it with recomputed states.
        write_json(raw_path, raw)
        result["raw_output_json"] = str(raw_path)
        result.update(normalized)
        result.pop("failure_phase")
    except Exception as error:
        result.update(status="planning_failed" if initialized else "process_error",
                      error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(result["traceback"], file=sys.stderr)
    finally:
        result["pipeline_runtime_s"] = (pipeline_finished or time.perf_counter()) - started
        if not initialized:
            result["initialization_runtime_s"] = result["pipeline_runtime_s"]
        try:
            if observer.seed_path is not None:
                seed = np.asarray(observer.seed_path, dtype=np.float64)
                if seed.ndim == 2 and seed.shape[1] == 3 and len(seed) and np.isfinite(seed).all():
                    seed_path = result_path.parent / "seed_path.json"
                    write_json(seed_path, {"model_path": seed.tolist(), "dataset_path": transform_points(
                        seed, settings["transform"]["source_transform"]).tolist()})
                    result["seed_path_json"] = str(seed_path)
            if logger is not None:
                result["collision_query_timing"] = logger.save(result_path.parent / "collision_queries.csv")
        except Exception as error:
            result.update(status="process_error", final_trajectory=None, final_trajectory_source=None,
                          final_trajectory_point_count=0, final_path_length_m=None,
                          endpoint_match=False, optimization_accepted=False,
                          error=f"artifact write failed: {type(error).__name__}: {error}",
                          traceback=traceback.format_exc())
        write_json(result_path, result)
    return int(result["status"] == "process_error")


def run_automation(args):
    return shared_benchmark.run_automation(args, sys.modules[__name__])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        parser = argparse.ArgumentParser(description="Internal isolated NeRFNav worker")
        parser.add_argument("--worker-request", type=Path, required=True)
        return run_worker(parser.parse_args(argv).worker_request)
    args = parse_args(argv)
    if not args.dry_run:
        import torch
        if not torch.cuda.is_available():
            print("NeRFNav requires CUDA; use --dry-run to inspect requests without a GPU", file=sys.stderr)
            return 1
    return run_automation(args)


if __name__ == "__main__":
    raise SystemExit(main())
