#!/usr/bin/env python3
"""CPU mesh planning with the native YAML-selected planner and optimizer.

Launched by baseline_comparison/run_antipodal_mesh.py for every replayed pair;
can also be run alone:
python baseline_comparison/helpers/mesh_test.py cfg/planning/stonehenge.yaml --mesh /path/to/planning_mesh.ply
All coordinates and dimensions are in dataset meters. No SVRaster model is loaded.
"""
import argparse
from pathlib import Path
import sys
import time
import traceback

import numpy as np

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from robot_collision.planning_config import load_planning_config


def load_mesh_config(path):
    config = load_planning_config(path, require_model=False)
    for name in ('robot_radius', 'step', 'timeout'):
        value = getattr(config, name)
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(f'planning.{name} must be explicitly finite and positive')
    bounds = np.asarray([config.crop_min, config.crop_max], dtype=np.float64)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError('voxel.crop_min/crop_max must be finite ordered XYZ bounds')
    return config


def finite_path(value):
    from robot_collision.swept_mesh_collision import validate_path
    return validate_path(value)


def run_pipeline(config, mesh_path, waypoints=None, *, result=None):
    from path_planning.planners import plan_path
    from path_planning.run_result import json_compatible
    from path_planning.settings import OptimizerSettings
    from path_planning.trajectory_optimizer import optimize_trajectory
    from robot_collision.conservativeness import load_ground_truth_mesh
    from robot_collision.mesh_checker import MeshCollisionChecker

    points = finite_path(config.waypoints if waypoints is None else waypoints)
    radius = config.robot_radius
    if result is None:
        result = {}
    result.update(schema_version=1, method='mesh', status='planning_failed', coordinate_frame='dataset',
                  planner=config.planner, requested_waypoints=points.tolist(),
                  planning_runtime_s=None, optimizer_runtime_s=None, mesh_loading_runtime_s=None,
                  mesh_index_runtime_s=None, optimization_requested=config.optimize_trajectory,
                  optimization_attempted=False, optimization_accepted=False, optimizer_statistics=None,
                  final_trajectory=None, final_trajectory_source=None, final_trajectory_point_count=0,
                  final_path_length_m=None, initial_trajectory=None, effective_robot_radius=radius,
                  planning_resolution=config.step, resolution_source='planning.step',
                  collision_check_resolution=config.collision_check_resolution,
                  collision_mode='mesh', collision_backend='numpy_float64_rtree',
                  planning_mesh=str(Path(mesh_path).resolve()),
                  bounds=[config.crop_min, config.crop_max], effective_config=vars(config))
    if np.any(points < config.crop_min) or np.any(points > config.crop_max):
        result['failure_reason'] = 'requested waypoint lies outside YAML crop bounds'
        return result
    started = time.perf_counter()
    try:
        mesh = load_ground_truth_mesh(str(mesh_path))
    finally:
        result['mesh_loading_runtime_s'] = time.perf_counter() - started
    started = time.perf_counter()
    try:
        checker = MeshCollisionChecker(mesh, config.step, config.conservativeness_mesh_chunk_size)
    finally:
        result['mesh_index_runtime_s'] = time.perf_counter() - started

    path, fixed = [], [0]
    started = time.perf_counter()
    try:
        for index, (a, b) in enumerate(zip(points[:-1], points[1:])):
            segment = plan_path(checker, a, b, np.array(config.crop_min), np.array(config.crop_max),
                                planner=config.planner, timeout=config.timeout, step=config.step,
                                robot_radius=radius, collision_check_resolution=config.collision_check_resolution,
                                goal_bias=config.goal_bias)
            if segment is None:
                result['failure_reason'] = f'no path found for segment {index + 1}'
                return result
            segment = finite_path(segment)
            path.extend(segment[1:] if path else segment)
            fixed.append(len(path) - 1)
        initial = finite_path(path)
        if (np.any(initial < config.crop_min) or np.any(initial > config.crop_max)
                or not checker.path_free(initial, margin=radius)):
            result['failure_reason'] = 'planner path failed mesh/bounds validation'
            return result
    finally:
        result['planning_runtime_s'] = time.perf_counter() - started
    result['initial_trajectory'] = initial.tolist()
    if config.optimize_trajectory:
        result['optimization_attempted'] = True
        started = time.perf_counter()
        try:
            candidate, stats = optimize_trajectory(
                [p.copy() for p in initial], checker, radius, config.step,
                OptimizerSettings(
                    iters=config.traj_opt_iters, step_size=config.traj_opt_step_size,
                    collision_samples=config.traj_opt_collision_samples,
                    collision_opt_radius=config.traj_opt_collision_opt_radius,
                    smoothness_weight=config.traj_opt_smoothness_weight,
                    path_length_weight=config.traj_opt_path_length_weight,
                    collision_weight=config.traj_opt_collision_weight,
                    alpha_aggregation=config.traj_opt_alpha_aggregation,
                    alpha_top_n=config.traj_opt_alpha_top_n),
                fixed_indices=fixed)
            candidate = finite_path(candidate)
            result['optimizer_statistics'] = json_compatible(stats)
            if stats['success']:
                if np.any(candidate < config.crop_min) or np.any(candidate > config.crop_max):
                    result['optimizer_rejection_reason'] = 'candidate outside YAML crop bounds'
                elif not checker.path_free(candidate, margin=radius):
                    raise ValueError('optimizer accepted a colliding mesh trajectory')
                else:
                    path = candidate
                    result['optimization_accepted'] = True
        finally:
            result['optimizer_runtime_s'] = time.perf_counter() - started
    final = finite_path(path)
    result.update(status='success', final_trajectory=final.tolist(),
                  final_trajectory_source='optimized' if result['optimization_accepted'] else 'planner',
                  final_trajectory_point_count=len(final),
                  final_path_length_m=float(np.linalg.norm(np.diff(final, axis=0), axis=1).sum()))
    return result


def build_cli_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--waypoint', '--waypoints', dest='waypoint_overrides', action='append', nargs=3, type=float)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-visualize', action='store_true')
    parser.add_argument('--visualize-on-failure', action='store_true')
    parser.add_argument('--no-path-mesh-export', action='store_true')
    parser.add_argument('--run-result-json', type=Path)
    return parser


def main(argv=None):
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    try:
        config = load_mesh_config(args.config)
        if args.seed < 0:
            raise ValueError('seed must be nonnegative')
        waypoints = finite_path(config.waypoints if args.waypoint_overrides is None else args.waypoint_overrides)
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
    import torch
    from path_planning.run_result import write_run_result_json
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed)
    result = {}
    try:
        run_pipeline(config, args.mesh.expanduser().resolve(), waypoints, result=result)
    except Exception as error:
        result.update(status='process_error', method='mesh', final_trajectory=None,
                      error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        print(result['traceback'])
    if args.run_result_json:
        write_run_result_json(args.run_result_json, result)
    show = (not args.no_visualize and result['status']=='success') or (args.visualize_on_failure and result['status']!='success')
    if show or (not args.no_path_mesh_export and result['status']=='success'):
        from baseline_comparison.helpers.mesh_benchmark import visualize
        from robot_collision.conservativeness import load_ground_truth_mesh
        output = Path(config.path_mesh_output or Path(config.config_path).parent/'final_path_mesh.ply')
        if not output.is_absolute():
            output = Path(config.config_path).parent/output
        record = dict(index=0, status=result['status'], result=result, start=waypoints[0].tolist(), end=waypoints[-1].tolist(),
                      run_result_json=str(output.parent/'result.json'), path_mesh_destination=str(output))
        visualize(record, None, config.robot_radius, not args.no_path_mesh_export, show,
                  planning_mesh=load_ground_truth_mesh(str(args.mesh)))
    return int(result['status']!='success')


if __name__ == '__main__':
    raise SystemExit(main())
