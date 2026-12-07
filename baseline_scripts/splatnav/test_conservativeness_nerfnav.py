#!/usr/bin/env python3
"""Evaluate the bundled NeRFNav A* occupancy against solid-mesh sphere GT.

All bounds, distances and radii are in NeRF model coordinates. A source-frame
mesh is transformed using the model's dataparser_transforms.json. This preserves
the current planner: it reads non_navigable_grid, NOT the radius-expanded
non_navigable array computed by PointCloudVoxel. No optimization cost is tested.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE = 'nerfnav_astar_voxel'
GRID_ATTRIBUTE = 'non_navigable_grid'
RADIUS_NOTE = ('PointCloudVoxel computes radius expansion in non_navigable, but '
               'native A* reads the unexpanded non_navigable_grid; preserved unchanged.')


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('value must be finite and positive')
    return value


def cutoff_value(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('density cutoff must be finite and nonnegative')
    return value


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('value must be a positive integer')
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path, help='trained NeRF config.yml (not a Gaussian checkpoint)')
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--mesh-frame', choices=('source', 'model'), default='source')
    parser.add_argument('--sphere-radius', type=positive_float, required=True, help='model-frame radius')
    parser.add_argument('--cutoff', type=cutoff_value, default=.3)
    parser.add_argument('--voxel-min', nargs=3, type=float, required=True)
    parser.add_argument('--voxel-max', nargs=3, type=float, required=True)
    parser.add_argument('--voxel-resolution', type=positive_int, required=True,
                        help='one cell count per axis, as in native NeRFNav')
    parser.add_argument('--grid-min', nargs=3, type=float)
    parser.add_argument('--grid-max', nargs=3, type=float)
    parser.add_argument('--grid-resolution', type=positive_float, required=True)
    parser.add_argument('--max-grid-points', type=int, default=2_000_000)
    parser.add_argument('--gt-backend', choices=('auto', 'open3d', 'trimesh'), default='auto')
    parser.add_argument('--mesh-chunk-size', type=positive_int, default=100_000)
    parser.add_argument('--output-prefix', type=Path, default=Path('conservativeness_nerfnav'))
    parser.add_argument('--summary-only', action='store_true', help='skip per-query NPZ')
    return parser


def validate_args(parser, cli):
    if cli.max_grid_points < 0:
        parser.error('--max-grid-points must be nonnegative')
    if (cli.grid_min is None) != (cli.grid_max is None):
        parser.error('--grid-min and --grid-max must be supplied together')
    if cli.grid_min is None:
        cli.grid_min, cli.grid_max = list(cli.voxel_min), list(cli.voxel_max)
    for label, lower, upper, strict in (
        ('voxel', cli.voxel_min, cli.voxel_max, True),
        ('query grid', cli.grid_min, cli.grid_max, False),
    ):
        span = np.asarray(upper) - lower
        if not np.isfinite([lower, upper, span]).all() or np.any(span <= 0 if strict else span < 0):
            parser.error(f'{label} bounds must be finite with valid extents')
    tolerance = 1e-7 * max(1., float(np.max(np.abs([cli.voxel_min, cli.voxel_max]))))
    if np.any(np.asarray(cli.grid_min) < np.asarray(cli.voxel_min) - tolerance) or np.any(np.asarray(cli.grid_max) > np.asarray(cli.voxel_max) + tolerance):
        parser.error('query grid must lie inside voxel bounds')
    counts = np.floor((np.asarray(cli.grid_max) - cli.grid_min) / cli.grid_resolution) + 1
    if not np.isfinite(counts).all() or (cli.max_grid_points and math.prod(int(n) for n in counts) > cli.max_grid_points):
        parser.error('query grid exceeds --max-grid-points')
    return cli


def parse_args(argv=None):
    parser = build_parser()
    return validate_args(parser, parser.parse_args(argv))


def build_occupancy(density_fn, lower, upper, resolution, radius, cutoff, device, voxel_type=None):
    """Reproduce a_star_init's centers and strict cutoff; use native voxelization."""
    import torch
    if voxel_type is None:
        from initialization.grid_utils import PointCloudVoxel
        voxel_type = PointCloudVoxel
    lower = torch.as_tensor(lower, dtype=torch.float32, device=device)
    upper = torch.as_tensor(upper, dtype=torch.float32, device=device)
    cells = (upper - lower) / resolution
    with torch.no_grad():
        axes = [torch.linspace(lower[i] + cells[i]/2, upper[i] - cells[i]/2,
                               resolution, device=device) for i in range(3)]
        centers = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).reshape(-1, 3)
        density = density_fn(centers).reshape(-1)
        if len(density) != len(centers) or not torch.isfinite(density).all():
            raise ValueError('NeRF must return one finite density per voxel center')
        occupied = centers[density > cutoff_value(cutoff)]
        voxel = voxel_type(occupied, lower, upper, resolution, radius, device)
    return voxel, int(len(occupied))


def query_occupancy(voxel, points):
    """Vectorized Voxel.get_indices with the same tensor dtype and device."""
    import torch
    centers = voxel.grid_centers
    query = torch.as_tensor(points, dtype=centers.dtype, device=centers.device)
    indices = torch.round((query - centers[0, 0, 0]) / voxel.cell_sizes).to(torch.int64)
    shape = torch.as_tensor(voxel.non_navigable_grid.shape, device=centers.device)
    indices = torch.minimum(torch.maximum(indices, torch.zeros_like(indices)), shape - 1)
    labels = voxel.non_navigable_grid[indices[:, 0], indices[:, 1], indices[:, 2]]
    return labels.detach().cpu().numpy().astype(bool), indices.detach().cpu().numpy()


def load_model(config_path):
    # The original wrapper selects CUDA when available and expects config.yml
    # in this directory. Keep both its coordinate and device conventions.
    if config_path.name != 'config.yml':
        raise ValueError('NeRFWrapper requires a model config named config.yml')
    from nerfnav.nerf.nerf import NeRFWrapper, device
    previous = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)  # Nerfstudio configs may contain repository-relative data paths.
        model = NeRFWrapper(str(config_path.parent), use_ns_coordinates=True)
    finally:
        os.chdir(previous)
    return model, device


def synchronize(device):
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)


def run_evaluation(cli):
    import test_conservativeness as shared
    config, mesh_path = cli.config.expanduser().resolve(), cli.mesh.expanduser().resolve()
    for path in (config, mesh_path):
        if not path.is_file():
            raise FileNotFoundError(f'input file not found: {path}')
    mesh = shared.load_ground_truth_mesh(mesh_path)
    transform = None
    if cli.mesh_frame == 'source':
        mesh, transform = shared.transform_mesh_to_model(mesh, config)
    topology = shared.validate_watertight_components(mesh)
    points, shape = shared.make_grid(cli.grid_min, cli.grid_max, cli.grid_resolution, cli.max_grid_points)
    backend = shared.resolve_gt_backend(cli.gt_backend)
    started = time.perf_counter()
    gt, distances = shared.mesh_sphere_collisions(mesh, points, cli.sphere_radius,
                                                 chunk_size=cli.mesh_chunk_size, backend=backend)
    gt_seconds = time.perf_counter() - started
    started = time.perf_counter()
    model, device = load_model(config)
    synchronize(device)
    model_seconds = time.perf_counter() - started
    started = time.perf_counter()
    voxel, density_occupied = build_occupancy(model.get_density, cli.voxel_min, cli.voxel_max,
        cli.voxel_resolution, cli.sphere_radius, cli.cutoff, device)
    synchronize(device)
    build_seconds = time.perf_counter() - started
    started = time.perf_counter()
    estimated, indices = query_occupancy(voxel, points)
    synchronize(device)
    query_seconds = time.perf_counter() - started
    metrics = shared.confusion_metrics(estimated, gt)
    fp, fn = shared.classification_error_masks(estimated, gt)
    fp_indices, fp_distances, fp_summary = shared.distance_report(fp, distances)
    positive_indices, positive_distances, positive_summary = shared.distance_report(estimated, distances)
    negative_indices, negative_distances, negative_summary = shared.distance_report(~estimated, distances)
    prefix = cli.output_prefix.expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plot = str(prefix) + '_estimated_collision_gt_surface_distance_violinplot.png'
    report = dict(schema_version=1, config=str(config), mesh_path=str(mesh_path),
        mesh_input_frame=cli.mesh_frame, dataparser_transform=transform,
        mesh_watertight=bool(mesh.is_watertight), mesh_component_count=topology['component_count'],
        device=str(device), estimated_collision_source=SOURCE, occupancy_attribute=GRID_ATTRIBUTE,
        radius_expansion_applied=False, native_radius_behavior=RADIUS_NOTE,
        decision_rule='density > cutoff; native PointCloudVoxel.non_navigable_grid lookup',
        voxel_query_mapping='nearest_center_round_clamp', cutoff=cli.cutoff,
        sphere_radius=cli.sphere_radius, voxel_min=cli.voxel_min, voxel_max=cli.voxel_max,
        voxel_resolution=[cli.voxel_resolution]*3, voxel_shape=list(voxel.non_navigable_grid.shape),
        voxel_cell_sizes=voxel.cell_sizes.detach().cpu().tolist(),
        density_occupied_count=density_occupied, voxel_occupied_count=int(voxel.non_navigable_grid.sum().item()),
        voxel_robot_kernel_shape=list(voxel.robot_mask.shape),
        voxel_robot_kernel_active_count=int(voxel.robot_mask.sum().item()),
        grid_min=cli.grid_min, grid_max=cli.grid_max, grid_resolution=cli.grid_resolution,
        grid_shape=list(shape), grid_points_sha256=hashlib.sha256(points.tobytes()).hexdigest(),
        gt_labels_sha256=hashlib.sha256(gt.tobytes()).hexdigest(), gt_backend=backend, metrics=metrics,
        false_positive_gt_surface_distance=fp_summary, estimated_positive_gt_surface_distance=positive_summary,
        estimated_negative_gt_surface_distance=negative_summary,
        timing_seconds=dict(ground_truth=gt_seconds, model_load=model_seconds, voxel_generation=build_seconds,
                            voxel_label_lookup=query_seconds, voxel_label_lookup_per_point=query_seconds/len(points)),
        estimated_collision_gt_surface_distance_violinplot=plot)
    shared.save_distance_violinplot(positive_distances, negative_distances, plot)
    if not cli.summary_only:
        np.savez_compressed(str(prefix) + '.npz', points=points, voxel_indices=indices,
            voxel_shape=np.asarray(report['voxel_shape']), voxel_cell_sizes=np.asarray(report['voxel_cell_sizes']),
            gt_collision=gt, estimated_collision=estimated, gt_surface_distance=distances.astype(np.float32),
            false_positive_indices=fp_indices, false_positive_points=points[fp_indices],
            false_positive_gt_surface_distance=fp_distances, false_negative_indices=np.flatnonzero(fn),
            estimated_positive_indices=positive_indices, estimated_positive_points=points[positive_indices],
            estimated_positive_gt_collision=gt[positive_indices], estimated_positive_gt_surface_distance=positive_distances,
            estimated_negative_indices=negative_indices, estimated_negative_gt_collision=gt[negative_indices],
            estimated_negative_gt_surface_distance=negative_distances)
    Path(str(prefix) + '.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(metrics, indent=2))
    print(f'[NeRFNav] {RADIUS_NOTE}')
    print(f'[OUTPUT] {prefix}.json; distance plot: {plot}')
    return report


def main(argv=None):
    cli = parse_args(argv)
    try:
        run_evaluation(cli)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
