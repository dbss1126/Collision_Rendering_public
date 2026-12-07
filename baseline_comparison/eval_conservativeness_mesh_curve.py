#!/usr/bin/env python3
"""Sweep mesh collision distance on a fixed conservativeness grid.

conda run -n 3dgs_un python baseline_comparison/eval_conservativeness_mesh_curve.py \
    cfg/planning/simbox.yaml --sphere-radius 0.1 --grid-resolution 0.2 \
    --thresholds 0 0.05 0.1 0.15 0.2 --output-prefix results/simbox_mesh_curve

Thresholds are center-to-surface distances in scene units, not alpha values.
GT always uses --sphere-radius; its value is the nominal estimated threshold.
Both meshes use surface-only semantics. This is an empirical grid evaluation,
not a formal safety guarantee. --mesh selects the collision mesh; --gt-mesh
selects ground truth, as in baseline_comparison/eval_conservativeness_mesh.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baseline_comparison.run_mesh_baseline import (  # noqa: E402
    resolve_collision_mesh_path,
    resolve_ground_truth_mesh_path,
)
from robot_collision import conservativeness_grid as grid_test  # noqa: E402
from robot_collision.conservativeness import (  # noqa: E402
    confusion_metrics,
    load_ground_truth_mesh,
)
from robot_collision.mesh_checker import MeshCollisionChecker  # noqa: E402
from robot_collision.swept_mesh_collision import BACKEND  # noqa: E402

CSV_FIELDS = [
    'threshold', 'is_nominal', 'true_positive', 'true_negative', 'false_positive',
    'false_negative', 'false_negative_rate', 'false_positive_rate', 'precision',
    'collision_recall', 'total', 'checker_resolution', 'evaluation_seconds',
    'evaluation_seconds_per_point',
]


positive_float = grid_test.positive_float


def threshold_value(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError('threshold must be finite and nonnegative (scene units)')
    return value


def threshold_schedule(radius, requested=None):
    radius = positive_float(radius)
    if requested is None:
        # Multiply after normalizing to avoid unnecessary overflow at 2 * radius.
        values = [radius * fraction for fraction in np.linspace(0., 2., 21)]
    else:
        values = list(requested)
    if not values:
        raise ValueError('at least one sweep threshold is required')
    values = sorted(threshold_value(value) for value in values)
    unique = [radius]
    for value in values:
        if not any(math.isclose(value, previous, rel_tol=1e-12, abs_tol=0.) for previous in unique):
            unique.append(value)
    return sorted(unique)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--sphere-radius', required=True, type=positive_float)
    parser.add_argument('--grid-resolution', required=True, type=positive_float)
    parser.add_argument('--mesh', '--collision-mesh', dest='collision_mesh', type=Path,
                        help='collision mesh override; default: model_path/mesh/latest/mesh_lv10_adaptive.ply')
    parser.add_argument('--gt-mesh', type=Path, help='GT override; default: configured mesh or dataset scene_mesh.ply')
    parser.add_argument('--grid-min', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--grid-max', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--gt-backend', choices=('auto', 'open3d', 'trimesh'), default='auto')
    parser.add_argument('--mesh-chunk-size', type=int, default=100_000)
    parser.add_argument('--max-grid-points', type=int, default=2_000_000, help='0 disables the cap')
    parser.add_argument('--progress-every', type=int, default=100, help='0 disables per-point progress')
    parser.add_argument('--thresholds', nargs='+', type=threshold_value,
                        help='distance thresholds in scene units; default: 21 samples from 0 to twice radius; always includes radius')
    parser.add_argument('--output-prefix', type=Path, default=Path('conservativeness_mesh_curve'))
    parser.add_argument('--show', action='store_true', help='also display the saved curve interactively')
    cli = parser.parse_args(argv)
    if (cli.grid_min is None) != (cli.grid_max is None):
        parser.error('--grid-min and --grid-max must be provided together')
    if cli.grid_min is not None:
        if not np.isfinite([cli.grid_min, cli.grid_max]).all():
            parser.error('grid bounds must be finite')
        if np.any(np.asarray(cli.grid_max) < np.asarray(cli.grid_min)):
            parser.error('grid maximum must be >= grid minimum')
    if cli.mesh_chunk_size <= 0:
        parser.error('--mesh-chunk-size must be positive')
    if cli.max_grid_points < 0 or cli.progress_every < 0:
        parser.error('--max-grid-points and --progress-every must be nonnegative')
    return cli


def evaluate_threshold(checker, points, labels, threshold, nominal, progress_every):
    started = time.perf_counter()
    estimated, _, _ = grid_test.evaluate_collision_checker(
        checker, points, threshold, checker_name='Mesh', progress_every=progress_every)
    elapsed = time.perf_counter() - started
    return dict(threshold=float(threshold), is_nominal=threshold == nominal,
                **confusion_metrics(estimated, labels),
                checker_resolution=float(checker.resolution), evaluation_seconds=elapsed,
                evaluation_seconds_per_point=elapsed / len(points))


def write_results(prefix, summary):
    """Save each completed row with atomic replacement of each report."""
    prefix = Path(prefix).expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = Path(str(prefix) + '.json'), Path(str(prefix) + '.csv')
    temporary = Path(str(json_path) + '.tmp')
    with temporary.open('w') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')
    temporary.replace(json_path)
    temporary = Path(str(csv_path) + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summary['results'])
    temporary.replace(csv_path)


def plot_curve(prefix, summary, show=False):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = summary['results']
    if not rows:
        raise ValueError('no completed thresholds to plot')
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        ax.plot([row['false_positive_rate'] for row in rows],
                [row['false_negative_rate'] for row in rows], '-o', color='#2563a6',
                markersize=3.5, linewidth=1.5, label='Mesh distance threshold', clip_on=False, zorder=3)
        for row in rows:
            if row['is_nominal']:
                ax.scatter(row['false_positive_rate'], row['false_negative_rate'], marker='*',
                           s=140, color='#d55e00', edgecolors='white', linewidths=.5, zorder=4,
                           clip_on=False, label=f"Nominal distance = {row['threshold']:.6g} (scene units)")
        ax.set(xlabel='False positive rate (FPR)', ylabel='False negative rate (FNR)',
               xlim=(0, 1), ylim=(0, 1), title='Mesh FNR–FPR trade-off')
        ax.grid(alpha=.25)
        ax.legend(loc='best', fontsize=8)
        fig.tight_layout()
        paths = {}
        try:
            for extension in ('png', 'pdf'):
                path = str(Path(prefix).expanduser().resolve()) + '.' + extension
                fig.savefig(path, dpi=300, bbox_inches='tight')
                paths[extension] = path
            if show:
                plt.show()
        finally:
            plt.close(fig)
    return paths


def run_sweep(cli):
    config_path = cli.config.expanduser().resolve()
    config = grid_test.load_mesh_test_config(config_path)
    with config_path.open() as stream:
        raw_config = yaml.safe_load(stream)
    thresholds = threshold_schedule(cli.sphere_radius, cli.thresholds)
    collision_path = resolve_collision_mesh_path(config, cli.collision_mesh)
    explicit_gt = cli.gt_mesh if cli.gt_mesh is not None else config.gt_mesh_path
    gt_path = resolve_ground_truth_mesh_path(config.model_path, explicit_gt)
    print(f'[MeshCurve] collision mesh={collision_path}\n[GT] mesh={gt_path}', flush=True)
    gt_mesh = load_ground_truth_mesh(str(gt_path))
    grid = grid_test.label_grid(gt_mesh, config, cli, dtype=np.float64, verbose=False)
    points, shape, labels = grid.points, grid.shape, grid.collision
    lower, upper, bounds_source, backend, gt_seconds = (
        grid.bounds_min, grid.bounds_max, grid.bounds_source, grid.backend, grid.seconds)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    if len(labels) != len(points):
        raise ValueError('ground-truth labels must match query points')
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        raise ValueError(f'FNR–FPR requires both GT classes; found {positives} colliding and {negatives} free queries. Adjust the fixed grid bounds/resolution.')
    points.setflags(write=False)
    labels.setflags(write=False)
    collision_mesh = load_ground_truth_mesh(str(collision_path))
    started = time.perf_counter()
    checker = MeshCollisionChecker(collision_mesh, cli.grid_resolution, cli.mesh_chunk_size)
    build_seconds = time.perf_counter() - started
    summary = dict(schema_version=1, status='running', config=str(config_path),
                   configuration=raw_config, effective_configuration=vars(config),
                   collision_mode='mesh', collision_backend=BACKEND,
                   collision_semantics='surfaces_only', swept_parameter='center_to_mesh_distance',
                   threshold_units='scene_units', nominal_threshold=cli.sphere_radius, thresholds=thresholds,
                   collision_mesh_path=str(collision_path), mesh_path=str(gt_path), gt_mesh_path=str(gt_path),
                   collision_mesh_vertices=len(collision_mesh.vertices), collision_mesh_faces=len(collision_mesh.faces),
                   gt_mesh_vertices=len(gt_mesh.vertices), gt_mesh_faces=len(gt_mesh.faces), gt_backend=backend,
                   sphere_radius=cli.sphere_radius, grid_resolution=cli.grid_resolution,
                   checker_resolution=float(checker.resolution), grid_min=np.asarray(lower).tolist(),
                   grid_max=np.asarray(upper).tolist(), grid_shape=list(shape), grid_bounds_source=bounds_source,
                   mesh_chunk_size=cli.mesh_chunk_size, query_count=len(points),
                   gt_collision_count=positives, gt_free_count=negatives,
                   ground_truth_seconds=gt_seconds, build_seconds=build_seconds,
                   evaluation_scope='fixed_sampled_grid',
                   rate_definitions={'FNR': 'FN/(TP+FN)', 'FPR': 'FP/(TN+FP)'},
                   decision_rule='surface_distance <= threshold + max(1e-9, 1e-7 * threshold)',
                   ground_truth_rule='surface_distance <= sphere_radius + max(1e-9, 1e-7 * sphere_radius)',
                   results=[], figures={})
    print(f'[GT] fixed grid: {len(points):,} queries, colliding={positives:,}, free={negatives:,}', flush=True)
    print(f'[MeshCurve] backend={BACKEND}, thresholds={len(thresholds)}, index_time={build_seconds:.3f}s', flush=True)
    write_results(cli.output_prefix, summary)
    started = time.perf_counter()
    try:
        for threshold in thresholds:
            row = evaluate_threshold(checker, points, labels, threshold, cli.sphere_radius, cli.progress_every)
            summary['results'].append(row)
            summary['sweep_seconds'] = time.perf_counter() - started
            write_results(cli.output_prefix, summary)
            print(f"[MeshCurve] threshold={threshold:.8g} TP={row['true_positive']} TN={row['true_negative']} "
                  f"FP={row['false_positive']} FN={row['false_negative']} "
                  f"FPR={row['false_positive_rate']:.6f} FNR={row['false_negative_rate']:.6f} "
                  f"time={row['evaluation_seconds']:.4f}s" + (' [nominal]' if row['is_nominal'] else ''), flush=True)
        summary['figures'] = plot_curve(cli.output_prefix, summary, show=cli.show)
        summary['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        summary['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        summary['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        summary['sweep_seconds'] = time.perf_counter() - started
        write_results(cli.output_prefix, summary)
    print(f'[OUTPUT] {cli.output_prefix}.csv, .json, .png, .pdf', flush=True)
    return summary


def main(argv=None):
    cli = parse_args(argv)
    try:
        run_sweep(cli)
    except KeyboardInterrupt:
        print('[MeshCurve] Interrupted; completed threshold rows have been saved.')
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
