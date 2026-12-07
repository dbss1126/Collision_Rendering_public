"""FNR–FPR curves of a collision checker over a swept alpha threshold.

Shared by eval_conservativeness_curve.py (spherical rendering) and
baseline_comparison/eval_conservativeness_octomap_curve.py (OctoMap baseline). Every threshold uses
the same query grid and ground-truth labels, and a freshly built checker.
"""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import dataclass
import gc
from typing import Callable
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import yaml

from robot_collision import conservativeness_grid as grid_test
from robot_collision.conservativeness import confusion_metrics, load_ground_truth_mesh

DEFAULT_THRESHOLDS = np.linspace(0., 1., 50)
CSV_FIELDS = [
    'threshold', 'is_nominal', 'true_positive', 'true_negative', 'false_positive',
    'false_negative', 'false_negative_rate', 'false_positive_rate', 'precision',
    'collision_recall', 'total', 'checker_resolution', 'voxel_count',
    'build_seconds', 'evaluation_seconds', 'evaluation_seconds_per_point',
]


@dataclass(frozen=True)
class SweptChecker:
    """A collision checker and the planning-config attribute its threshold sets."""
    collision_mode: str
    label: str              # plot legend
    swept_parameter: str    # YAML key of the swept threshold
    config_attribute: str   # load_planning_config() attribute of that key
    decision_rule: str
    build: Callable         # (config, sphere_radius) -> (checker, centers, sizes)
    prepare_config: Callable | None = None  # validates or adjusts the loaded config

    def nominal_threshold(self, config) -> float:
        return threshold_value(getattr(config, self.config_attribute))


positive_float = grid_test.positive_float


def threshold_value(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('threshold must be finite and in [0, 1]')
    return value


def threshold_schedule(nominal, requested=None):
    """Sorted thresholds including the exact nominal value, without aliases."""
    nominal = threshold_value(nominal)
    values = list(DEFAULT_THRESHOLDS if requested is None else requested)
    if not values:
        raise ValueError('at least one sweep threshold is required')
    unique = [nominal]
    for value in sorted(threshold_value(value) for value in values):
        if not any(math.isclose(value, previous, rel_tol=1e-12, abs_tol=0.) for previous in unique):
            unique.append(value)
    return sorted(unique)


def parse_args(description, argv=None):
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--sphere-radius', required=True, type=positive_float)
    parser.add_argument('--grid-resolution', required=True, type=positive_float)
    parser.add_argument('--grid-min', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--grid-max', nargs=3, type=float, metavar=('X', 'Y', 'Z'))
    parser.add_argument('--mesh', type=Path, help='GT mesh override; default is dataset scene_mesh.ply')
    parser.add_argument('--gt-backend', choices=('auto', 'open3d', 'trimesh'), default='auto')
    parser.add_argument('--mesh-chunk-size', type=int, default=100_000)
    parser.add_argument('--max-grid-points', type=int, default=2_000_000, help='0 disables the cap')
    parser.add_argument('--progress-every', type=int, default=100, help='0 disables per-point progress')
    parser.add_argument('--thresholds', nargs='+', type=threshold_value,
                        help='default: 50 evenly spaced values in [0, 1]; the YAML '
                             'nominal threshold is always included')
    parser.add_argument('--output-prefix', type=Path, default=Path('conservativeness_curve'))
    parser.add_argument('--show', action='store_true', help='also display the saved curve interactively')
    cli = parser.parse_args(argv)
    if (cli.grid_min is None) != (cli.grid_max is None):
        parser.error('--grid-min and --grid-max must be provided together')
    if cli.grid_min is not None and not np.isfinite([cli.grid_min, cli.grid_max]).all():
        parser.error('grid bounds must be finite')
    if cli.mesh_chunk_size <= 0:
        parser.error('--mesh-chunk-size must be positive')
    if cli.max_grid_points < 0 or cli.progress_every < 0:
        parser.error('--max-grid-points and --progress-every must be nonnegative')
    return cli


def read_config(path):
    with Path(path).open() as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError('configuration must be a YAML mapping')
    if not isinstance(raw.get('collision') or {}, dict):
        raise ValueError('collision must be a YAML mapping')
    return raw


def evaluate_threshold(checker_type: SweptChecker, config, points,
                       gt_collision, threshold, radius, progress_every):
    """Use a fresh original checker; never rethreshold saved alpha arrays."""
    args = copy.deepcopy(config)
    setattr(args, checker_type.config_attribute, threshold)
    started = time.perf_counter()
    checker, centers, sizes = checker_type.build(args, radius)
    build_seconds = time.perf_counter() - started
    try:
        started = time.perf_counter()
        estimated, _, _ = grid_test.evaluate_collision_checker(
            checker, points, radius, checker_name=checker_type.collision_mode,
            progress_every=progress_every)
        evaluation_seconds = time.perf_counter() - started
        metrics = confusion_metrics(estimated, gt_collision)
        return dict(threshold=float(threshold),
                    is_nominal=threshold == checker_type.nominal_threshold(config),
                    **metrics, checker_resolution=float(checker.resolution),
                    voxel_count=len(centers), build_seconds=build_seconds,
                    evaluation_seconds=evaluation_seconds,
                    evaluation_seconds_per_point=evaluation_seconds / len(points))
    finally:
        # Avoid retaining previous models, native trees, or per-query arrays
        # while the next original builder loads its fresh checker.
        del checker, centers, sizes
        gc.collect()


def write_results(prefix, summary):
    """Atomically replace each report after every completed threshold."""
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


def plot_curve(prefix, summary, label, show=False):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    matplotlib.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
    import matplotlib.pyplot as plt

    rows = summary['results']
    if not rows:
        raise ValueError('no completed thresholds to plot')
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([row['false_positive_rate'] for row in rows],
            [row['false_negative_rate'] for row in rows],
            '-o', color='#2563a6', markersize=3.5, linewidth=1.5, label=label, clip_on=False, zorder=3)
    for row in rows:
        if row['is_nominal']:
            ax.scatter(row['false_positive_rate'], row['false_negative_rate'], marker='*',
                       s=140, color='#d55e00', edgecolors='white', linewidths=.5, zorder=4, clip_on=False,
                       label=f"Nominal threshold = {row['threshold']:.6g}")
    ax.set(xlabel='False positive rate (FPR)', ylabel='False negative rate (FNR)',
           xlim=(0, 1), ylim=(0, 1), title='FNR–FPR trade-off')
    ax.grid(alpha=.25)
    ax.legend(loc='best', fontsize=9)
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


def run_sweep(cli, checker_type: SweptChecker):
    config_path = cli.config.expanduser().resolve()
    raw_config = read_config(config_path)
    requested_mesh = None if cli.mesh is None else str(cli.mesh.expanduser().resolve())
    config, mesh_path = grid_test.load_voxel_test_config(config_path, requested_mesh)
    if checker_type.prepare_config is not None:
        checker_type.prepare_config(config)
    nominal = checker_type.nominal_threshold(config)
    thresholds = threshold_schedule(nominal, cli.thresholds)
    mesh = load_ground_truth_mesh(mesh_path)
    grid = grid_test.label_grid(mesh, config, cli, verbose=False)
    points, shape, labels = grid.points, grid.shape, grid.collision
    lower, upper, bounds_source, backend, gt_seconds = (
        grid.bounds_min, grid.bounds_max, grid.bounds_source, grid.backend, grid.seconds)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if len(labels) != len(points):
        raise ValueError('ground-truth labels must match query points')
    if not positives or not negatives:
        raise ValueError(f'FNR–FPR requires both GT classes; found {positives} colliding and {negatives} free queries. Adjust the fixed grid bounds/resolution.')
    points.setflags(write=False)
    labels.setflags(write=False)
    summary = dict(schema_version=1, status='running', config=str(config_path),
                   configuration=raw_config, effective_configuration=vars(config),
                   collision_mode=checker_type.collision_mode,
                   swept_parameter=checker_type.swept_parameter,
                   nominal_threshold=nominal, thresholds=thresholds, mesh_path=str(mesh_path), gt_backend=backend,
                   sphere_radius=cli.sphere_radius, grid_resolution=cli.grid_resolution,
                   grid_min=np.asarray(lower).tolist(), grid_max=np.asarray(upper).tolist(),
                   grid_shape=list(shape), grid_bounds_source=bounds_source, query_count=len(points),
                   gt_collision_count=positives, gt_free_count=negatives, ground_truth_seconds=gt_seconds,
                   evaluation_scope='fixed_sampled_grid',
                   rate_definitions={'FNR': 'FN/(TP+FN)', 'FPR': 'FP/(TN+FP)'},
                   decision_rule=checker_type.decision_rule,
                   results=[], figures={})
    print(f"[Curve] mode={checker_type.collision_mode}, parameter={summary['swept_parameter']}, "
          f"thresholds={len(thresholds)}", flush=True)
    print(f'[GT] fixed grid: {len(points):,} queries, colliding={positives:,}, free={negatives:,}', flush=True)
    write_results(cli.output_prefix, summary)
    started = time.perf_counter()
    try:
        for threshold in thresholds:
            print(f'[Curve] Evaluating threshold={threshold:.8g}', flush=True)
            row = evaluate_threshold(checker_type, config, points, labels, threshold,
                                     cli.sphere_radius, cli.progress_every)
            summary['results'].append(row)
            summary['sweep_seconds'] = time.perf_counter() - started
            write_results(cli.output_prefix, summary)
            print(f"[Curve] threshold={threshold:.8g} TP={row['true_positive']} TN={row['true_negative']} "
                  f"FP={row['false_positive']} FN={row['false_negative']} "
                  f"FPR={row['false_positive_rate']:.6f} FNR={row['false_negative_rate']:.6f} "
                  f"voxels={row['voxel_count']:,} resolution={row['checker_resolution']:.6g}" +
                  (' [nominal]' if row['is_nominal'] else ''), flush=True)
        summary['figures'] = plot_curve(cli.output_prefix, summary, checker_type.label, show=cli.show)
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


def main(description, checker_type: SweptChecker, argv=None):
    cli = parse_args(description, argv)
    try:
        run_sweep(cli, checker_type)
    except KeyboardInterrupt:
        print('[Curve] Interrupted; completed threshold rows have been saved.')
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0
