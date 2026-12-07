#!/usr/bin/env python3
"""Sweep Gaussian extent for SplatNav's initial A* occupancy conservativeness.

Each point invokes test_conservativeness.py in the current Python environment,
reloading the model and rebuilding native GSplatVoxel occupancy. Gaussian axes
are multiplied by k and covariance by k**2; robot radius and GT remain fixed.
This evaluates the voxel approximation used for A*, not safe-corridor geometry.
The sampled-grid FNR–FPR trade-off is empirical, not a formal safety guarantee.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_FIELDS = [
    'threshold', 'gaussian_extent', 'is_nominal', 'status', 'true_positive',
    'true_negative', 'false_positive', 'false_negative', 'false_negative_rate',
    'false_positive_rate', 'precision', 'collision_recall', 'total',
    'gaussian_count', 'occupied_cell_count', 'cell_size_x', 'cell_size_y',
    'cell_size_z', 'model_load_seconds', 'extent_seconds', 'build_seconds',
    'ground_truth_seconds', 'evaluation_seconds', 'evaluation_seconds_per_point',
    'evaluator_process_seconds',
]


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('value must be finite and positive')
    return value


def threshold_schedule(nominal=1., requested=None):
    nominal = positive_float(nominal)
    # values = list(np.linspace(.1, 3., 21) if requested is None else requested)
    values = [*np.linspace(0.001,1,50)]
    if not values:
        raise ValueError('at least one extent is required')
    unique = [nominal]
    for value in sorted(positive_float(value) for value in values):
        if not any(math.isclose(value, previous, rel_tol=1e-12, abs_tol=0.) for previous in unique):
            unique.append(value)
    return sorted(unique)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--mesh-frame', choices=('source', 'model'), default='source')
    parser.add_argument('--sphere-radius', type=positive_float, required=True)
    parser.add_argument('--voxel-min', nargs=3, type=float, required=True)
    parser.add_argument('--voxel-max', nargs=3, type=float, required=True)
    parser.add_argument('--voxel-resolution', nargs='+', type=int, required=True)
    parser.add_argument('--grid-min', nargs=3, type=float)
    parser.add_argument('--grid-max', nargs=3, type=float)
    parser.add_argument('--grid-resolution', type=positive_float, required=True)
    parser.add_argument('--gt-backend', choices=('auto', 'open3d', 'trimesh'), default='auto')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--mesh-chunk-size', type=int, default=100_000)
    parser.add_argument('--max-grid-points', type=int, default=2_000_000)
    parser.add_argument('--gaussian-extent', type=positive_float, default=1., help='nominal axis multiplier, always included (default: 1)')
    parser.add_argument('--thresholds', nargs='+', type=positive_float, help='extent multipliers; overrides 21 linear samples from 0.1 to 3; nominal extent is always included')
    parser.add_argument('--output-prefix', type=Path, default=Path('conservativeness_curve'))
    parser.add_argument('--show', action='store_true', help='display the final curve; headless by default')
    cli = parser.parse_args(argv)
    if len(cli.voxel_resolution) not in (1, 3) or any(n <= 0 for n in cli.voxel_resolution):
        parser.error('--voxel-resolution requires one or three positive cell counts')
    if cli.mesh_chunk_size <= 0 or cli.max_grid_points < 0:
        parser.error('--mesh-chunk-size must be positive and --max-grid-points nonnegative')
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
            parser.error(f'{label} bounds must be finite with {"positive" if strict else "nonnegative"} extent')
    tolerance = 1e-7 * max(1., float(np.max(np.abs([cli.voxel_min, cli.voxel_max]))))
    if np.any(np.asarray(cli.grid_min) < np.asarray(cli.voxel_min) - tolerance) or np.any(np.asarray(cli.grid_max) > np.asarray(cli.voxel_max) + tolerance):
        parser.error('query grid must lie inside voxel bounds')
    counts = np.floor((np.asarray(cli.grid_max) - cli.grid_min) / cli.grid_resolution) + 1
    if not np.isfinite(counts).all() or (cli.max_grid_points and math.prod(int(n) for n in counts) > cli.max_grid_points):
        parser.error('query grid exceeds --max-grid-points')
    return cli


def evaluator_command(cli, extent, output_prefix):
    return [sys.executable, str(PROJECT_ROOT / 'test_conservativeness.py'),
            str(cli.config.expanduser().resolve()), '--mesh', str(cli.mesh.expanduser().resolve()),
            '--mesh-frame', cli.mesh_frame, '--sphere-radius', str(cli.sphere_radius),
            '--gaussian-extent', str(extent),
            '--voxel-min', *map(str, cli.voxel_min), '--voxel-max', *map(str, cli.voxel_max),
            '--voxel-resolution', *map(str, cli.voxel_resolution),
            '--grid-min', *map(str, cli.grid_min), '--grid-max', *map(str, cli.grid_max),
            '--grid-resolution', str(cli.grid_resolution), '--gt-backend', cli.gt_backend,
            '--device', cli.device, '--mesh-chunk-size', str(cli.mesh_chunk_size),
            '--max-grid-points', str(cli.max_grid_points), '--output-prefix', str(output_prefix),
            '--summary-only']


def run_evaluator(command, log_path):
    """Use the parent's environment and clean up an interrupted child."""
    with Path(log_path).open('w') as log:
        process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = process.wait()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if code:
            raise RuntimeError(f'evaluator CLI exited with code {code}; see {log_path}')


def validate_report(cli, report, extent, reference):
    expected = dict(config=str(cli.config.expanduser().resolve()), mesh_path=str(cli.mesh.expanduser().resolve()),
                    mesh_input_frame=cli.mesh_frame, sphere_radius=cli.sphere_radius,
                    gaussian_extent=extent, gaussian_opacity_filter=None,
                    voxel_min=cli.voxel_min, voxel_max=cli.voxel_max,
                    voxel_resolution=cli.voxel_resolution * 3 if len(cli.voxel_resolution) == 1 else cli.voxel_resolution,
                    grid_min=cli.grid_min, grid_max=cli.grid_max, grid_resolution=cli.grid_resolution,
                    estimated_collision_source='gsplat_voxel', voxel_query_mapping='nearest_center_round_clamp')
    for key, value in expected.items():
        if key not in report or report[key] != value:
            raise ValueError(f'evaluator reported inconsistent {key}')
    if cli.gt_backend != 'auto' and report['gt_backend'] != cli.gt_backend:
        raise ValueError('evaluator reported inconsistent GT backend')
    if cli.device != 'auto' and report['device'] != cli.device:
        raise ValueError('evaluator reported inconsistent device')
    metrics = report['metrics']
    counts = [metrics[k] for k in ('true_positive', 'true_negative', 'false_positive', 'false_negative')]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('confusion counts must be nonnegative integers')
    tp, tn, fp, fn = counts
    total, positives, negatives = sum(counts), tp + fn, tn + fp
    shape = (np.floor((np.asarray(cli.grid_max) - cli.grid_min) / cli.grid_resolution).astype(np.int64) + 1).tolist()
    if report['grid_shape'] != shape or total != math.prod(shape) or metrics['total'] != total:
        raise ValueError('inconsistent evaluator grid/query counts')
    if not positives or not negatives:
        raise ValueError('FNR–FPR requires both GT classes')
    rates = dict(false_negative_rate=fn/positives, false_positive_rate=fp/negatives,
                 precision=tp/(tp+fp) if tp+fp else 0., collision_recall=tp/positives)
    for key, value in rates.items():
        if not math.isfinite(metrics[key]) or not math.isclose(metrics[key], value, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f'invalid evaluator metric: {key}')
    for key in ('grid_points_sha256', 'gt_labels_sha256'):
        value = report[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'invalid evaluator fingerprint: {key}')
    if report['voxel_shape'] != expected['voxel_resolution']:
        raise ValueError('inconsistent voxel shape')
    if type(report['gaussian_count']) is not int or report['gaussian_count'] < 0:
        raise ValueError('invalid Gaussian count')
    occupied = report['voxel_occupied_count']
    if type(occupied) is not int or not 0 <= occupied <= math.prod(report['voxel_shape']):
        raise ValueError('invalid occupied voxel count')
    sizes = np.asarray(report['voxel_cell_sizes'])
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError('invalid voxel cell sizes')
    if not np.allclose(sizes, (np.asarray(cli.voxel_max) - cli.voxel_min) / expected['voxel_resolution'], rtol=1e-5, atol=1e-8):
        raise ValueError('inconsistent voxel cell sizes')
    for key in ('ground_truth', 'model_load', 'gaussian_extent', 'voxel_generation', 'voxel_label_lookup', 'voxel_label_lookup_per_point'):
        value = report['timing_seconds'][key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid evaluator timing: {key}')
    signature = {key: report[key] for key in (
        'grid_shape', 'grid_points_sha256', 'gt_labels_sha256', 'dataparser_transform',
        'gaussian_count', 'voxel_cell_sizes', 'voxel_robot_kernel_shape',
        'voxel_robot_kernel_active_count', 'gt_backend', 'device')}
    signature.update(query_count=total, gt_collision_count=positives, gt_free_count=negatives)
    if reference is not None and signature != reference:
        raise ValueError('grid, GT labels, model count, or fixed checker settings changed between extents')
    return signature


def write_results(prefix, summary):
    for extension in ('json', 'csv'):
        path = Path(str(prefix) + '.' + extension)
        temporary = Path(str(path) + '.tmp')
        with temporary.open('w', newline='') as stream:
            if extension == 'json':
                json.dump(summary, stream, indent=2, allow_nan=False)
                stream.write('\n')
            else:
                writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(summary['results'])
        temporary.replace(path)


def plot_curve(prefix, summary, show=False):
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [r for r in summary['results'] if r['status'] == 'complete']
    if not rows:
        raise ValueError('no completed extents to plot')
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        try:
            ax.plot([r['false_positive_rate'] for r in rows], [r['false_negative_rate'] for r in rows],
                    '-o', markersize=3.5, label='SplatNav A* occupancy (Gaussian extent)', clip_on=False)
            for row in rows:
                if row['is_nominal']:
                    ax.scatter(row['false_positive_rate'], row['false_negative_rate'], marker='*', s=140,
                               color='#d55e00', zorder=4, clip_on=False,
                               label=f"Nominal extent = {row['gaussian_extent']:.6g}×")
            ax.set(xlabel='False positive rate (FPR)', ylabel='False negative rate (FNR)',
                   xlim=(0, 1), ylim=(0, 1), title='SplatNav FNR–FPR trade-off')
            ax.grid(alpha=.25)
            ax.legend(loc='best', fontsize=8)
            fig.tight_layout()
            paths = {}
            for extension in ('png', 'pdf'):
                path = str(prefix) + '.' + extension
                fig.savefig(path, dpi=300, bbox_inches='tight')
                paths[extension] = path
            if show:
                plt.show()
            return paths
        finally:
            plt.close(fig)


def run_sweep(cli):
    prefix = cli.output_prefix.expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    runs_directory = Path(str(prefix) + '_runs')
    runs_directory.mkdir(exist_ok=True)
    for path in (cli.config.expanduser(), cli.mesh.expanduser()):
        if not path.is_file():
            raise FileNotFoundError(f'input file not found: {path}')
    summary = dict(schema_version=1, status='running', collision_mode='splatnav_astar_voxel',
                   swept_parameter='gaussian_extent', nominal_threshold=cli.gaussian_extent,
                   thresholds=threshold_schedule(cli.gaussian_extent, cli.thresholds),
                   configuration={k: str(v.expanduser().resolve()) if isinstance(v, Path) else v for k, v in vars(cli).items()},
                   config_sha256=hashlib.sha256(cli.config.expanduser().read_bytes()).hexdigest(),
                   mesh_path=str(cli.mesh.expanduser().resolve()),
                   evaluation_method='test_conservativeness.py CLI; fresh model and GSplatVoxel per extent',
                   evaluation_scope='empirical fixed sampled grid; initial A* occupancy, not safe corridors',
                   extent_rule='scales = k * native_scales; covariance = k^2 * native_covariance; robot radius fixed',
                   rate_definitions={'FNR': 'FN/(TP+FN)', 'FPR': 'FP/(TN+FP)'},
                   runs_directory=str(runs_directory), results=[], figures={})
    write_results(prefix, summary)
    started = time.perf_counter()
    active_row = None
    reference = None
    try:
        for index, extent in enumerate(summary['thresholds']):
            directory = Path(tempfile.mkdtemp(prefix=f'extent_{index:04d}_', dir=runs_directory))
            active_row = {key: None for key in CSV_FIELDS}
            active_row.update(threshold=extent, gaussian_extent=extent,
                              is_nominal=extent == cli.gaussian_extent, status='running', run_directory=str(directory))
            summary['results'].append(active_row)
            output_prefix = directory / 'evaluation'
            command = evaluator_command(cli, extent, output_prefix)
            command_path, log_path = directory / 'command.json', directory / 'evaluator.log'
            command_path.write_text(json.dumps(dict(argv=command, cwd=str(PROJECT_ROOT)), indent=2) + '\n')
            active_row.update(evaluator_command_path=str(command_path), evaluator_log_path=str(log_path),
                              evaluator_report_path=str(output_prefix) + '.json')
            write_results(prefix, summary)
            print(f'[SplatNavCurve] extent={extent:.8g}; log={log_path}', flush=True)
            tick = time.perf_counter()
            try:
                run_evaluator(command, log_path)
            finally:
                active_row['evaluator_process_seconds'] = time.perf_counter() - tick
            report = json.loads(Path(active_row['evaluator_report_path']).read_text())
            reference = validate_report(cli, report, extent, reference)
            summary.update(reference)
            timing = report['timing_seconds']
            active_row.update(report['metrics'])
            active_row.update(gaussian_count=report['gaussian_count'], occupied_cell_count=report['voxel_occupied_count'],
                              cell_size_x=report['voxel_cell_sizes'][0], cell_size_y=report['voxel_cell_sizes'][1],
                              cell_size_z=report['voxel_cell_sizes'][2], model_load_seconds=timing['model_load'],
                              extent_seconds=timing['gaussian_extent'], build_seconds=timing['voxel_generation'],
                              ground_truth_seconds=timing['ground_truth'], evaluation_seconds=timing['voxel_label_lookup'],
                              evaluation_seconds_per_point=timing['voxel_label_lookup_per_point'], status='complete')
            write_results(prefix, summary)
            print(f"[SplatNavCurve] k={extent:.6g} TP={active_row['true_positive']} TN={active_row['true_negative']} "
                  f"FP={active_row['false_positive']} FN={active_row['false_negative']} "
                  f"FNR={active_row['false_negative_rate']:.6f} FPR={active_row['false_positive_rate']:.6f}" +
                  (' [nominal]' if active_row['is_nominal'] else ''), flush=True)
            active_row = None
        summary['figures'] = plot_curve(prefix, summary, cli.show)
        summary['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        summary['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        summary['error'] = f'{type(error).__name__}: {error}'
        if active_row is not None:
            active_row.update(status=summary['status'], error=summary['error'])
        raise
    finally:
        summary['elapsed_seconds'] = time.perf_counter() - started
        write_results(prefix, summary)
    print(f'[OUTPUT] {prefix}.csv, .json, .png, .pdf', flush=True)
    return summary


def main(argv=None):
    cli = parse_args(argv)
    try:
        run_sweep(cli)
    except KeyboardInterrupt:
        print('[SplatNavCurve] Interrupted; completed measurements have been saved.')
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
