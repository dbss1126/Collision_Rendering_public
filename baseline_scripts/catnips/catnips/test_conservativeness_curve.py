#!/usr/bin/env python3
"""Sweep native CatNIPS confidence sigma on a fixed conservativeness grid.

Run with conda run -n catnips python test_conservativeness_curve.py --help.
Requires a trained NeRF config.yml, not an already-thresholded PURR mesh.
All bounds and radii are in model units. Only --gt-transform-json transforms
GT geometry; no automatic scaling is applied to other inputs. PURR already
accounts for the robot, so estimated queries are points (no second inflation).
--sphere-radius r sets the GT sphere radius and each PURR cube half-extent;
the native PURR bounding-sphere kernel radius is sqrt(3) * r.
Every sigma rebuilds PURR and invokes test_conservativeness.py through its CLI.
Empty PURRs are recorded as skipped. The FNR-FPR curve is empirical on the sampled grid, not a safety guarantee.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_FIELDS = [
    'threshold', 'is_nominal', 'true_positive', 'true_negative', 'false_positive',
    'false_negative', 'false_negative_rate', 'false_positive_rate', 'precision',
    'collision_recall', 'total', 'occupied_cell_count', 'cell_size_x', 'cell_size_y',
    'cell_size_z', 'mesh_vertices', 'mesh_faces', 'build_seconds',
    'evaluation_seconds', 'evaluation_seconds_per_point', 'status', 'skip_reason',
    'purr_generation_seconds', 'export_seconds', 'evaluator_process_seconds',
    'ground_truth_seconds',
]


def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('value must be finite and positive')
    return value


def sigma_value(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise argparse.ArgumentTypeError('sigma must be finite and in [0, 1]')
    return value


def threshold_schedule(nominal, requested=None):
    nominal = sigma_value(nominal)
    # Logarithmic spacing of 1 - sigma concentrates samples near confidence 1.
    values = list(np.linspace(0.001,1,50)) if requested is None else list(requested)
    if not values:
        raise ValueError('at least one threshold is required')
    unique = [nominal]
    for value in sorted(sigma_value(value) for value in values):
        if not any(math.isclose(value, previous, rel_tol=1e-12, abs_tol=0.) for previous in unique):
            unique.append(value)
    return sorted(unique)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--gt-mesh', type=Path, required=True)
    parser.add_argument('--gt-transform-json', type=Path)
    parser.add_argument('--nerf-config', type=Path, required=True, help='trained NeRF config.yml')
    parser.add_argument('--voxel-resolution', type=int, default=150, help='native PURR samples per axis (N >= 2; default: 150)')
    parser.add_argument('--sphere-radius', type=positive_float, required=True, help='GT sphere radius and PURR cube half-extent in model units; kernel radius = sqrt(3) * this value')
    parser.add_argument('--grid-min', nargs=3, type=float, required=True)
    parser.add_argument('--grid-max', nargs=3, type=float, required=True)
    parser.add_argument('--grid-resolution', type=positive_float, required=True)
    parser.add_argument('--purr-grid-min', nargs=3, type=float)
    parser.add_argument('--purr-grid-max', nargs=3, type=float)
    parser.add_argument('--sigma', type=sigma_value, default=.99, help='nominal confidence, always included')
    parser.add_argument('--thresholds', nargs='+', type=sigma_value, help='override default sigma = 1 - logspace(0, -4, 21), plus 1; nominal sigma is always included')
    for name, default in (('aaux', 1e-8), ('dt', .01), ('purr-vmax', 5e-6), ('gamma', 1.), ('density-factor', 1.)):
        parser.add_argument('--' + name, type=positive_float, default=default)
    parser.add_argument('--mesh-chunk-size', type=int, default=100_000)
    parser.add_argument('--max-grid-points', type=int, default=2_000_000, help='0 disables the cap')
    parser.add_argument('--output-prefix', type=Path, default=Path('conservativeness_curve'))
    parser.add_argument('--show', action='store_true', help='also display the saved plot')
    cli = parser.parse_args(argv)
    if cli.voxel_resolution < 2:
        parser.error('--voxel-resolution must be >= 2')
    if cli.mesh_chunk_size <= 0 or cli.max_grid_points < 0:
        parser.error('--mesh-chunk-size must be positive and --max-grid-points nonnegative')
    if (cli.purr_grid_min is None) != (cli.purr_grid_max is None):
        parser.error('--purr-grid-min and --purr-grid-max must be supplied together')
    if cli.purr_grid_min is None:
        cli.purr_grid_min, cli.purr_grid_max = list(cli.grid_min), list(cli.grid_max)
    for label, lower, upper, strict in (
        ('evaluation', cli.grid_min, cli.grid_max, False),
        ('PURR', cli.purr_grid_min, cli.purr_grid_max, True),
    ):
        if not np.isfinite([lower, upper]).all():
            parser.error(f'{label} bounds must be finite')
        span = np.asarray(upper) - np.asarray(lower)
        if not np.isfinite(span).all() or np.any(span <= 0 if strict else span < 0):
            parser.error(f'{label} bounds must have {"positive" if strict else "nonnegative"} extent')
    return cli


def purr_parameters(cli):
    robot_radius = cli.sphere_radius
    agent_body = robot_radius * np.array([[-1., 1.], [-1., 1.], [-1., 1.]])
    return dict(grid=np.column_stack([cli.purr_grid_min, cli.purr_grid_max]),
                agent_body=agent_body,
                discretization=cli.voxel_resolution, sigma=cli.sigma, Aaux=cli.aaux,
                dt=cli.dt, Vmax=cli.purr_vmax, gamma=cli.gamma, density_factor=cli.density_factor)


def validate_generated(purr):
    cdf, centers = np.asarray(purr.cdf), np.asarray(purr.conv_centers)
    if cdf.ndim != 3 or not cdf.size or centers.shape != (*cdf.shape, 3):
        raise ValueError('native PURR CDF and cell-center shapes are incompatible')
    invalid = ~np.isfinite(cdf) | (cdf < 0) | (cdf > 1)
    if np.any(invalid):
        raise ValueError(
            f'native PURR CDF must contain finite probabilities in [0, 1]; '
            f'{int(invalid.sum())}/{cdf.size} cells are invalid. '
            'Check the model and PURR generation bounds/resolution; values are not clamped.')
    if not np.isfinite(centers).all():
        raise ValueError('native PURR cell centers must be finite')
    sizes = np.asarray(purr.cell_sizes)
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or np.any(sizes <= 0):
        raise ValueError('native PURR cell sizes must be finite and positive')


def load_nerf(cli):
    import torch
    from nerf.nerf import NeRFWrapper
    synchronize = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    config = cli.nerf_config.expanduser().resolve()
    if config.name != 'config.yml':
        raise ValueError('native NeRFWrapper requires a config.yml file')
    synchronize()
    started = time.perf_counter()
    previous = Path.cwd()
    try:
        os.chdir(PROJECT_ROOT)
        nerf = NeRFWrapper(str(config.parent))
    finally:
        os.chdir(previous)
    synchronize()
    return nerf, time.perf_counter() - started


def build_native_purr(cli, nerf, sigma):
    """Rebuild through run.py's native entry points for this confidence value."""
    import torch
    from purr.purr import Catnips
    synchronize = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    configs = dict(purr_parameters(cli), sigma=float(sigma), get_density=nerf.get_density)
    synchronize()
    started = time.perf_counter()
    purr = Catnips(configs)
    purr.load_purr()
    radius = np.linalg.norm(purr.agent_body[:, 1] - np.mean(purr.agent_body, axis=1))
    kernel_shape = 2 * np.ceil(radius / np.asarray(purr.cell_sizes)) + 1
    if not np.isfinite(kernel_shape).all() or np.any(purr.discretization - kernel_shape < 2):
        raise ValueError('PURR grid is too small for the robot kernel; increase voxel resolution or PURR bounds')
    purr.create_purr()
    synchronize()
    elapsed = time.perf_counter() - started
    validate_generated(purr)
    if purr.purr.shape != purr.cdf.shape or not np.array_equal(purr.purr, purr.cdf >= sigma):
        raise ValueError('native PURR occupancy is inconsistent with its confidence threshold')
    return purr, elapsed


def evaluator_command(cli, mesh_path, output_prefix):
    command = [sys.executable, str(PROJECT_ROOT / 'test_conservativeness.py'),
               '--gt-mesh', str(cli.gt_mesh.expanduser().resolve()),
               '--estimated-mesh', str(mesh_path), '--sphere-radius', str(cli.sphere_radius),
               '--grid-min', *map(str, cli.grid_min), '--grid-max', *map(str, cli.grid_max),
               '--grid-resolution', str(cli.grid_resolution),
               '--mesh-chunk-size', str(cli.mesh_chunk_size),
               '--max-grid-points', str(cli.max_grid_points),
               '--output-prefix', str(output_prefix), '--no-visualize', '--summary-only']
    if cli.gt_transform_json:
        command += ['--gt-transform-json', str(cli.gt_transform_json.expanduser().resolve())]
    return command


def run_evaluator(command, log_path):
    """Inherit the active environment; stop the child before propagating interruption."""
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


def validate_report(cli, report, mesh_path, reference):
    for key, expected in (('grid_min', cli.grid_min), ('grid_max', cli.grid_max),
                          ('grid_resolution', cli.grid_resolution), ('sphere_radius', cli.sphere_radius)):
        if report.get(key) != expected:
            raise ValueError(f'evaluator reported inconsistent {key}')
    if report.get('gt_mesh_path') != str(cli.gt_mesh.expanduser().resolve()):
        raise ValueError('evaluator reported inconsistent GT mesh')
    if report.get('estimated_mesh_path') != str(mesh_path):
        raise ValueError('evaluator reported inconsistent estimated mesh')
    transform = report.get('gt_transform')
    expected_transform = str(cli.gt_transform_json.expanduser().resolve()) if cli.gt_transform_json else None
    if (transform.get('path') if isinstance(transform, dict) else None) != expected_transform:
        raise ValueError('evaluator reported inconsistent GT transform')
    metrics = report['metrics']
    count_keys = ('true_positive', 'true_negative', 'false_positive', 'false_negative')
    if any(type(metrics[k]) is not int or metrics[k] < 0 for k in count_keys):
        raise ValueError('evaluator confusion counts must be nonnegative integers')
    total = sum(metrics[k] for k in count_keys)
    shape = report['grid_shape']
    if len(shape) != 3 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('invalid evaluator grid shape')
    expected_shape = (np.floor((np.asarray(cli.grid_max) - cli.grid_min) / cli.grid_resolution).astype(np.int64) + 1).tolist()
    if shape != expected_shape or total != math.prod(shape) or total != report['query_count'] or total != metrics['total']:
        raise ValueError('inconsistent evaluator grid/query counts')
    positives = metrics['true_positive'] + metrics['false_negative']
    negatives = metrics['true_negative'] + metrics['false_positive']
    if not positives or not negatives:
        raise ValueError('FNR–FPR requires both GT classes')
    for key in ('false_positive_rate', 'false_negative_rate', 'precision', 'collision_recall'):
        if not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 1:
            raise ValueError(f'invalid evaluator metric: {key}')
    signature = dict(grid_shape=shape, query_count=total, gt_collision_count=positives,
                     gt_free_count=negatives, gt_transform=transform)
    if reference is not None and signature != reference:
        raise ValueError('evaluator grid or GT class counts changed between thresholds')
    for key in ('ground_truth', 'estimated_collision'):
        value = report['timing_seconds'][key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid evaluator timing: {key}')
    return signature


def evaluate_threshold(cli, purr, row, directory, reference):
    """Export the freshly built PURR and delegate all collision queries to the CLI."""
    occupied = int(np.count_nonzero(~purr.purr))
    row.update(occupied_cell_count=occupied, cell_size_x=float(purr.cell_sizes[0]),
               cell_size_y=float(purr.cell_sizes[1]), cell_size_z=float(purr.cell_sizes[2]),
               purr_shape=list(purr.purr.shape), kernel_shape=list(purr.kernel.shape))
    if not occupied:
        row.update(status='skipped', skip_reason='empty_purr', mesh_vertices=0, mesh_faces=0,
                   export_seconds=0., build_seconds=row['purr_generation_seconds'])
        return reference
    with tempfile.TemporaryDirectory(prefix='catnips_curve_') as temporary:
        mesh_path = Path(temporary) / 'purr.ply'
        try:
            started = time.perf_counter()
            try:
                purr.save_purr(temporary + os.sep)
            finally:
                row['export_seconds'] = time.perf_counter() - started
                row['build_seconds'] = row['purr_generation_seconds'] + row['export_seconds']
            if not mesh_path.is_file():
                raise RuntimeError('native PURR exporter did not produce a mesh')
            output_prefix = directory / 'evaluation'
            command = evaluator_command(cli, mesh_path, output_prefix)
            command_path = directory / 'command.json'
            command_path.write_text(json.dumps(dict(argv=command, cwd=str(PROJECT_ROOT)), indent=2) + '\n')
            log_path = directory / 'evaluator.log'
            row.update(evaluator_command_path=str(command_path), evaluator_log_path=str(log_path),
                       evaluator_report_path=str(output_prefix) + '.json')
            print(f"[CLI] {subprocess.list2cmdline(command)}", flush=True)
            started = time.perf_counter()
            try:
                run_evaluator(command, log_path)
            finally:
                row['evaluator_process_seconds'] = time.perf_counter() - started
            with Path(row['evaluator_report_path']).open() as stream:
                report = json.load(stream)
            signature = validate_report(cli, report, mesh_path, reference)
            row.update(report['metrics'])
            row.update(mesh_vertices=report['estimated_mesh']['vertices'], mesh_faces=report['estimated_mesh']['faces'],
                       ground_truth_seconds=report['timing_seconds']['ground_truth'],
                       evaluation_seconds=report['timing_seconds']['estimated_collision'],
                       evaluation_seconds_per_point=report['timing_seconds']['estimated_collision'] / report['query_count'])
            if row['is_nominal']:
                nominal_path = Path(str(cli.output_prefix.expanduser().resolve()) + '_nominal_purr.ply')
                temporary_target = Path(str(nominal_path) + '.tmp')
                shutil.copyfile(mesh_path, temporary_target)
                temporary_target.replace(nominal_path)
                row['retained_mesh_path'] = str(nominal_path)
            row['status'] = 'complete'
            return signature
        except (Exception, KeyboardInterrupt):
            if mesh_path.is_file():
                retained = directory / 'failed_purr.ply'
                shutil.copyfile(mesh_path, retained)
                row['retained_mesh_path'] = str(retained)
            raise


def write_results(prefix, summary):
    prefix = Path(prefix).expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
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
    rows = [row for row in summary['results'] if row['status'] == 'complete']
    if not rows:
        raise ValueError('no completed thresholds to plot')
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        try:
            ax.plot([r['false_positive_rate'] for r in rows], [r['false_negative_rate'] for r in rows],
                    '-o', markersize=3.5, linewidth=1.5, color='#2563a6', label='CatNIPS (confidence σ)', clip_on=False)
            for row in rows:
                if row['is_nominal']:
                    ax.scatter(row['false_positive_rate'], row['false_negative_rate'], marker='*',
                               s=140, color='#d55e00', edgecolors='white', linewidths=.5,
                               zorder=4, clip_on=False, label=f"Nominal σ = {row['threshold']:.6g}")
            ax.set(xlabel='False positive rate (FPR)', ylabel='False negative rate (FNR)',
                   xlim=(0, 1), ylim=(0, 1), title='CatNIPS FNR–FPR trade-off')
            ax.grid(alpha=.25)
            ax.legend(loc='best', fontsize=9)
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


def run_sweep(cli, loader=None, builder=None):
    loader = load_nerf if loader is None else loader
    builder = build_native_purr if builder is None else builder
    prefix = cli.output_prefix.expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    runs_directory = Path(str(prefix) + '_runs')
    runs_directory.mkdir(exist_ok=True)
    thresholds = threshold_schedule(cli.sigma, cli.thresholds)
    gt_path, model_path = cli.gt_mesh.expanduser().resolve(), cli.nerf_config.expanduser().resolve()
    for path in (gt_path, model_path):
        if not path.is_file():
            raise FileNotFoundError(f'input file not found: {path}')
    if cli.gt_transform_json and not cli.gt_transform_json.expanduser().is_file():
        raise FileNotFoundError(f'GT transform not found: {cli.gt_transform_json}')
    params = {key: value.tolist() if isinstance(value, np.ndarray) else value
              for key, value in purr_parameters(cli).items()}
    summary = dict(schema_version=2, status='running', collision_mode='catnips', swept_parameter='sigma',
                   nominal_threshold=cli.sigma, thresholds=thresholds, coordinate_frame='model',
                   gt_mesh_path=str(gt_path), nerf_config=str(model_path),
                   nerf_config_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                   gt_transform_json=str(cli.gt_transform_json.expanduser().resolve()) if cli.gt_transform_json else None,
                   effective_parameters=params, sphere_radius=cli.sphere_radius,
                   purr_kernel_radius=float(np.linalg.norm(np.asarray(params['agent_body'])[:, 1])),
                   grid_min=cli.grid_min, grid_max=cli.grid_max, grid_resolution=cli.grid_resolution,
                   mesh_chunk_size=cli.mesh_chunk_size, max_grid_points=cli.max_grid_points,
                   evaluation_scope='fixed_sampled_grid', evaluation_method='test_conservativeness.py CLI',
                   purr_generation_method='fresh Catnips.load_purr/create_purr per sigma',
                   decision_rule='safe = CDF >= sigma; occupied = CDF < sigma',
                   rate_definitions={'FNR': 'FN/(TP+FN)', 'FPR': 'FP/(TN+FP)'},
                   runs_directory=str(runs_directory), nominal_mesh_path=None, results=[], figures={})
    write_results(prefix, summary)
    started = time.perf_counter()
    active_row = None
    reference = None
    try:
        nerf, summary['model_load_seconds'] = loader(cli)
        write_results(prefix, summary)
        for index, threshold in enumerate(thresholds):
            directory = Path(tempfile.mkdtemp(prefix=f'threshold_{index:04d}_', dir=runs_directory))
            active_row = {key: None for key in CSV_FIELDS}
            active_row.update(threshold=float(threshold), is_nominal=threshold == cli.sigma,
                              status='running', run_directory=str(directory))
            summary['results'].append(active_row)
            write_results(prefix, summary)
            print(f'[CatNIPSCurve] rebuilding PURR for σ={threshold:.8g}', flush=True)
            purr, active_row['purr_generation_seconds'] = builder(cli, nerf, threshold)
            try:
                reference = evaluate_threshold(cli, purr, active_row, directory, reference)
            finally:
                del purr
            if reference is not None:
                summary.update(reference)
            if active_row['is_nominal']:
                summary['nominal_mesh_path'] = active_row.get('retained_mesh_path')
                if active_row['status'] == 'skipped':
                    Path(str(prefix) + '_nominal_purr.ply').unlink(missing_ok=True)
            summary['elapsed_seconds'] = time.perf_counter() - started
            write_results(prefix, summary)
            if active_row['status'] == 'skipped':
                print(f'[CatNIPSCurve] σ={threshold:.8g} skipped: empty PURR', flush=True)
            else:
                print(f"[CatNIPSCurve] σ={threshold:.8g} TP={active_row['true_positive']} TN={active_row['true_negative']} "
                      f"FP={active_row['false_positive']} FN={active_row['false_negative']} "
                      f"FNR={active_row['false_negative_rate']:.6f} FPR={active_row['false_positive_rate']:.6f}" +
                      (' [nominal]' if active_row['is_nominal'] else ''), flush=True)
            active_row = None
        if reference is None:
            raise ValueError('all thresholds were skipped: no evaluable curve was produced')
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
    print(f'[OUTPUT] {prefix}.csv, .json, .png, .pdf; evaluator records: {runs_directory}', flush=True)
    return summary


def main(argv=None):
    cli = parse_args(argv)
    try:
        run_sweep(cli)
    except KeyboardInterrupt:
        print('[CatNIPSCurve] Interrupted; completed threshold rows have been saved.')
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
