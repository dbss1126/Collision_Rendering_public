#!/usr/bin/env python3
"""Sweep NeRFNav's raw density cutoff on a fixed sphere/mesh query grid.

Each cutoff invokes the single-cutoff CLI with a fresh model and native voxel
map. This measures current A* occupancy, including its unused radius expansion;
it does not threshold the trajectory optimizer's continuous density penalty.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

import test_conservativeness_nerfnav as evaluator
from test_conservativeness_curve import run_evaluator

PROJECT_ROOT = Path(__file__).resolve().parent
CSV_FIELDS = ['threshold', 'cutoff', 'is_nominal', 'status', 'true_positive', 'true_negative',
              'false_positive', 'false_negative', 'false_negative_rate', 'false_positive_rate',
              'precision', 'collision_recall', 'total', 'occupied_cell_count',
              'cell_size_x', 'cell_size_y', 'cell_size_z',
              'model_load_seconds', 'build_seconds', 'ground_truth_seconds',
              'evaluation_seconds', 'evaluation_seconds_per_point', 'evaluator_process_seconds']


def threshold_schedule(nominal=.3, requested=None):
    nominal = evaluator.cutoff_value(nominal)
    # values = list(np.logspace(-3, 0, 21) if requested is None else requested)
    values = list(np.linspace(0,1,50)) 
    if not values:
        raise ValueError('at least one cutoff is required')
    unique = [nominal]
    for value in sorted(evaluator.cutoff_value(value) for value in values):
        if not any(math.isclose(value, old, rel_tol=1e-12, abs_tol=0.) for old in unique):
            unique.append(value)
    return sorted(unique)


def parse_args(argv=None):
    parser = evaluator.build_parser()
    parser.description = __doc__
    parser.set_defaults(output_prefix=Path('conservativeness_nerfnav_curve'))
    parser.add_argument('--thresholds', nargs='+', type=evaluator.cutoff_value,
                        help='raw density cutoffs; overrides 21 logarithmic samples from 0.001 to 1; nominal cutoff is always included')
    parser.add_argument('--show', action='store_true', help='display the final curve; headless by default')
    return evaluator.validate_args(parser, parser.parse_args(argv))


def evaluator_command(cli, cutoff, prefix):
    return [sys.executable, str(PROJECT_ROOT / 'test_conservativeness_nerfnav.py'),
        str(cli.config.expanduser().resolve()), '--mesh', str(cli.mesh.expanduser().resolve()),
        '--mesh-frame', cli.mesh_frame, '--sphere-radius', str(cli.sphere_radius), '--cutoff', str(cutoff),
        '--voxel-min', *map(str, cli.voxel_min), '--voxel-max', *map(str, cli.voxel_max),
        '--voxel-resolution', str(cli.voxel_resolution), '--grid-min', *map(str, cli.grid_min),
        '--grid-max', *map(str, cli.grid_max), '--grid-resolution', str(cli.grid_resolution),
        '--gt-backend', cli.gt_backend, '--mesh-chunk-size', str(cli.mesh_chunk_size),
        '--max-grid-points', str(cli.max_grid_points), '--output-prefix', str(prefix), '--summary-only']


def validate_report(cli, report, cutoff, reference):
    expected = dict(config=str(cli.config.expanduser().resolve()), mesh_path=str(cli.mesh.expanduser().resolve()),
        mesh_input_frame=cli.mesh_frame, sphere_radius=cli.sphere_radius, cutoff=cutoff,
        voxel_min=cli.voxel_min, voxel_max=cli.voxel_max, voxel_resolution=[cli.voxel_resolution]*3,
        voxel_shape=[cli.voxel_resolution]*3, grid_min=cli.grid_min, grid_max=cli.grid_max,
        grid_resolution=cli.grid_resolution, estimated_collision_source=evaluator.SOURCE,
        occupancy_attribute=evaluator.GRID_ATTRIBUTE, radius_expansion_applied=False,
        voxel_query_mapping='nearest_center_round_clamp')
    for key, value in expected.items():
        if key not in report or report[key] != value:
            raise ValueError(f'evaluator reported inconsistent {key}')
    if cli.gt_backend != 'auto' and report['gt_backend'] != cli.gt_backend:
        raise ValueError('evaluator reported inconsistent GT backend')
    metrics = report['metrics']
    counts = [metrics[k] for k in ('true_positive', 'true_negative', 'false_positive', 'false_negative')]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('confusion counts must be nonnegative integers')
    tp, tn, fp, fn = counts
    positives, negatives, total = tp + fn, tn + fp, sum(counts)
    shape = (np.floor((np.asarray(cli.grid_max) - cli.grid_min) / cli.grid_resolution).astype(np.int64) + 1).tolist()
    if report['grid_shape'] != shape or total != math.prod(shape) or metrics['total'] != total:
        raise ValueError('inconsistent evaluator grid/query counts')
    if not positives or not negatives:
        raise ValueError('FNR–FPR requires both GT classes; adjust query bounds or spacing')
    rates = dict(false_negative_rate=fn/positives, false_positive_rate=fp/negatives,
                 precision=tp/(tp+fp) if tp+fp else 0., collision_recall=tp/positives)
    for key, value in rates.items():
        if not math.isfinite(metrics[key]) or not math.isclose(metrics[key], value, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f'invalid evaluator metric: {key}')
    for key in ('grid_points_sha256', 'gt_labels_sha256'):
        value = report[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'invalid evaluator fingerprint: {key}')
    occupied = report['voxel_occupied_count']
    if type(occupied) is not int or not 0 <= occupied <= cli.voxel_resolution**3:
        raise ValueError('invalid occupied cell count')
    sizes = np.asarray(report['voxel_cell_sizes'])
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or np.any(sizes <= 0) or not np.allclose(
            sizes, (np.asarray(cli.voxel_max) - cli.voxel_min)/cli.voxel_resolution, rtol=1e-5, atol=1e-8):
        raise ValueError('inconsistent voxel cell sizes')
    for key in ('ground_truth', 'model_load', 'voxel_generation', 'voxel_label_lookup', 'voxel_label_lookup_per_point'):
        value = report['timing_seconds'][key]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'invalid evaluator timing: {key}')
    signature = {key: report[key] for key in ('grid_shape', 'grid_points_sha256', 'gt_labels_sha256',
        'dataparser_transform', 'voxel_cell_sizes', 'voxel_robot_kernel_shape',
        'voxel_robot_kernel_active_count', 'gt_backend', 'device')}
    signature.update(query_count=total, gt_collision_count=positives, gt_free_count=negatives)
    if reference is not None and signature != reference:
        raise ValueError('query grid, GT labels, or fixed checker settings changed between cutoffs')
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
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [row for row in summary['results'] if row['status'] == 'complete']
    if not rows:
        raise ValueError('no completed cutoffs to plot')
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.2, 4.6))
        try:
            ax.plot([r['false_positive_rate'] for r in rows], [r['false_negative_rate'] for r in rows],
                    '-o', markersize=3.5, label='NeRFNav A* occupancy', clip_on=False)
            for row in rows:
                if row['is_nominal']:
                    ax.scatter(row['false_positive_rate'], row['false_negative_rate'], marker='*', s=140,
                               color='#d55e00', zorder=4, clip_on=False,
                               label=f"Nominal cutoff = {row['cutoff']:.6g}")
            ax.set(xlabel='False positive rate (FPR)', ylabel='False negative rate (FNR)',
                   xlim=(0, 1), ylim=(0, 1), title='NeRFNav FNR–FPR trade-off')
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
    runs = Path(str(prefix) + '_runs')
    runs.mkdir(exist_ok=True)
    for path in (cli.config.expanduser(), cli.mesh.expanduser()):
        if not path.is_file():
            raise FileNotFoundError(f'input file not found: {path}')
    summary = dict(schema_version=1, status='running', collision_mode=evaluator.SOURCE,
        swept_parameter='cutoff', nominal_threshold=cli.cutoff, thresholds=threshold_schedule(cli.cutoff, cli.thresholds),
        configuration={k: str(v.expanduser().resolve()) if isinstance(v, Path) else v for k, v in vars(cli).items()},
        config_sha256=hashlib.sha256(cli.config.expanduser().read_bytes()).hexdigest(),
        mesh_path=str(cli.mesh.expanduser().resolve()),
        evaluation_method='test_conservativeness_nerfnav.py CLI; fresh model and PointCloudVoxel per cutoff',
        cutoff_rule='density > cutoff; native PointCloudVoxel.non_navigable_grid lookup; robot radius fixed',
        evaluation_scope='empirical fixed sampled grid; current native A* occupancy',
        native_radius_behavior=evaluator.RADIUS_NOTE, radius_expansion_applied=False,
        rate_definitions={'FNR': 'FN/(TP+FN)', 'FPR': 'FP/(TN+FP)'},
        runs_directory=str(runs), results=[], figures={})
    write_results(prefix, summary)
    started, active, reference = time.perf_counter(), None, None
    try:
        for index, cutoff in enumerate(summary['thresholds']):
            directory = Path(tempfile.mkdtemp(prefix=f'cutoff_{index:04d}_', dir=runs))
            active = {key: None for key in CSV_FIELDS}
            active.update(threshold=cutoff, cutoff=cutoff, is_nominal=cutoff == cli.cutoff,
                          status='running', run_directory=str(directory))
            summary['results'].append(active)
            output = directory / 'evaluation'
            command = evaluator_command(cli, cutoff, output)
            command_path, log = directory/'command.json', directory/'evaluator.log'
            command_path.write_text(json.dumps(dict(argv=command, cwd=str(PROJECT_ROOT)), indent=2) + '\n')
            active.update(evaluator_command_path=str(command_path), evaluator_log_path=str(log),
                          evaluator_report_path=str(output) + '.json')
            write_results(prefix, summary)
            print(f'[NeRFNavCurve] cutoff={cutoff:.8g}; log={log}', flush=True)
            tick = time.perf_counter()
            try:
                run_evaluator(command, log)
            finally:
                active['evaluator_process_seconds'] = time.perf_counter() - tick
            report = json.loads(Path(active['evaluator_report_path']).read_text())
            reference = validate_report(cli, report, cutoff, reference)
            summary.update(reference)
            timing = report['timing_seconds']
            active.update(report['metrics'], occupied_cell_count=report['voxel_occupied_count'],
                cell_size_x=report['voxel_cell_sizes'][0], cell_size_y=report['voxel_cell_sizes'][1],
                cell_size_z=report['voxel_cell_sizes'][2],
                model_load_seconds=timing['model_load'], build_seconds=timing['voxel_generation'],
                ground_truth_seconds=timing['ground_truth'], evaluation_seconds=timing['voxel_label_lookup'],
                evaluation_seconds_per_point=timing['voxel_label_lookup_per_point'], status='complete')
            write_results(prefix, summary)
            print(f"[NeRFNavCurve] cutoff={cutoff:.6g} TP={active['true_positive']} TN={active['true_negative']} "
                  f"FP={active['false_positive']} FN={active['false_negative']} "
                  f"FNR={active['false_negative_rate']:.6f} FPR={active['false_positive_rate']:.6f}" +
                  (' [nominal]' if active['is_nominal'] else ''), flush=True)
            active = None
        summary['figures'] = plot_curve(prefix, summary, cli.show)
        summary['status'] = 'complete'
    except (Exception, KeyboardInterrupt) as error:
        summary['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        summary['error'] = f'{type(error).__name__}: {error}'
        if active is not None:
            active.update(status=summary['status'], error=summary['error'])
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
        print('[NeRFNavCurve] Interrupted; completed measurements have been saved.')
        return 130
    except Exception as error:
        print(f'[ERROR] {type(error).__name__}: {error}')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
