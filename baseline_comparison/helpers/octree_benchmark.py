"""CSV replay, observation, and reports for the native OctoMap benchmark.

CSV validation follows the SplatPlan benchmark; runtime dependencies stay in this project.
"""
import argparse
from contextlib import contextmanager, ExitStack
import csv
from functools import wraps
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import run_antipodal_svr as reference

PHASES = ("model_loading_runtime_s", "preprocessing_runtime_s", "voxel_extraction_runtime_s",
          "octree_construction_runtime_s", "fcl_conversion_runtime_s", "planning_runtime_s", "optimizer_runtime_s", "worker_runtime_s")

def positive_float(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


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



@contextmanager
def replace_attribute(owner, name, replacement):
    own = name in vars(owner)
    original = getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if own:
            setattr(owner, name, original)
        else:
            delattr(owner, name)


class Observations:
    def __init__(self, result, synchronize=lambda: None, clock=time.perf_counter, profile=False):
        self.result, self.synchronize, self.clock = result, synchronize, clock
        self.profile = profile
        self.queries = []

    def phase(self, function, name):
        @wraps(function)
        def measured(*args, **kwargs):
            self.synchronize()
            started = self.clock()
            try:
                value = function(*args, **kwargs)
            except BaseException:
                try:
                    self.synchronize()
                    self.result[name] = self.clock() - started
                except BaseException:
                    pass
                raise
            self.synchronize()
            self.result[name] = self.clock() - started
            return value
        return measured

    def occupancy(self, original):
        @wraps(original)
        def measured(checker, point, margin=0.):
            # Metadata is outside the CPU query interval. Each call checks the
            # sphere against the octree (or uses a nonpositive-margin point lookup).
            record = {'query_id': len(self.queries), 'query_type': 'octree_occupancy',
                      'position': np.asarray(point, dtype=float).tolist(), 'margin': float(margin),
                      'elapsed_s': None, 'occupied': None, 'status': 'running', 'error': None}
            self.queries.append(record)
            started = self.clock()
            try:
                occupied = original(checker, point, margin)
            except BaseException as error:
                record['elapsed_s'] = self.clock() - started
                record.update(status='error', error=f'{type(error).__name__}: {error}')
                raise
            record['elapsed_s'] = self.clock() - started
            record.update(status='success', occupied=bool(occupied))
            return occupied
        return measured

    @contextmanager
    def instrument(self, setup, checker_type):
        with ExitStack() as stack:
            for name, metric in [('load_svr_model','model_loading_runtime_s'),
                                 ('maybe_preprocess_voxel_model','preprocessing_runtime_s'),
                                 ('extract_planning_voxels','voxel_extraction_runtime_s'),
                                 ('build_collision_checker','octree_construction_runtime_s')]:
                original = getattr(setup, name)
                if name == 'build_collision_checker':
                    def require_octree(*args, _original=original, **kwargs):
                        if kwargs.get('collision_mode') != 'octomap':
                            raise ValueError('octree baseline must select collision_mode=octomap')
                        output = _original(*args, **kwargs)
                        if not isinstance(output[0], checker_type) or output[0]._tree is None:
                            raise RuntimeError('native pyoctomap checker was not constructed')
                        return output
                    original = require_octree
                stack.enter_context(replace_attribute(setup, name, self.phase(original, metric)))
            if self.profile:
                stack.enter_context(replace_attribute(checker_type, 'is_occupied', self.occupancy(checker_type.is_occupied)))
            yield self

    def save(self, path):
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['query_id','query_type','position','margin','elapsed_s','occupied','status','error'])
            writer.writeheader()
            for row in self.queries:
                writer.writerow(dict(row, position=json.dumps(row['position'])))
        return {'enabled': True, 'log_path': str(path), 'queries': self.queries,
                'per_type': {'octree_occupancy': query_summary(self.queries)}}


def query_summary(rows):
    values = [r['elapsed_s'] for r in rows if r.get('elapsed_s') is not None]
    stats = reference._numeric_summary(values)
    return dict(stats, count=len(rows), timed_count=len(values), failed_count=sum(r['status'] != 'success' for r in rows),
                total_s=sum(values))


def summarize(manifest):
    runs = [r for r in manifest['runs'] if r['status'] != 'dry_run']
    normalized = [dict(r, result=(r.get('result') if r['status']=='success' else
                                  dict(r.get('result') or {}, status=r['status']))) for r in runs]
    summary = reference.summarize_manifest(dict(manifest, runs=normalized))
    matched = [r for r in runs if r['status']=='success' and (r.get('result') or {}).get('endpoint_match')]
    free = [r for r in matched if r.get('gt_collision') is not None and not r['gt_collision']['collided']]
    summary.update(endpoint_matched_runs=len(matched), endpoint_matched_collision_free_runs=len(free),
                   endpoint_matched_collision_free_success_rate=(len(free)/len(runs) if runs and
                       all(r.get('gt_collision') is not None for r in matched) else None))
    for key in PHASES:
        summary[key] = reference._numeric_summary((r.get('result') or {}).get(key) for r in runs)
    queries = [q for r in runs for q in (r.get('result') or {}).get('collision_query_timing',{}).get('queries',[])]
    summary['collision_query_timing'] = query_summary(queries)
    return summary


def write_reports(directory, manifest):
    # Preserve reference metric columns, then append octree provenance/endpoint/timing fields.
    csv_path = directory/'runs.csv'
    reference.write_csv_report(csv_path, manifest)
    with csv_path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames), list(reader)
    extras = ['source_row','source_index','actual_start','actual_end','start_error_m','end_error_m',
              'endpoint_match','endpoint_tolerance_m','effective_robot_radius','planning_resolution',
              'collision_check_resolution','effective_config','raw_output_json','gt_first_collision_segment_index',
              'gt_first_collision_point','gt_first_collision_mesh_point','gt_evaluation_runtime_s',
              'model_loading_runtime_s','preprocessing_runtime_s','voxel_extraction_runtime_s',
              'octree_construction_runtime_s','fcl_conversion_runtime_s','worker_runtime_s','collision_query_log',
              'collision_checker','motion_validation',
              'octree_occupancy_query_count','octree_occupancy_query_total_s']
    for row, run in zip(rows, manifest['runs']):
        result, gt = run.get('result') or {}, run.get('gt_collision') or {}
        for name in extras:
            value = run.get(name, result.get(name))
            if name.startswith('gt_'):
                value = gt.get(name[3:])
            row[name] = json.dumps(value) if isinstance(value, (list,dict)) else '' if value is None else value
        q = result.get('collision_query_timing', {})
        row['collision_query_log'] = q.get('log_path', '')
        for metric in ('count','total_s'):
            row['octree_occupancy_query_'+metric] = q.get('per_type',{}).get('octree_occupancy',{}).get(metric,'')
    with csv_path.open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields+extras)
        writer.writeheader(); writer.writerows(rows)
    reference.write_markdown_report(directory/'report.md',manifest)
    summary = manifest['summary']
    lines = ['', '## Octree baseline configuration', '',
             f"- Source CSV: `{manifest['source_csv']['path']}` (SHA-256 `{manifest['source_csv']['sha256']}`).",
             '- Method: `octree`; native collision map: `pyoctomap.OcTree`; sphere checker: `python-fcl`; motion validation: sampled; all coordinates and lengths use dataset meters.',
             '- Octree resolution comes from extracted SVRaster voxel sizes, not a user-selected cell count.',
             '- Planner and optimizer behavior, including rejection of optimization in favor of a valid planner path, are preserved.',
             f"- Endpoint-matched collision-free success: {summary['endpoint_matched_collision_free_runs']}/{summary['attempted_runs']}; rate={summary['endpoint_matched_collision_free_success_rate']}.",
             '- GT audit continuously checks the saved polyline against mesh surfaces; it does not certify interpolating curves or containment.',
             f"- GT error: {manifest.get('gt_audit',{}).get('error','none')}",
             '', '## Additional measured phases', '',
             'Worker time includes native execution and observation through result handling. Subprocess time also includes startup and artifact writes.',
             'Phase and query durations are components of enclosing totals; do not add them again. FCL conversion is included in octree construction and excluded from query/planning timers.', '',
             '| Phase | Count | Mean (s) | Median (s) | Min (s) | Max (s) |', '|---|---:|---:|---:|---:|---:|']
    for name in PHASES:
        stats=summary[name]
        lines.append('| '+name+' | '+str(stats['count'])+' | '+' | '.join(reference._format_metric(stats[k],6) for k in ('mean','median','min','max'))+' |')
    lines += ['', '## Endpoints', '', '| Run | Source row | Source index | Start error (m) | End error (m) | Matched |', '|---:|---:|---|---:|---:|---|']
    for run in manifest['runs']:
        result=run.get('result') or {}
        lines.append(f"| {run['index']} | {run['source_row']} | {run.get('source_index')} | {reference._format_metric(result.get('start_error_m'),6)} | {reference._format_metric(result.get('end_error_m'),6)} | {result.get('endpoint_match','n/a')} |")
    if manifest['log_collision_queries']:
        stats=summary['collision_query_timing']
        lines += ['', '## Occupancy-query profiling', '',
                  'Enabled: one CPU query is one existing is_occupied invocation, including its FCL sphere–octree check (native point lookup for nonpositive margins). No CUDA synchronization is added to CPU queries. GT audits are excluded. Profiling adds measurement overhead.', '',
                  '| Count | Failed | Total (s) | Mean (s) | Median (s) | Min (s) | Max (s) |','|---:|---:|---:|---:|---:|---:|---:|',
                  f"| {stats['count']} | {stats['failed_count']} | {stats['total_s']:.6f} | "+' | '.join(reference._format_metric(stats[k],6) for k in ('mean','median','min','max'))+' |']
    with (directory/'report.md').open('a') as stream:
        stream.write('\n'.join(lines)+'\n')
    reference.write_summary_plot(directory/'summary.png',manifest)


def visualize(record, mesh, radius, export=False, show=False):
    import open3d as o3d
    from visualize_antipodal_runs import build_swept_volume
    geometries = []
    if mesh is not None:
        geometry=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),o3d.utility.Vector3iVector(np.asarray(mesh.faces)))
        geometry.compute_vertex_normals(); geometry.paint_uniform_color([.7,.7,.7]); geometries.append(geometry)
    def marker(point,color,size=radius):
        ball=o3d.geometry.TriangleMesh.create_sphere(radius=max(size,1e-4))
        ball.translate(point); ball.paint_uniform_color(color); geometries.append(ball)
    def line(points,color):
        points=np.asarray(points)
        edges=np.column_stack([np.arange(len(points)-1),np.arange(1,len(points))])
        geometry=o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),o3d.utility.Vector2iVector(edges))
        geometry.paint_uniform_color(color); geometries.append(geometry)
    marker(record['start'],[.1,.3,1]); marker(record['end'],[1,.5,.1])
    result=record.get('result') or {}; path=result.get('final_trajectory')
    if path is not None:
        line(path,[.1,.8,.2]); marker(path[0],[.1,.8,.8]); marker(path[-1],[.8,.8,.1])
        if export:
            output=Path(record['run_result_json']).parent/'path_mesh.ply'
            if not o3d.io.write_triangle_mesh(str(output),build_swept_volume(np.asarray(path),radius)):
                raise OSError(f'could not write {output}')
            record['path_mesh']=str(output)
    gt=record.get('gt_collision') or {}; segment=gt.get('first_collision_segment_index')
    title=f"Octree trial {record['index']}: {record['status']}"
    if segment is not None and path is not None:
        line(path[segment:segment+2],[1,0,0])
        center,surface=gt['first_collision_point'],gt['first_collision_mesh_point']
        line([center,surface],[1,0,1]); marker(center,[1,0,0],radius*.15); marker(surface,[1,0,1],radius*.15)
        title+=' | red segment/center, magenta surface: closest points, not earliest contact'
    if show:
        o3d.visualization.draw_geometries(geometries,window_name=title)
