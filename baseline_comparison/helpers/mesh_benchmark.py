"""Mesh benchmark observations and reports; no SVRaster runtime dependencies."""
from contextlib import contextmanager, ExitStack
import csv
from functools import wraps
import json
from pathlib import Path
import time

import numpy as np

import run_antipodal_svr as reference
from baseline_comparison.helpers.octree_benchmark import (read_reference_runs, positive_float, write_json,
                                                          replace_attribute, query_summary, summarize as common_summary)

PHASES = ('mesh_loading_runtime_s', 'mesh_index_runtime_s', 'planning_runtime_s',
          'optimizer_runtime_s', 'worker_runtime_s')
QUERY_TYPES = ('mesh_point', 'mesh_segment')


class Observations:
    def __init__(self, result, profile=False, clock=time.perf_counter):
        self.result, self.profile, self.clock = result, profile, clock
        self.queries = []

    def query(self, original, query_type):
        @wraps(original)
        def measured(checker, a, *args, **kwargs):
            positional_margin = (args[0] if args else 0.) if query_type=='mesh_point' else (args[1] if len(args)>1 else 0.)
            row = dict(query_id=len(self.queries), query_type=query_type,
                       start=np.asarray(a, dtype=float).tolist(),
                       end=np.asarray(args[0], dtype=float).tolist() if query_type=='mesh_segment' else None,
                       margin=float(kwargs.get('margin', positional_margin)), elapsed_s=None,
                       returned_value=None, collided=None, status='running', error=None)
            self.queries.append(row)
            started = self.clock()
            try:
                value = original(checker, a, *args, **kwargs)
            except BaseException as error:
                row['elapsed_s'] = self.clock() - started
                row.update(status='error', error=f'{type(error).__name__}: {error}')
                raise
            row['elapsed_s'] = self.clock() - started
            row.update(status='success', returned_value=bool(value),
                       collided=bool(value) if query_type=='mesh_point' else not bool(value))
            return value
        return measured

    @contextmanager
    def instrument(self):
        if not self.profile:
            yield self
            return
        from robot_collision.mesh_checker import MeshCollisionChecker
        with ExitStack() as stack:
            for name, kind in (('is_occupied','mesh_point'), ('segment_free','mesh_segment')):
                stack.enter_context(replace_attribute(MeshCollisionChecker, name,
                                    self.query(getattr(MeshCollisionChecker,name),kind)))
            yield self

    def save(self, path):
        fields = ['query_id','query_type','start','end','margin','elapsed_s','returned_value','collided','status','error']
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for query in self.queries:
                writer.writerow(dict(query, start=json.dumps(query['start']), end=json.dumps(query['end'])))
        return dict(enabled=True, log_path=str(path), queries=self.queries,
                    per_type={kind:query_summary([q for q in self.queries if q['query_type']==kind]) for kind in QUERY_TYPES})


def summarize(manifest):
    summary = common_summary(manifest)
    for old in ('model_loading_runtime_s','preprocessing_runtime_s','voxel_extraction_runtime_s','octree_construction_runtime_s'):
        summary.pop(old, None)
    for phase in PHASES:
        summary[phase] = reference._numeric_summary((r.get('result') or {}).get(phase) for r in manifest['runs'] if r['status']!='dry_run')
    rows = [q for r in manifest['runs'] for q in (r.get('result') or {}).get('collision_query_timing',{}).get('queries',[])]
    summary['collision_query_timing']['per_type'] = {kind:query_summary([q for q in rows if q['query_type']==kind]) for kind in QUERY_TYPES}
    return summary


def write_reports(directory, manifest):
    path = directory/'runs.csv'
    reference.write_csv_report(path, manifest)
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames), list(reader)
    extras = ['source_row','source_index','actual_start','actual_end','start_error_m','end_error_m',
              'endpoint_match','endpoint_tolerance_m','effective_robot_radius','planning_resolution',
              'resolution_source','effective_config','raw_output_json','mesh_loading_runtime_s','mesh_index_runtime_s',
              'worker_runtime_s','gt_first_collision_segment_index','gt_first_collision_point','gt_first_collision_mesh_point',
              'collision_query_log'] + [kind+'_query_'+metric for kind in QUERY_TYPES for metric in ('count','total_s')]
    for row, run in zip(rows, manifest['runs']):
        result, gt = run.get('result') or {}, run.get('gt_collision') or {}
        for name in extras:
            value = gt.get(name[3:]) if name.startswith('gt_') else run.get(name, result.get(name))
            row[name] = json.dumps(value) if isinstance(value,(list,dict)) else '' if value is None else value
        timing = result.get('collision_query_timing',{})
        row['collision_query_log'] = timing.get('log_path','')
        for kind in QUERY_TYPES:
            for metric in ('count','total_s'):
                row[kind+'_query_'+metric] = timing.get('per_type',{}).get(kind,{}).get(metric,'')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+extras)
        writer.writeheader(); writer.writerows(rows)
    reference.write_markdown_report(directory/'report.md',manifest)
    report_path = directory/'report.md'
    report = report_path.read_text().replace('# Antipodal OctoMap Batch Report', '# Antipodal Mesh Batch Report',1)
    settings, summary = manifest['settings'], manifest['summary']
    lines = ['', '## Mesh planner', '',
             f"- Planning mesh: `{settings['planning_mesh_path']}`; SHA-256 `{settings['planning_mesh_sha256']}`.",
             f"- GT mesh: `{settings['mesh_path']}`; SHA-256 `{settings['gt_mesh_sha256']}`.",
             f"- Source CSV: `{manifest['source_csv']['path']}`; SHA-256 `{manifest['source_csv']['sha256']}`.",
             '- Method `mesh`: CPU continuous sphere-to-triangle surface checks in dataset meters; containment alone is not collision.',
             '- Nominal resolution is planning.step; YAML crop bounds define the planning domain. No raster model or voxel map is loaded.',
             '- Optimization preserves native smoothness/path-length costs and hard collision rejection; rendered-alpha cost is unavailable.',
             '- GT continuously audits the saved polyline, not a curved interpolation between its vertices.',
             f"- Endpoint-matched collision-free success: {summary['endpoint_matched_collision_free_runs']}/{summary['attempted_runs']}; rate={summary['endpoint_matched_collision_free_success_rate']}.",
             '- Component timings are nested in worker/subprocess duration; do not add them again.', '',
             '| Phase | Count | Mean (s) | Median (s) | Min (s) | Max (s) |', '|---|---:|---:|---:|---:|---:|']
    for phase in PHASES:
        stats = summary[phase]
        lines.append(f"| {phase} | {stats['count']} | "+' | '.join(reference._format_metric(stats[k],6) for k in ('mean','median','min','max'))+' |')
    lines += ['', '## Endpoints', '', '| Run | Source row | Source index | Start error (m) | End error (m) | Matched |', '|---:|---:|---|---:|---:|---|']
    for run in manifest['runs']:
        result = run.get('result') or {}
        lines.append(f"| {run['index']} | {run['source_row']} | {run.get('source_index')} | {reference._format_metric(result.get('start_error_m'),6)} | {reference._format_metric(result.get('end_error_m'),6)} | {result.get('endpoint_match','n/a')} |")
    if manifest['log_collision_queries']:
        lines += ['', '## Mesh query profiling', '', 'Enabled: one row per existing point/segment invocation, buffered until worker completion. CPU perf_counter timing; no CUDA synchronization. GT queries are excluded. Profiling adds overhead.', '',
                  '| Type | Count | Failed | Total (s) | Mean (s) | Median (s) | Min (s) | Max (s) |', '|---|---:|---:|---:|---:|---:|---:|---:|']
        for kind, stats in summary['collision_query_timing']['per_type'].items():
            lines.append(f"| {kind} | {stats['count']} | {stats['failed_count']} | {stats['total_s']:.6f} | "+' | '.join(reference._format_metric(stats[k],6) for k in ('mean','median','min','max'))+' |')
    report_path.write_text(report+'\n'.join(lines)+'\n')
    reference.write_summary_plot(directory/'summary.png',manifest)


def visualize(record, mesh, radius, export=False, show=False, planning_mesh=None):
    import open3d as o3d
    from visualize_antipodal_runs import build_swept_volume
    geometries = []
    for surface, color, wire in ((mesh,[.7,.7,.7],False),(planning_mesh,[.2,.4,1.],True)):
        if surface is None:
            continue
        geometry = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(surface.vertices)),o3d.utility.Vector3iVector(np.asarray(surface.faces)))
        geometry.compute_vertex_normals()
        if wire:
            geometry = o3d.geometry.LineSet.create_from_triangle_mesh(geometry)
        geometry.paint_uniform_color(color); geometries.append(geometry)
    def marker(point,color,size=radius):
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=max(size,1e-4))
        ball.translate(point); ball.paint_uniform_color(color); geometries.append(ball)
    def line(points,color):
        edges = np.column_stack([np.arange(len(points)-1),np.arange(1,len(points))])
        geometry = o3d.geometry.LineSet(o3d.utility.Vector3dVector(points),o3d.utility.Vector2iVector(edges))
        geometry.paint_uniform_color(color); geometries.append(geometry)
    marker(record['start'],[.1,.3,1]); marker(record['end'],[1,.5,.1])
    result = record.get('result') or {}
    initial, path = result.get('initial_trajectory'), result.get('final_trajectory')
    if initial is not None:
        line(initial,[.7,.5,.2])
    if path is not None:
        line(path,[.1,.8,.2]); marker(path[0],[.1,.8,.8]); marker(path[-1],[.8,.8,.1])
        if export:
            output = Path(record.get('path_mesh_destination', Path(record['run_result_json']).parent/'path_mesh.ply'))
            output.parent.mkdir(parents=True,exist_ok=True)
            if not o3d.io.write_triangle_mesh(str(output),build_swept_volume(np.asarray(path),radius)):
                raise OSError(f'could not write {output}')
            record['path_mesh'] = str(output)
    gt = record.get('gt_collision') or {}
    segment = gt.get('first_collision_segment_index')
    title = f"Mesh trial {record['index']}: {record['status']} | blue wire: planning mesh; gray: GT"
    if segment is not None and path is not None:
        line(path[segment:segment+2],[1,0,0])
        center,surface = gt['first_collision_point'],gt['first_collision_mesh_point']
        line([center,surface],[1,0,1]); marker(center,[1,0,0],radius*.15); marker(surface,[1,0,1],radius*.15)
        title += ' | closest points on red segment, not earliest contact'
    if show:
        o3d.visualization.draw_geometries(geometries,window_name=title)
