#!/usr/bin/env python3
"""Replay dataset-frame CSV pairs through the CPU mesh planner.

python baseline_comparison/run_antipodal_mesh.py CONFIG --runs-csv CSV
Run in 3dgs_un. Resolve the extracted mesh and dataset scene_mesh.ply from the YAML model path.
"""
import argparse
from contextlib import ExitStack
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time
import traceback

import numpy as np
import yaml

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_antipodal_svr as reference
from baseline_comparison.run_antipodal_octomap import read_yaml, normalize_output, execute_trial
from baseline_comparison.helpers.mesh_test import load_mesh_config
from baseline_comparison.helpers.mesh_benchmark import (Observations, positive_float, read_reference_runs, write_json,
                                                        summarize, write_reports, visualize)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_mesh_paths(config, mesh_override=None, gt_override=None):
    """Resolve model exports and dataset GT without loading model weights or geometry."""
    if (mesh_override is None or gt_override is None) and not config.model_path:
        raise ValueError('model.model_path is required for automatic mesh paths; otherwise supply --mesh and --gt-mesh')
    model = Path(config.model_path) if config.model_path else None
    if mesh_override is not None:
        planning_mesh = Path(mesh_override).expanduser().resolve()
    else:
        mesh_root = model/'mesh'
        if config.iteration > 0:
            folder = mesh_root/f'iter{config.iteration:06d}'
        elif (mesh_root/'latest').is_dir():
            folder = mesh_root/'latest'
        else:
            versions = [(int(p.name[4:]), p) for p in mesh_root.glob('iter*')
                        if p.is_dir() and re.fullmatch(r'iter\d+', p.name)]
            if not versions:
                raise ValueError(f'no extracted mesh directory under {mesh_root}; extract a mesh or supply --mesh')
            folder = max(versions, key=lambda item: item[0])[1]
        candidates = sorted(p for p in folder.glob('*.ply') if p.is_file())
        if len(candidates) != 1:
            raise ValueError(f'expected one extracted PLY mesh in {folder}, found {len(candidates)}: '
                             f'{[p.name for p in candidates]}; supply --mesh to select a file')
        planning_mesh = candidates[0].resolve()
    if gt_override is not None:
        gt_mesh = Path(gt_override).expanduser().resolve()
    else:
        model_config = model/'config.yaml'
        data = read_yaml(model_config).get('data')
        source = data.get('source_path') if isinstance(data, dict) else None
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f'missing data.source_path in {model_config}')
        dataset = Path(source).expanduser()
        if not dataset.is_absolute():
            dataset = PROJECT_ROOT/dataset
        gt_mesh = (dataset/'scene_mesh.ply').resolve()
    for label, path in (('collision mesh', planning_mesh), ('GT mesh', gt_mesh)):
        if not path.is_file():
            raise ValueError(f'{label} not found: {path}')
    return planning_mesh, gt_mesh


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--runs-csv', type=Path, required=True)
    parser.add_argument('--mesh', type=Path, help='override the extracted collision mesh under model.model_path/mesh')
    parser.add_argument('--gt-mesh', type=Path, help="override the dataset's scene_mesh.ply")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--endpoint-tolerance', type=positive_float, default=.001)
    for flag in ('visualize','debug','export-path-mesh','log-collision-queries','fail-fast','dry-run'):
        parser.add_argument('--'+flag, action='store_true')
    args = parser.parse_args(argv)
    try:
        args.config = args.config.expanduser().resolve()
        args.source = read_reference_runs(args.runs_csv)
        config = load_mesh_config(args.config)
        if args.seed < 0:
            raise ValueError('seed must be nonnegative')
        planning_mesh, gt_mesh = resolve_mesh_paths(config, args.mesh, args.gt_mesh)
        args.settings = dict(project_root=str(PROJECT_ROOT), mesh_script=str(PROJECT_ROOT/'baseline_comparison/helpers/mesh_test.py'),
                             config=str(args.config), original_config=read_yaml(args.config),
                             config_sha256=file_hash(args.config), planning_mesh_path=str(planning_mesh),
                             planning_mesh_sha256=file_hash(planning_mesh), mesh_path=str(gt_mesh),
                             gt_mesh_sha256=file_hash(gt_mesh), robot_radius=config.robot_radius,
                             model_path=config.model_path,
                             planning_mesh_source='override' if args.mesh else 'model_path',
                             gt_mesh_source='override' if args.gt_mesh else 'dataset_scene_mesh',
                             endpoint_tolerance_m=args.endpoint_tolerance, seed=args.seed,
                             log_collision_queries=args.log_collision_queries, coordinate_frame='dataset',
                             collision_mode='mesh', collision_backend='numpy_float64_rtree',
                             planner=config.planner, effective_planner_config=vars(config),
                             planning_resolution=config.step, resolution_source='planning.step',
                             collision_check_resolution=config.collision_check_resolution,
                             mesh_chunk_size=config.conservativeness_mesh_chunk_size,
                             configured_gt_backend=config.conservativeness_gt_backend)
    except (ValueError, TypeError, KeyError, OSError, yaml.YAMLError, csv.Error, argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    if args.output_dir is None:
        args.output_dir = Path('antipodal_runs')/f'{args.config.stem}_mesh_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    args.output_dir = args.output_dir.expanduser().resolve()
    return args


def effective_config(settings, directory):
    config = copy.deepcopy(settings['original_config'])
    model_path = settings['effective_planner_config'].get('model_path')
    if model_path:
        config.setdefault('model',{})['model_path'] = model_path
    config.setdefault('visualization',{})['path_mesh_output'] = str(directory/'path_mesh.ply')
    return config


def invoke_native(request, observations):
    settings = request['settings']
    script = settings['mesh_script']
    command = [script, request['effective_config'], '--mesh', settings['planning_mesh_path'],
               '--seed', str(settings['seed']),
               '--waypoint', *[format(float(v),'.17g') for v in request['start']],
               '--waypoint', *[format(float(v),'.17g') for v in request['end']],
               '--no-visualize', '--no-path-mesh-export', '--run-result-json', request['raw_path']]
    with ExitStack() as stack:
        stack.callback(setattr,sys,'argv',sys.argv)
        sys.argv = command
        with observations.instrument():
            try:
                runpy.run_path(script,run_name='__main__')
            except SystemExit as error:
                if error.code not in (None,0,1):
                    raise RuntimeError(f'mesh entrypoint exited with status {error.code}') from error


def run_worker(request_path):
    request=json.loads(Path(request_path).read_text()); settings=request['settings']
    result={'schema_version':1,'method':'mesh','status':'process_error','coordinate_frame':'dataset',
            'requested_start':request['start'],'requested_end':request['end'],
            'source_row':request['source_row'],'source_index':request.get('source_index'),
            'effective_config':request['effective_config'],'final_trajectory':None,
            'final_trajectory_source':None,'final_trajectory_point_count':0,'final_path_length_m':None,
            'planning_runtime_s':None,'optimizer_runtime_s':None,'optimization_attempted':False,
            'optimization_accepted':False,'endpoint_match':False,'raw_output_json':None,
            'collision_query_timing':{'enabled':settings['log_collision_queries']}}
    observer=Observations(result,profile=settings['log_collision_queries'])
    started=time.perf_counter()
    try:
        invoke_native(request,observer)
        raw=json.loads(Path(request['raw_path']).read_text())
        result['raw_output_json']=request['raw_path']
        if raw.get('status') == 'process_error':
            result.update(raw)
        else:
            result.update(normalize_output(raw,request))
    except Exception as error:
        result.update(status='process_error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        print(result['traceback'],file=sys.stderr)
    finally:
        result['worker_runtime_s']=time.perf_counter()-started
        if settings['log_collision_queries']:
            try:
                result['collision_query_timing']=observer.save(Path(request['result_path']).parent/'collision_queries.csv')
            except Exception as error:
                result.update(status='process_error',error=f'query log: {error}',final_trajectory=None,
                              final_trajectory_source=None,final_trajectory_point_count=0,final_path_length_m=None,
                              endpoint_match=False,optimization_accepted=False)
        write_json(request['result_path'],result)
    return int(result['status']=='process_error')


def run_automation(args):
    directory=args.output_dir
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f'output directory must be empty: {directory}')
    directory.mkdir(parents=True,exist_ok=True)
    source=args.source; settings=args.settings
    (directory/'source_runs.csv').write_bytes(source['content'])
    (directory/'source_config.yaml').write_bytes(args.config.read_bytes())
    manifest={'schema_version':4,'method':'mesh','created_at':datetime.now(timezone.utc).isoformat(),
              'config':str(args.config),'settings':settings,'seed':args.seed,'dry_run':args.dry_run,
              'iterations_requested':source['row_count'],'runs':[], 'log_collision_queries':args.log_collision_queries,
              'source_csv':{k:source[k] for k in ('path','sha256','row_count')}}
    manifest['source_csv']['snapshot_path']=str(directory/'source_runs.csv')
    manifest_path=directory/'manifest.json'
    mesh=checker=planning_display_mesh=None
    gt={'status':'skipped_dry_run' if args.dry_run else 'success','method':'continuous_capsule_triangle',
        'backend':'numpy_float64_rtree','mesh_path':settings['mesh_path'],'chunk_size':settings['mesh_chunk_size'],
        'checker_source':'robot_collision/swept_mesh_collision.py',
        'checker_sha256':hashlib.sha256((PROJECT_ROOT/'robot_collision/swept_mesh_collision.py').read_bytes()).hexdigest()}
    if not args.dry_run:
        started=time.perf_counter()
        try:
            from robot_collision.conservativeness import load_ground_truth_mesh
            from robot_collision.swept_mesh_collision import SweptMeshCollisionChecker
            mesh=load_ground_truth_mesh(settings['mesh_path'])
            checker=SweptMeshCollisionChecker(mesh,chunk_size=settings['mesh_chunk_size'])
        except Exception as error:
            gt.update(status='error',error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc())
        gt['initialization_runtime_s']=time.perf_counter()-started
    if not args.dry_run and (args.visualize or args.debug):
        try:
            from robot_collision.conservativeness import load_ground_truth_mesh
            planning_display_mesh=load_ground_truth_mesh(settings['planning_mesh_path'])
        except Exception as error:
            manifest['planning_mesh_visualization_error']=str(error)
    manifest['gt_audit']=gt
    write_json(manifest_path,manifest)
    for index,pair in enumerate(source['rows']):
        trial=directory/f'run_{index:04d}'; trial.mkdir()
        effective_path=trial/'effective_config.yaml'
        effective_path.write_text(yaml.safe_dump(effective_config(settings,trial),sort_keys=False))
        request=dict(pair,settings=settings,effective_config=str(effective_path),result_path=str(trial/'result.json'),raw_path=str(trial/'mesh_output.json'))
        request_path=trial/'request.json'; write_json(request_path,request)
        command=[sys.executable,str(Path(__file__).resolve()),'--worker-request',str(request_path)]
        record=dict(pair,index=index,status='dry_run' if args.dry_run else 'running',command=command,
                    effective_config=str(effective_path),run_result_json=request['result_path'],gt_collision=None)
        manifest['runs'].append(record); write_json(manifest_path,manifest)
        print(f'[Mesh {index+1}/{source["row_count"]}] {pair["start"]} -> {pair["end"]}',flush=True)
        if not args.dry_run:
            record.update(execute_trial(command,trial/'run.log',Path(request['result_path'])))
            result=record.get('result')
            if record['status']=='success':
                started=time.perf_counter()
                try:
                    if checker is None:
                        raise RuntimeError('GT checker unavailable: '+gt.get('error','initialization failed'))
                    audit=checker.audit_path(result['final_trajectory'],result['effective_robot_radius'])
                    audit['evaluation_runtime_s']=time.perf_counter()-started
                    record['gt_collision']=audit
                except Exception as error:
                    record['gt_audit_error']=f'{type(error).__name__}: {error}'
                    gt.update(status='error',error='one or more trajectory audits failed; see runs')
                record['gt_audit_runtime_s']=time.perf_counter()-started
            if result is not None:
                result['gt_collision']=record['gt_collision']
                if record.get('gt_audit_error'):result['gt_audit_error']=record['gt_audit_error']
                write_json(request['result_path'],result)
            show=args.visualize or (args.debug and record['status']!='success')
            if show or args.export_path_mesh:
                try:
                    visualize(record,mesh,(result or {}).get('effective_robot_radius',settings['robot_radius']),args.export_path_mesh,show,planning_mesh=planning_display_mesh)
                except Exception as error:
                    record['visualization_error']=str(error)
        write_json(manifest_path,manifest)
        if args.fail_fast and record['status'] not in {'success','dry_run'}:
            break
    manifest['iterations_completed']=len(manifest['runs'])
    manifest['failed_runs']=sum(r['status'] not in {'success','dry_run'} for r in manifest['runs'])
    manifest['summary']=summarize(manifest)
    manifest['successful_runs']=manifest['summary']['successful_runs']
    for key in ('audited_trajectories','collision_free_trajectories','collision_free_rate'):
        gt[key]=manifest['summary'][key]
    manifest['reports']={k:str(directory/v) for k,v in [('csv','runs.csv'),('markdown','report.md'),('plot','summary.png')]}
    write_json(manifest_path,manifest)
    try:
        write_reports(directory,manifest)
    except Exception as error:
        manifest['report_error']=f'{type(error).__name__}: {error}'
        print(manifest['report_error'],file=sys.stderr)
    write_json(manifest_path,manifest)
    return int(bool(manifest['failed_runs'] or gt['status']=='error' or manifest.get('report_error') or manifest.get('planning_mesh_visualization_error') or
                    any(r.get('visualization_error') for r in manifest['runs'])))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='--worker-request':
        parser = argparse.ArgumentParser(description='Internal CPU mesh worker')
        parser.add_argument('--worker-request',type=Path,required=True)
        return run_worker(parser.parse_args(argv).worker_request)
    return run_automation(parse_args(argv))


if __name__=='__main__':
    raise SystemExit(main())
