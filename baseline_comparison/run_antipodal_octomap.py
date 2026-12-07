#!/usr/bin/env python3
"""Replay reference CSV pairs through run_octomap_baseline.py using pyoctomap and FCL sphere collision checks.

Run in the 3dgs_un Conda environment. Input/output coordinates are dataset meters.
Example: python baseline_comparison/run_antipodal_octomap.py cfg/planning/stonehenge.yaml --runs-csv path/to/runs.csv
"""
import argparse
from contextlib import ExitStack
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_antipodal_svr as reference
from robot_collision.planning_config import load_planning_config
from baseline_comparison.helpers.octree_benchmark import (Observations, positive_float, read_reference_runs, write_json,
                                                          summarize, write_reports, visualize)


def read_yaml(path):
    value = yaml.safe_load(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f'expected a YAML mapping: {path}')
    return value


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('--runs-csv',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--mesh',type=Path)
    parser.add_argument('--endpoint-tolerance',type=positive_float,default=.001)
    for flag in ('visualize','debug','export-path-mesh','log-collision-queries','fail-fast','dry-run'):
        parser.add_argument('--'+flag,action='store_true')
    args=parser.parse_args(argv)
    try:
        args.config=args.config.expanduser().resolve()
        args.runs_csv=args.runs_csv.expanduser().resolve()
        args.source=read_reference_runs(args.runs_csv)
        if args.seed<0:
            raise ValueError('--seed must be nonnegative')
        planning=load_planning_config(args.config)
        original=read_yaml(args.config)
        robot_radius=positive_float(planning.robot_radius)
        model=Path(planning.model_path).resolve()
        if not (model/'config.yaml').is_file():
            raise ValueError(f'missing raster model config: {model / "config.yaml"}')
        source=Path(read_yaml(model/'config.yaml')['data']['source_path']).expanduser()
        if not source.is_absolute():
            source=PROJECT_ROOT/source
        mesh=args.mesh.expanduser().resolve() if args.mesh else (source/'scene_mesh.ply').resolve()
        args.settings={'project_root':str(PROJECT_ROOT),'octomap_script':str(PROJECT_ROOT/'baseline_comparison/run_octomap_baseline.py'),
                       'config':str(args.config),'original_config':original,
                       'config_sha256':hashlib.sha256(args.config.read_bytes()).hexdigest(),
                       'model_path':str(model),'mesh_path':str(mesh),'robot_radius':robot_radius,
                       'endpoint_tolerance_m':args.endpoint_tolerance,'seed':args.seed,
                       'log_collision_queries':args.log_collision_queries,
                       'collision_mode':'octomap','octomap_backend':'pyoctomap',
                       'collision_checker':'python-fcl','motion_validation':'sampled',
                       'coordinate_frame':'dataset','planner':planning.planner,
                       'collision_check_resolution':planning.collision_check_resolution,
                       'mesh_chunk_size':planning.conservativeness_mesh_chunk_size,
                       'configured_gt_backend':planning.conservativeness_gt_backend}
    except (ValueError,TypeError,KeyError,OSError,yaml.YAMLError,csv.Error,argparse.ArgumentTypeError) as error:
        parser.error(str(error))
    if args.output_dir is None:
        args.output_dir=Path('antipodal_runs')/f'{args.config.stem}_octree_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    args.output_dir=args.output_dir.expanduser().resolve()
    return args


def effective_config(settings, directory):
    cfg=copy.deepcopy(settings['original_config'])
    cfg.setdefault('model',{})['model_path']=settings['model_path']
    cfg.setdefault('collision',{}).update(mode='octomap',octomap_backend='pyoctomap')
    cfg.setdefault('planning',{})['output']=str(directory/'octomap.bt')
    cfg.setdefault('visualization',{})['path_mesh_output']=str(directory/'native_path_mesh.ply')
    cfg.setdefault('spherical_render',{})['save_passed_alpha_dir']=str(directory/'passed_alpha')
    cfg.setdefault('trajectory_optimization',{})['initial_collision_alpha_dir']=str(directory/'initial_collision_alpha')
    cfg.setdefault('conservativeness',{})['output_prefix']=str(directory/'conservativeness')
    return cfg


def normalize_output(raw, request):
    if not isinstance(raw,dict) or raw.get('status') not in {'success','planning_failed'}:
        raise ValueError('invalid native run status')
    result=copy.deepcopy(raw)
    for key in ('planning_runtime_s','optimizer_runtime_s'):
        value=result.get(key)
        if value is not None and (not np.isfinite(float(value)) or float(value)<0):
            raise ValueError(f'invalid {key}')
    result.update(endpoint_match=False,endpoint_tolerance_m=request['settings']['endpoint_tolerance_m'])
    if raw['status']=='success':
        points=np.asarray(raw.get('final_trajectory'),dtype=np.float64)
        if points.ndim!=2 or points.shape[1:]!=(3,) or len(points)<2 or not np.isfinite(points).all():
            raise ValueError('successful native trajectory must be finite N x 3 with N >= 2')
        positive_float(raw['effective_robot_radius']); positive_float(raw['planning_resolution'])
        spacing=raw.get('collision_check_resolution')
        if spacing is not None:
            positive_float(spacing)
        errors=np.linalg.norm(points[[0,-1]]-np.asarray([request['start'],request['end']]),axis=1)
        result.update(final_trajectory=points.tolist(),final_trajectory_point_count=len(points),
                      final_path_length_m=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()),
                      actual_start=points[0].tolist(),actual_end=points[-1].tolist(),
                      start_error_m=float(errors[0]),end_error_m=float(errors[1]),
                      endpoint_match=bool(errors.max()<=result['endpoint_tolerance_m']))
    elif raw.get('final_trajectory') is not None:
        raise ValueError('failed native run must not contain a final trajectory')
    return result


def invoke_native(request, observations):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('SVRaster model loading requires CUDA; use --dry-run without a GPU')
    from robot_collision import setup, checkers
    if not checkers.HAS_OCTOMAP:
        raise ImportError('octree baseline requires pyoctomap in the 3dgs_un environment')
    torch.manual_seed(request['settings']['seed'])
    np.random.seed(request['settings']['seed'] % (2**32))
    observations.synchronize=torch.cuda.synchronize
    script=request['settings']['octomap_script']
    args=[script,request['effective_config'],'--waypoint',*[format(float(x),'.17g') for x in request['start']],
          '--waypoint',*[format(float(x),'.17g') for x in request['end']],
          '--no-visualize','--no-path-mesh-export','--run-result-json',request['raw_path']]
    with ExitStack() as stack:
        old_argv=sys.argv; old_cwd=Path.cwd()
        stack.callback(setattr,sys,'argv',old_argv)
        stack.callback(os.chdir,old_cwd)
        sys.argv=args
        os.chdir(request['settings']['project_root'])
        with observations.instrument(setup,checkers.OctoMapWrapper):
            try:
                runpy.run_path(script,run_name='__main__')
            except SystemExit as error:
                if error.code not in (None,0):
                    raise RuntimeError(f'native entrypoint exited with status {error.code}') from error


def run_worker(request_path):
    request=json.loads(Path(request_path).read_text()); settings=request['settings']
    result={'schema_version':1,'method':'octree','status':'process_error','coordinate_frame':'dataset',
            'octomap_backend':'pyoctomap','collision_checker':'python-fcl','motion_validation':'sampled',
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
        result.update(normalize_output(raw,request))
        result['raw_output_json']=request['raw_path']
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


def execute_trial(command, log_path, result_path):
    started=time.perf_counter(); result=None; code=None; error=None
    try:
        with log_path.open('w') as stream:
            code=subprocess.run(command,cwd=result_path.parent,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
        try:
            result=json.loads(result_path.read_text())
            if not isinstance(result,dict) or result.get('status') not in {'success','planning_failed','process_error'}:
                raise ValueError('invalid worker status')
            if result['status']=='success':
                request=json.loads((result_path.parent/'request.json').read_text())
                normalize_output(result,request)
            elif result.get('final_trajectory') is not None:
                raise ValueError('failed worker contains a trajectory')
        except (ValueError,TypeError,KeyError,OSError,argparse.ArgumentTypeError) as exc:
            result=None; error=f'{type(exc).__name__}: {exc}'
        status='process_error' if code else 'result_error' if result is None else result['status']
        if code and result is not None and result['status']=='success':
            result=None; error='nonzero child exit invalidates its success result'
    except OSError as exc:
        status='process_error'; error=str(exc)
    return {'status':status,'result':result,'returncode':code,'result_error':error,
            'duration_s':time.perf_counter()-started,'log':str(log_path)}


def run_automation(args):
    directory=args.output_dir
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise ValueError(f'output directory must be empty: {directory}')
    directory.mkdir(parents=True,exist_ok=True)
    source=args.source; settings=args.settings
    (directory/'source_runs.csv').write_bytes(source['content'])
    (directory/'source_config.yaml').write_bytes(args.config.read_bytes())
    manifest={'schema_version':4,'method':'octree',
              'collision_checker':'python-fcl','motion_validation':'sampled','created_at':datetime.now(timezone.utc).isoformat(),
              'config':str(args.config),'settings':settings,'seed':args.seed,'dry_run':args.dry_run,
              'iterations_requested':source['row_count'],'runs':[], 'log_collision_queries':args.log_collision_queries,
              'source_csv':{k:source[k] for k in ('path','sha256','row_count')}}
    manifest['source_csv']['snapshot_path']=str(directory/'source_runs.csv')
    manifest_path=directory/'manifest.json'
    mesh=checker=None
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
    manifest['gt_audit']=gt
    write_json(manifest_path,manifest)
    for index,pair in enumerate(source['rows']):
        trial=directory/f'run_{index:04d}'; trial.mkdir()
        effective_path=trial/'effective_config.yaml'
        effective_path.write_text(yaml.safe_dump(effective_config(settings,trial),sort_keys=False))
        request=dict(pair,settings=settings,effective_config=str(effective_path),result_path=str(trial/'result.json'),raw_path=str(trial/'octomap_output.json'))
        request_path=trial/'request.json'; write_json(request_path,request)
        command=[sys.executable,str(Path(__file__).resolve()),'--worker-request',str(request_path)]
        record=dict(pair,index=index,status='dry_run' if args.dry_run else 'running',command=command,
                    effective_config=str(effective_path),run_result_json=request['result_path'],gt_collision=None)
        manifest['runs'].append(record); write_json(manifest_path,manifest)
        print(f'[Octree {index+1}/{source["row_count"]}] {pair["start"]} -> {pair["end"]}',flush=True)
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
                    visualize(record,mesh,(result or {}).get('effective_robot_radius',settings['robot_radius']),args.export_path_mesh,show)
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
    return int(bool(manifest['failed_runs'] or gt['status']=='error' or manifest.get('report_error') or
                    any(r.get('visualization_error') for r in manifest['runs'])))


def main(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0]=='--worker-request':
        parser=argparse.ArgumentParser(description='Internal isolated octree worker')
        parser.add_argument('--worker-request',type=Path,required=True)
        return run_worker(parser.parse_args(argv).worker_request)
    args=parse_args(argv)
    if not args.dry_run:
        if importlib.util.find_spec('pyoctomap') is None:
            print('Octree planning requires pyoctomap in the 3dgs_un environment',file=sys.stderr); return 1
        if importlib.util.find_spec('fcl') is None:
            print('Octree planning requires python-fcl; install with '
                  '`conda run -n 3dgs_un python -m pip install python-fcl`',file=sys.stderr); return 1
        import torch
        if not torch.cuda.is_available():
            print('SVRaster model loading requires CUDA; use --dry-run without a GPU',file=sys.stderr); return 1
    return run_automation(args)


if __name__=='__main__':
    raise SystemExit(main())
