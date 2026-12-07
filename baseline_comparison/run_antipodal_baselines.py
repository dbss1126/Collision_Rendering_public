#!/usr/bin/env python3
"""Run ours first, then five CSV-replay baselines for every scene.

Examples (from any working directory):
    conda run -n 3dgs_un python baseline_comparison/run_antipodal_baselines.py --dry-run
    conda run -n 3dgs_un python baseline_comparison/run_antipodal_baselines.py

Order per scene: ours, octree, mesh, SplatPlan, NeRFNav, CATNIPS.
Scenes: forest, pavilion, statues, stonehenge. Model selections are pinned.
--dry-run prints commands only; --validate-runs executes runner dry runs.
Ordinary failures do not stop subsequent independent jobs. Ctrl+C stops descendants.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import time

# Run as a script from this folder: make the project importable.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
SCENES = ["forest", "pavilion", "statues", "stonehenge"]
METHODS = ["ours"]
# METHODS = ["ours", "octree", "mesh", "splatnav", "nerfnav", "catnips"]
METHODS = ["ours"]
SAMPLING = {"forest": ([0, .3, 0], 2.5), "pavilion": ([0, 2, 0], 5),
            "statues": ([0, .4, 0], 2.7), "stonehenge": ([-.59, .5, .46], 5)}
MODEL_STAMPS = {
    "forest": ("2026-09-08_155643", "2026-09-08_202322"),
    "pavilion": ("2026-09-08_172243", "2026-09-09_132357"),
    "statues": ("2026-09-07_194950", "2026-10-13_195431"),
    "stonehenge": ("2026-09-08_161602", "2026-09-09_124045"),
}


def _now():
    return datetime.now(timezone.utc).isoformat()


def select_latest(parent: Path, filename: str, *, prefix="", model=False) -> Path:
    """Select by a parsed directory timestamp, ignoring incomplete directories."""
    formats = ("%Y-%m-%d_%H%M%S", "%Y-%m-%d_%H%M%S_%f") if model else ("%Y%m%d_%H%M%S", "%Y%m%d_%H%M%S_%f")
    candidates = []
    if parent.is_dir():
        for directory in parent.iterdir():
            if not directory.is_dir() or not directory.name.startswith(prefix):
                continue
            stamp = directory.name[len(prefix):]
            parsed = None
            for fmt in formats:
                try:
                    value = datetime.strptime(stamp, fmt)
                    # strptime accepts some unpadded fields; require canonical names.
                    if value.strftime(fmt) == stamp:
                        parsed = value
                        break
                except ValueError:
                    continue
            path = directory / filename
            if parsed is not None and path.is_file():
                candidates.append((parsed, directory.name, path))
    if not candidates:
        raise ValueError(f"No timestamp-named {prefix or 'model '}directory containing {filename} under {parent}")
    return max(candidates)[2].resolve()


def discover_environments(conda: str) -> set[str]:
    result = subprocess.run([conda, "env", "list", "--json"], capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    return {Path(path).name for path in data["envs"] if Path(path).is_dir()}


def build_jobs(root: Path, output_dir: Path, validate_runs=False):
    """Freeze configurations and future reference destinations before launching any stage."""
    import hashlib
    root, output_dir = root.resolve(), output_dir.expanduser().resolve()
    errors=[]
    conda=shutil.which("conda") or shutil.which(os.environ.get("CONDA_EXE", ""))
    if not conda:
        errors.append("Conda executable not found on PATH or CONDA_EXE")
    else:
        try:
            environments=discover_environments(conda)
            for env in ("3dgs_un", "splatnav", "catnips"):
                if env not in environments:
                    errors.append(f"Conda environment not found: {env}")
        except (OSError,subprocess.SubprocessError,ValueError,KeyError,TypeError) as error:
            errors.append(f"Cannot inspect Conda environments: {error}")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        errors.append(f"Output destination must be empty: {output_dir}")
    jobs=[]
    for scene in SCENES:
        planning=root/"cfg"/"planning"/f"{scene}.yaml"
        if not planning.is_file():
            errors.append(f"Planning YAML not found: {planning}")
        reference_csv=output_dir/scene/"ours"/"runs.csv"
        for method in METHODS:
            native=method in {"ours", "octree", "mesh"}
            environment="3dgs_un" if native else "catnips" if method=="catnips" else "splatnav"
            cwd=root if native else root.parent/"Baseline"/("catnips/catnips" if method=="catnips" else "splatnav")
            runner={"ours":"run_antipodal_svr.py",
                    "octree":"baseline_comparison/run_antipodal_octomap.py",
                    "mesh":"baseline_comparison/run_antipodal_mesh.py",
                    "splatnav":"run_antipodal_splatplan.py", "nerfnav":"run_antipodal_nerfnav.py",
                    "catnips":"run_antipodal_catnips.py"}[method]
            script=cwd/runner
            if not script.is_file():errors.append(f"Runner not found: {script}")
            model_config=None
            child_output=output_dir/scene/method
            command=[conda or "conda", "run", "--no-capture-output", "-n", environment,
                     "python", str(script), str(planning)]
            if method=="ours":
                center,radius=SAMPLING[scene]
                command += ["--shape","circle","--center",*[str(v) for v in center],
                            "--normal","0","1","0","--radius",str(radius),"--iterations","20"]
            else:
                command += ["--runs-csv",str(reference_csv)]
            if not native:
                model_type="splatfacto" if method=="splatnav" else "nerfacto"
                stamp=MODEL_STAMPS[scene][0 if method=="splatnav" else 1]
                model_config=(cwd/"outputs"/scene/model_type/stamp/"config.yml").resolve()
                if not model_config.is_file():errors.append(f"Pinned model config not found: {model_config}")
                transforms=model_config.parent/"dataparser_transforms.json"
                if not transforms.is_file():errors.append(f"Model transforms not found: {transforms}")
                else:
                    try:
                        import numpy as np
                        t=json.loads(transforms.read_text())
                        matrix=np.asarray(t['transform'],dtype=float)
                        if matrix.shape not in {(3,4),(4,4)} or not np.isfinite(matrix).all():
                            raise ValueError('expected finite 3x4 or 4x4 matrix')
                        if not np.allclose(matrix[:3,:3].T@matrix[:3,:3],np.eye(3),atol=1e-5):
                            raise ValueError('non-orthonormal rotation')
                        if not np.isfinite(float(t.get('scale',1))) or float(t.get('scale',1))<=0:
                            raise ValueError('nonpositive/nonfinite scale')
                    except (ValueError,TypeError,KeyError,OSError) as error:
                        errors.append(f"Invalid transforms {transforms}: {error}")
                command += ["--gsplat-config" if method=="splatnav" else "--nerf-config",str(model_config),
                            "--voxel-resolution","200"]
            command += ["--seed","0","--output-dir",str(child_output)]
            if validate_runs:command.append("--dry-run")
            jobs.append({"method":method,"scene":scene,"environment":environment,"cwd":str(cwd),
                         "command":command,"planning_config":str(planning),
                         "planning_config_sha256":hashlib.sha256(planning.read_bytes()).hexdigest() if planning.is_file() else None,
                         "runs_csv":str(reference_csv),"source_csv_sha256":None,
                         "model_config":str(model_config) if model_config else None,
                         "model_config_sha256":hashlib.sha256(model_config.read_bytes()).hexdigest() if model_config and model_config.is_file() else None,
                         "output_dir":str(child_output),"log":str(output_dir/"logs"/f"{scene}_{method}.log"),
                         "reports":{},"validate_runs":validate_runs,"status":"pending","started_at":None,
                         "finished_at":None,"duration_s":None,"exit_code":None,"error":None})
    if errors:raise ValueError("Preflight failed:\n"+"\n".join(f"- {e}" for e in errors))
    return jobs


def validate_reference(path):
    from baseline_comparison.helpers.octree_benchmark import read_reference_runs
    source=read_reference_runs(path)
    if source['row_count']!=20:
        raise ValueError(f"reference CSV must contain 20 rows, found {source['row_count']}: {path}")
    return source['sha256']


def validate_artifacts(job):
    output=Path(job['output_dir'])
    names={'manifest':'manifest.json','csv':'runs.csv','markdown':'report.md','plot':'summary.png'}
    missing=[name for name in names.values() if not (output/name).is_file()]
    if missing:raise ValueError(f"missing runner artifacts: {missing}")
    manifest=json.loads((output/'manifest.json').read_text())
    job['reports']={key:str(output/name) for key,name in names.items()}
    if bool(manifest.get('dry_run'))!=job['validate_runs']:
        raise ValueError('runner dry-run status does not match launcher mode')
    if job['method']!='ours':
        source=manifest.get('source_csv',{})
        if source.get('sha256')!=job['source_csv_sha256'] or source.get('row_count')!=20:
            raise ValueError('baseline CSV provenance does not match the new reference batch')


def print_jobs(jobs):
    for index, job in enumerate(jobs, 1):
        print(f"[{index}/{len(jobs)}] {job['method']} / {job['scene']} (Conda: {job['environment']})")
        print(f"  cwd: {job['cwd']}")
        print(f"  {shlex.join(job['command'])}")


def _save_progress(output_dir, manifest):
    manifest["updated_at"] = _now()
    manifest["successful_jobs"] = sum(job["status"] == "success" for job in manifest["jobs"])
    manifest["failed_jobs"] = sum(job["status"] in {"failed", "skipped"} for job in manifest["jobs"])
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_dir / "manifest.json")
    fields = ["method", "scene", "environment", "status", "exit_code", "started_at", "finished_at",
              "duration_s", "cwd", "planning_config", "planning_config_sha256", "runs_csv", "source_csv_sha256",
              "model_config", "model_config_sha256", "output_dir", "log", "reports", "command", "error"]
    temporary = output_dir / "summary.csv.tmp"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for job in manifest["jobs"]:
            writer.writerow({key: shlex.join(job[key]) if key=="command" else json.dumps(job[key]) if key=="reports" else job.get(key) for key in fields})
    temporary.replace(output_dir / "summary.csv")
    lines=["# Antipodal six-method suite", "", "Each scene runs ours first; all five baselines replay its complete CSV.", "",
           "| Scene | Method | Environment | Status | Exit | Report |", "|---|---|---|---|---:|---|"]
    for job in manifest['jobs']:
        report=job.get('reports',{}).get('markdown')
        link=f"[report]({report})" if report else "n/a"
        lines.append(f"| {job['scene']} | {job['method']} | {job['environment']} | {job['status']} | {job['exit_code']} | {link} |")
    (output_dir/'report.md').write_text('\n'.join(lines)+'\n')


def _stop_process_group(process):
    """Terminate the Conda wrapper and its descendants after an interruption."""
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for sig, timeout in ((signal.SIGINT, 3.), (signal.SIGTERM, 3.), (signal.SIGKILL, 1.)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                process.poll()  # Reap the wrapper so its zombie cannot keep the group alive.
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(.05)
            else:
                continue
            break
        process.wait(timeout=2)
    finally:
        signal.signal(signal.SIGINT, previous)


def execute_job(job):
    """Tee combined output, keeping the process group separate from the launcher."""
    log_path = Path(job["log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"cwd: {job['cwd']}\ncommand: {shlex.join(job['command'])}\n\n")
        log.flush()
        process = None
        try:
            process = subprocess.Popen(job["command"], cwd=job["cwd"], stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1,
                                       env={**os.environ, "PYTHONUNBUFFERED": "1"},
                                       start_new_session=True)
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return process.wait()
        except BaseException:
            if process is not None:
                try:
                    _stop_process_group(process)
                except (OSError, subprocess.SubprocessError) as error:
                    # Preserve the original interrupt so the batch cannot continue.
                    print(f"[Baseline][ERROR] Process cleanup failed: {error}", file=sys.stderr)
            raise
        finally:
            if process is not None and process.stdout is not None:
                process.stdout.close()


def run_jobs(jobs, output_dir):
    output_dir = Path(output_dir)
    # Recheck before writing, in case the destination changed after preflight.
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError(f"Output destination must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "created_at": _now(), "status": "running", "jobs": jobs}
    _save_progress(output_dir, manifest)
    interrupted = False
    references = {}
    try:
        for index, job in enumerate(jobs, 1):
            print(f"\n[Baseline {index}/{len(jobs)}] {job['method']} / {job['scene']}", flush=True)
            if job['method']!='ours':
                reference=references.get(job['scene'])
                if not reference:
                    job.update(status='skipped',error='reference did not produce a complete valid 20-row CSV',finished_at=_now())
                    _save_progress(output_dir,manifest)
                    continue
                try:
                    if validate_reference(Path(job['runs_csv']))!=reference:
                        raise ValueError('reference CSV changed after its stage completed')
                    job['source_csv_sha256']=reference
                except (ValueError,OSError,TypeError,csv.Error) as error:
                    job.update(status='skipped',error=str(error),finished_at=_now())
                    _save_progress(output_dir,manifest)
                    continue
            started = time.monotonic()
            job.update(status="running", started_at=_now())
            _save_progress(output_dir, manifest)
            try:
                code = execute_job(job)
                job.update(exit_code=code, status="success" if code == 0 else "failed")
                if job['method']=='ours':
                    try:
                        references[job['scene']]=validate_reference(Path(job['runs_csv']))
                        job['source_csv_sha256']=references[job['scene']]
                    except (ValueError,OSError,TypeError,csv.Error) as error:
                        job.update(status='failed',error=str(error))
                try:
                    validate_artifacts(job)
                except (ValueError,OSError,TypeError,KeyError) as error:
                    job.update(status='failed',error=str(error))
            except KeyboardInterrupt:
                job.update(exit_code=130, status="interrupted", error="Interrupted by user")
                raise
            except (OSError, subprocess.SubprocessError) as error:
                job.update(exit_code=1, status="failed", error=str(error))
                print(f"[Baseline][ERROR] {error}", flush=True)
                # Include launch/I/O failures in the job log when writable.
                try:
                    with Path(job["log"]).open("a", encoding="utf-8") as log:
                        log.write(f"\n[Launcher error] {error}\n")
                except OSError:
                    pass
            finally:
                job.update(finished_at=_now(), duration_s=time.monotonic() - started)
                _save_progress(output_dir, manifest)
    except KeyboardInterrupt:
        interrupted = True
        for job in jobs:
            if job["status"] == "pending":
                job["status"] = "not_run"
            elif job["status"] == "running":
                job.update(status="interrupted", exit_code=130, error="Interrupted by user", finished_at=_now())
        print("\n[Baseline] Interrupted; no further jobs will be launched.", flush=True)
    manifest["status"] = "interrupted" if interrupted else "failed" if any(job["status"] in {"failed", "skipped"} for job in jobs) else "success"
    manifest["finished_at"] = _now()
    _save_progress(output_dir, manifest)
    print(f"[Baseline] {manifest['successful_jobs']} succeeded, {manifest['failed_jobs']} failed; "
          f"status={manifest['status']}; summary: {output_dir / 'summary.csv'}")
    for job in jobs:
        if job["status"] in ("failed", "skipped", "interrupted"):
            print(f"  {job['method']} / {job['scene']}: {job['status']} "
                  f"(exit {job['exit_code']}); log: {job['log']}")
    return 130 if interrupted else int(manifest["failed_jobs"] > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--validate-runs",action="store_true",help="execute all runner dry-runs; creates reference CSVs and reports without planning")
    modes.add_argument("--dry-run", action="store_true", help="print resolved jobs without launching benchmarks or writing files")
    parser.add_argument("--output-dir", type=Path, help="empty output destination (default: baseline_runs/<timestamp>)")
    args = parser.parse_args(argv)
    output_dir = (args.output_dir or PROJECT_ROOT / "baseline_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).expanduser().resolve()
    try:
        jobs = build_jobs(PROJECT_ROOT, output_dir, args.validate_runs)
        print_jobs(jobs)
        if args.dry_run:
            print("[Baseline] Dry run complete; no benchmarks launched or files written.")
            return 0
        return run_jobs(jobs, output_dir)
    except (OSError, ValueError) as error:
        print(f"[Baseline][ERROR] {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
