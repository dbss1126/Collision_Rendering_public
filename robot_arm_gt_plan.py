"""Arm path planning (OMPL) with spherical collision rendering.

Plans through joint-space targets with the MoveIt default stack (OMPL planner,
stock discrete motion validation) without ROS. States are checked by rendering
the arm's planning spheres against the trained SVRaster field, plus PyBullet
mesh self-collision. The result is re-checked on the ground-truth meshes, with
FCL and independently in PyBullet, on a finer joint-space resampling.

    conda run -n 3dgs_un python robot_arm_gt_plan.py cfg/arm/robot_arm_shelf.yaml --sim gui --show
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

from robot_collision.arm_collision import PyBulletArmSceneCollision
from robot_collision.gt_mesh_planner import (
    PLANNERS,
    MeshCollisionChecker,
    densify,
    plan,
    se3_from_pose,
    temp_directory,
    write_resolved_urdf,
)

IDENTITY_POSE = {"position": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}


# Arm config planner names -> this script's names.
_CONFIG_PLANNERS = {"rrt_connect": "rrtconnect", "rrt_star": "rrtstar",
                    "lbkpiece": "lbkpiece"}


def _config_scene_mesh(arm_args):
    """World mesh, visualization mesh, else <dataset source_path>/scene_mesh.ply
    from the trained model's config."""
    for path in (arm_args.world_mesh_path, arm_args.visualization_mesh_path):
        if path:
            return Path(path)
    model_cfg = Path(arm_args.model_path) / "config.yaml"
    if model_cfg.is_file():
        source = (yaml.safe_load(model_cfg.read_text()) or {}).get("data", {}).get("source_path")
        if source:
            # Dataset paths are relative to the working directory (the repository root).
            for root in (Path.cwd(), Path(arm_args.model_path)):
                candidate = (root / source / "scene_mesh.ply").resolve()
                if candidate.is_file():
                    return candidate
    raise FileNotFoundError(
        "no scene mesh: set simulation.world_mesh_path or visualization.mesh_path, "
        f"or give the model at {arm_args.model_path} a data.source_path with scene_mesh.ply")


def load_input(path, urdf_override=None):
    """Planning inputs from an arm config YAML or a generated scene folder."""
    path = Path(path)
    if path.is_file():
        from robot_collision.arm_config import load_arm_config

        arm_args = load_arm_config(path)
        if arm_args.urdf_path is None:
            raise ValueError("generated arms (arm.dof) are not supported; set arm.urdf_path")
        if arm_args.random_base_pose:
            raise ValueError("arm.base_pose: random is not supported; give a fixed pose")
        if arm_args.interactive_targets:
            raise ValueError("planning.interactive_targets is not supported")
        for index, target in enumerate(arm_args.targets):
            if target["kind"] != "joint" or "random" in target["joint_angles"].values():
                raise ValueError(f"target {index}: only fixed joint_angles targets are "
                                 f"supported (got {target['kind']})")
        return {
            "source": str(path.resolve()),
            "urdf": Path(urdf_override or arm_args.urdf_path),
            "mesh": _config_scene_mesh(arm_args),
            "base_pose": arm_args.base_pose,
            "targets": [target["joint_angles"] for target in arm_args.targets],
            "nominal": arm_args.nominal_joints,
            "planner": _CONFIG_PLANNERS.get(arm_args.planner),
            "timeout": arm_args.timeout,
            "seed": arm_args.random_seed,
            "output_dir": Path(arm_args.model_path) / "gt_plan",
            "arm_args": arm_args,
        }
    info = yaml.safe_load((path / "arm_scene.yaml").read_text(encoding="utf-8"))
    return {
        "source": str(path.resolve()),
        "urdf": Path(urdf_override or info["urdf_path"]),
        "mesh": path / "scene_mesh.ply",
        "base_pose": info.get("base_pose") or IDENTITY_POSE,
        "targets": [target["joint_angles"] for target in info.get("targets") or []],
        "nominal": {},
        "planner": None,
        "timeout": None,
        "seed": None,
        "output_dir": path / "gt_plan",
        "arm_args": None,
    }


def add_target_noise(targets, checker, gt, joint_order, sigma, which, rng, attempts=200):
    """Gaussian joint noise (std `sigma` rad) on the chosen targets.

    which: "ends" (start and goal) or "all". Each noisy target is redrawn until
    it is within the joint limits, valid for the planner's checker and clean on
    the GT meshes (gt, with `joint_order` mapping to its joint order).
    Returns (noisy_targets, per-target noise vectors or None)."""
    noisy, deltas = [], []
    for index, q in enumerate(targets):
        if which == "ends" and 0 < index < len(targets) - 1:
            noisy.append(q)
            deltas.append(None)
            continue
        for _ in range(int(attempts)):
            delta = rng.normal(0.0, float(sigma), size=len(q))
            candidate = q + delta
            if (np.all(candidate >= checker.lower) and np.all(candidate <= checker.upper)
                    and gt.is_valid(candidate[joint_order]) and checker.is_valid(candidate)):
                noisy.append(candidate)
                deltas.append(delta)
                break
        else:
            raise RuntimeError(
                f"no collision-free noisy version of target {index} in {attempts} draws "
                f"(sigma {sigma} rad); lower --target-noise")
    return noisy, deltas


def resolve_targets(checker, named_targets, nominal):
    """Joint vectors; joints a target omits come from the previous target
    (the first falls back to nominal, then 0)."""
    targets = []
    for index, named in enumerate(named_targets):
        unknown = sorted(set(named) - set(checker.joint_names))
        if unknown:
            raise ValueError(f"target {index} names unknown joints {unknown}")
        previous = (dict(zip(checker.joint_names, targets[-1])) if targets else
                    {name: float(nominal.get(name, 0.0)) for name in checker.joint_names})
        targets.append(checker.named_to_q({**previous, **named}))
    if len(targets) < 2:
        raise ValueError("need at least two targets (start and goal)")
    return targets


class PyBulletScene:
    """A reusable headless PyBullet robot + scene (replay_pybullet(scene=...))
    so repeated replays do not reload the scene mesh each time."""

    def __init__(self, urdf_path, base_pose, scene_mesh):
        self._temp = tempfile.TemporaryDirectory(prefix="gt_plan_pyb_")
        resolved = write_resolved_urdf(urdf_path, self._temp.name)
        self.checker = PyBulletArmSceneCollision(
            resolved, base_pose, world_mesh_path=str(scene_mesh), world_mesh_pose=IDENTITY_POSE)

    def close(self):
        self.checker.close()
        self._temp.cleanup()


def replay_pybullet(urdf_path, base_pose, scene_mesh, joint_names, path, *, gui=False,
                    seconds_per_state=0.0, scene=None):
    """Independent mesh check of every state in PyBullet; optionally visible.

    PyBullet also reports contacts at small positive distance (inside its
    contact margin), so only negative distance counts as a collision; the
    rest are reported as near contacts. `scene` (a PyBulletScene) reuses an
    already loaded robot and scene (headless only).
    """
    if scene is not None:
        return _replay_states(scene.checker, None, joint_names, path, seconds_per_state)
    with temp_directory() as temp:
        resolved = write_resolved_urdf(urdf_path, temp)
        checker = PyBulletArmSceneCollision(
            resolved, base_pose, world_mesh_path=str(scene_mesh),
            world_mesh_pose=IDENTITY_POSE)
        viewer = None
        try:
            if gui:
                viewer = _PyBulletViewer(resolved, base_pose, scene_mesh)
            result = _replay_states(checker, viewer, joint_names, path, seconds_per_state)
            if viewer is not None:
                viewer.wait()
        finally:
            checker.close()
            if viewer is not None:
                viewer.close()
    return result


def _replay_states(checker, viewer, joint_names, path, seconds_per_state):
    first_contact = None
    colliding_states = near_states = 0
    min_distance = None
    for index, q in enumerate(path):
        named = dict(zip(joint_names, map(float, q)))
        failure = checker.failure(named)
        if failure is not None:
            distance = float(failure["min_distance"])
            min_distance = distance if min_distance is None else min(min_distance, distance)
            if distance >= 0.0:
                near_states += 1
            else:
                colliding_states += 1
                if first_contact is None:
                    first_contact = {"state": index, "links": failure["links"],
                                     "min_distance": distance}
        if viewer is not None:
            viewer.show(named, seconds_per_state)
    return {"states_checked": len(path), "colliding_states": colliding_states,
            "near_contact_states": near_states, "min_contact_distance": min_distance,
            "first_contact": first_contact}


class _PyBulletViewer:
    def __init__(self, urdf_path, base_pose, scene_mesh):
        import pybullet as pyb
        import trimesh

        self.pyb = pyb
        self.client = pyb.connect(pyb.GUI)
        self.robot = pyb.loadURDF(
            urdf_path, basePosition=base_pose["position"],
            baseOrientation=base_pose["quaternion_xyzw"], useFixedBase=True,
            physicsClientId=self.client)
        self.joint_index = {
            pyb.getJointInfo(self.robot, i, physicsClientId=self.client)[1].decode(): i
            for i in range(pyb.getNumJoints(self.robot, physicsClientId=self.client))}
        mesh = trimesh.load(str(scene_mesh), force="mesh")
        obj = os.path.join(os.path.dirname(urdf_path), "scene_view.obj")
        mesh.export(obj)
        shape = pyb.createVisualShape(pyb.GEOM_MESH, fileName=obj,
                                      rgbaColor=[0.75, 0.55, 0.35, 1.0],
                                      physicsClientId=self.client)
        pyb.createMultiBody(baseMass=0.0, baseVisualShapeIndex=shape,
                            physicsClientId=self.client)

    def show(self, named, seconds):
        for name, value in named.items():
            self.pyb.resetJointState(self.robot, self.joint_index[name], value,
                                     physicsClientId=self.client)
        if seconds > 0:
            time.sleep(seconds)

    def wait(self):
        print("[GT][Sim] close the PyBullet window to continue")
        while self.pyb.isConnected(self.client):
            time.sleep(0.1)

    def close(self):
        if self.pyb.isConnected(self.client):
            self.pyb.disconnect(self.client)


def show_open3d(checker, base_pose, scene_mesh, targets, dense, poses_along=10):
    import open3d as o3d
    import trimesh

    base = se3_from_pose(base_pose).homogeneous
    cache = {}

    def arm(q, color, wireframe=False):
        geometries = []
        for obj, placement in checker.posed_meshes(q):
            if obj.meshPath not in cache:
                cache[obj.meshPath] = trimesh.load(obj.meshPath, force="mesh")
            mesh = cache[obj.meshPath].copy()
            mesh.apply_scale(np.asarray(obj.meshScale))
            mesh.apply_transform(base @ placement)
            o3d_mesh = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(mesh.vertices),
                o3d.utility.Vector3iVector(mesh.faces))
            o3d_mesh.paint_uniform_color(color)
            o3d_mesh.compute_vertex_normals()
            if wireframe:
                o3d_mesh = o3d.geometry.LineSet.create_from_triangle_mesh(o3d_mesh)
                o3d_mesh.paint_uniform_color(color)
            geometries.append(o3d_mesh)
        return geometries

    scene = o3d.io.read_triangle_mesh(str(scene_mesh))
    scene.compute_vertex_normals()
    geometries = [scene, o3d.geometry.TriangleMesh.create_coordinate_frame(0.3)]
    for index, q in enumerate(targets):
        color = ([0.1, 0.8, 0.1] if index == 0 else
                 [0.9, 0.1, 0.1] if index == len(targets) - 1 else [0.1, 0.3, 0.9])
        geometries += arm(q, color)
    for q in dense[np.linspace(0, len(dense) - 1, poses_along + 2).astype(int)[1:-1]]:
        geometries += arm(q, [0.55, 0.55, 0.55], wireframe=True)
    o3d.visualization.draw_geometries(
        geometries, window_name="GT mesh plan", width=1400, height=900,
        mesh_show_back_face=True)


def run_trials(args, checker, gt, order, base_targets, source, tag, prefix, output_dir,
               build_seconds, started):
    """args.trials independent runs: fresh noisy targets (if --target-noise),
    planning, GT re-check (FCL + optional headless PyBullet) each time."""
    urdf, scene_mesh, base_pose = source["urdf"], source["mesh"], source["base_pose"]
    # Same streams as a single run: trial 0 draws the noise a single run
    # with this --seed would. OMPL accepts its seed once per process, so later
    # trials continue that random stream (reproducible as a whole sequence).
    noise_rng = np.random.default_rng(None if args.seed is None else args.seed + 7919)
    pyb_scene = PyBulletScene(urdf, base_pose, scene_mesh) if args.sim == "headless" else None
    trials, trajectories = [], {}
    for trial in range(args.trials):
        record = {"trial": trial, "success": False, "planned": False}
        targets = base_targets
        try:
            if args.target_noise > 0.0:
                targets, _ = add_target_noise(base_targets, checker, gt, order,
                                              args.target_noise, args.noise_targets, noise_rng)
            record["targets"] = [np.asarray(q).tolist() for q in targets]
            checks, check_seconds = checker.num_checks, checker.check_seconds
            plan_started = time.perf_counter()
            try:
                waypoints, _, _, legs = plan(
                    checker, targets, planner=args.planner, timeout=args.timeout,
                    check_step=args.check_step, resolution=args.resolution,
                    simplify_time=args.simplify_time,
                    seed=args.seed if trial == 0 else None)
            finally:
                record["planning_seconds"] = time.perf_counter() - plan_started
                record["state_checks"] = checker.num_checks - checks
                record["check_seconds"] = checker.check_seconds - check_seconds
            record["planned"] = True
            record["legs"] = legs
            record["solve_seconds"] = float(sum(leg["solve_seconds"] for leg in legs))
            record["simplify_seconds"] = float(sum(leg["simplify_seconds"] for leg in legs))
            record["check_ms"] = 1e3 * record["check_seconds"] / max(1, record["state_checks"])
            record["raw_length"] = float(sum(leg["raw_length"] for leg in legs))
            record["path_length"] = float(sum(leg["length"] for leg in legs))
            record["waypoints"] = np.asarray(waypoints).tolist()
            trajectory = densify(waypoints, args.replay_step)
            trajectories[trial] = trajectory
            gt_path = trajectory[:, order]
            recheck_started = time.perf_counter()
            record["gt_colliding_states"] = sum(1 for q in gt_path if not gt.is_valid(q))
            record["gt_recheck_seconds"] = time.perf_counter() - recheck_started
            simulation = {"enabled": False}
            if args.sim == "headless":
                sim_started = time.perf_counter()
                simulation = replay_pybullet(urdf, base_pose, scene_mesh, gt.joint_names, gt_path,
                                             scene=pyb_scene)
                simulation["enabled"] = True
                record["pybullet_seconds"] = time.perf_counter() - sim_started
            record["simulation"] = simulation
            record["success"] = (record["gt_colliding_states"] == 0
                                 and simulation.get("colliding_states", 0) == 0)
        except (RuntimeError, ValueError) as exc:
            record["error"] = str(exc)
        trials.append(record)
        print(f"{tag}[Trial {trial + 1}/{args.trials}] "
              + ("SUCCESS" if record["success"] else
                 "GT COLLISION" if record["planned"] else "FAILED")
              + (f": planning {record['planning_seconds']:.3f} s, {record['state_checks']} "
                 f"checks, length {record['path_length']:.2f} rad" if record["planned"] else
                 f": {record.get('error', '')[:120]}"))
    if pyb_scene is not None:
        pyb_scene.close()

    def stats(values):
        values = np.asarray(values, dtype=np.float64)
        if not len(values):
            return None
        return {"mean": float(values.mean()), "std": float(values.std()),
                "median": float(np.median(values)), "min": float(values.min()),
                "max": float(values.max())}

    ok = [t for t in trials if t["success"]]
    planned = [t for t in trials if t["planned"]]
    summary = {
        "trials": len(trials),
        "success": len(ok), "success_rate": len(ok) / len(trials),
        "planned": len(planned), "plan_rate": len(planned) / len(trials),
        "gt_collision": len(planned) - len(ok),
        "planning_seconds_success": stats([t["planning_seconds"] for t in ok]),
        "planning_seconds_all": stats([t["planning_seconds"] for t in trials
                                       if "planning_seconds" in t]),
        "path_length_success": stats([t["path_length"] for t in ok]),
        "state_checks_success": stats([t["state_checks"] for t in ok]),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "input": source["source"], "checker": "spherical", "urdf_path": str(urdf.resolve()),
        "scene_mesh": str(scene_mesh.resolve()), "base_pose": base_pose,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "joint_names": list(checker.joint_names),
        "original_targets": [np.asarray(q).tolist() for q in base_targets],
        "build_seconds": build_seconds, "summary": summary, "trials": trials,
        "total_seconds": time.perf_counter() - started,
    }
    path = output_dir / f"{prefix}_trials.json"
    path.write_text(json.dumps(report, indent=2))
    report["files"] = write_trials_report(report, trajectories, output_dir, prefix)
    timing = summary["planning_seconds_success"]
    print(f"{tag} {len(ok)}/{len(trials)} successful ({len(planned)} planned, "
          f"{summary['gt_collision']} with GT collisions)"
          + ("" if timing is None else
             f"; planning time on successes mean {timing['mean']:.3f} s, median "
             f"{timing['median']:.3f} s, max {timing['max']:.3f} s")
          + f" -> {path}")
    return report


_TIME_ROWS = (  # (label, trial key, unit scale, unit)
    ("Planning total (solve + simplify)", "planning_seconds", 1.0, "s"),
    ("  Solve (OMPL search)", "solve_seconds", 1.0, "s"),
    ("  Optimization (path simplification)", "simplify_seconds", 1.0, "s"),
    ("  Collision checking (inside planning)", "check_seconds", 1.0, "s"),
    ("Per collision check", "check_ms", 1.0, "ms"),
    ("Collision checks per trial", "state_checks", 1.0, ""),
    ("GT FCL re-check", "gt_recheck_seconds", 1.0, "s"),
    ("PyBullet re-check", "pybullet_seconds", 1.0, "s"),
)


def write_trials_report(report, trajectories, output_dir, prefix):
    """<prefix>_trials_report.md (time, GT result, length, trajectories),
    <prefix>_trials.csv (one row per trial) and <prefix>_trials_trajectories.npz
    (every planned trajectory, resampled to --replay-step)."""
    import csv

    trials, summary, settings = report["trials"], report["summary"], report["settings"]
    ok = [t for t in trials if t["success"]]
    planned = [t for t in trials if t["planned"]]

    def result(t):
        if t["success"]:
            return "SUCCESS"
        if not t["planned"]:
            return "PLAN FAILED"
        return "GT COLLISION"

    def stat_row(label, key, unit, rows):
        values = np.asarray([t[key] for t in rows if t.get(key) is not None], dtype=np.float64)
        if not len(values):
            return f"| {label} | {unit} | – | – | – | – | – | 0 |"
        fmt = (lambda v: f"{v:.0f}") if unit == "" else (lambda v: f"{v:.4g}")
        return (f"| {label} | {unit or 'count'} | {fmt(values.mean())} | {fmt(values.std())} | "
                f"{fmt(np.median(values))} | {fmt(values.min())} | {fmt(values.max())} | "
                f"{len(values)} |")

    header = ("| Metric | Unit | Mean | Std | Median | Min | Max | N |\n"
              "|---|---|---|---|---|---|---|---|")
    lines = [
        f"# Planning trials: {Path(report['input']).name} ({report['checker']} checker)",
        "",
        f"- Input: `{report['input']}`",
        f"- Robot: `{report['urdf_path']}`",
        f"- GT scene mesh: `{report['scene_mesh']}`",
        f"- Planner: {settings['planner']}, timeout {settings['timeout']} s per leg, "
        f"check step {settings['check_step']} rad, seed {settings['seed']}",
        f"- Targets: noise sigma {settings['target_noise']} rad on "
        f"{settings['noise_targets']} targets, {len(trials)} trials",
        f"- Checker build time: {report['build_seconds']:.2f} s; total run "
        f"{report['total_seconds']:.1f} s",
        "",
        "## 1. Time",
        "",
        "Successful trials:",
        "",
        header,
        *[stat_row(label, key, unit, ok) for label, key, _, unit in _TIME_ROWS],
        "",
        "All planned trials (including GT collisions):",
        "",
        header,
        *[stat_row(label, key, unit, planned) for label, key, _, unit in _TIME_ROWS],
        "",
        "## 2. Result (re-checked on the GT mesh)",
        "",
        "A trial succeeds when its trajectory, resampled to "
        f"{settings['replay_step']} rad, has no state in collision with the GT scene mesh "
        "(FCL, zero clearance)"
        + (" and no penetrating state in PyBullet." if settings["sim"] == "headless" else "."),
        "",
        "| Outcome | Trials | Rate |",
        "|---|---|---|",
        f"| Success | {len(ok)} | {len(ok) / len(trials):.1%} |",
        f"| GT collision (planned, fails re-check) | {summary['gt_collision']} | "
        f"{summary['gt_collision'] / len(trials):.1%} |",
        f"| Planning failed (no path / timeout) | {len(trials) - len(planned)} | "
        f"{(len(trials) - len(planned)) / len(trials):.1%} |",
        "",
    ]
    failed = [t for t in trials if not t["success"]]
    if failed:
        lines += ["Failed trials:", ""]
        for t in failed:
            if t["planned"]:
                sim = t.get("simulation") or {}
                detail = (f"FCL colliding states {t['gt_colliding_states']}"
                          + (f", PyBullet penetrating {sim.get('colliding_states')} "
                             f"(min distance {1e3 * (sim.get('min_contact_distance') or 0):.2f} mm)"
                             if sim.get("enabled") else ""))
            else:
                detail = t.get("error", "")
            lines.append(f"- trial {t['trial']}: {result(t)}: {detail}")
        lines.append("")
    lines += [
        "## 3. Trajectory length (joint space, rad)",
        "",
        header.replace("| Metric | Unit |", "| Metric | Unit |"),
        stat_row("Length (successful)", "path_length", "rad", ok),
        stat_row("Length before simplification (successful)", "raw_length", "rad", ok),
        stat_row("Length (all planned)", "path_length", "rad", planned),
        "",
        f"Total length over successful trials: "
        f"{sum(t['path_length'] for t in ok):.2f} rad; over all planned trials: "
        f"{sum(t['path_length'] for t in planned):.2f} rad.",
        "",
        "## 4. Trajectories",
        "",
        f"- All trajectories: `{prefix}_trials_trajectories.npz` -- `trajectory` (states "
        f"of every planned trial concatenated, <= {settings['replay_step']} rad apart), "
        "`trial_index` (trial of each state), `waypoints` / `waypoint_trial_index` "
        "(simplified waypoints), `success`, `targets`, `joint_names`.",
        f"- Per-trial values: `{prefix}_trials.csv`; full details: `{prefix}_trials.json`.",
        "",
        "| Trial | Result | Planning s | Solve s | Simplify s | Checks | ms/check | "
        "Length rad | Waypoints | FCL coll. states | PyBullet pen. states |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    columns = ("planning_seconds", "solve_seconds", "simplify_seconds", "state_checks",
               "check_ms", "path_length")
    rows = []
    for t in trials:
        sim = t.get("simulation") or {}
        row = {"trial": t["trial"], "result": result(t)}
        for key in columns:
            row[key] = t.get(key)
        row["waypoints"] = len(t["waypoints"]) if t.get("waypoints") else None
        row["raw_length"] = t.get("raw_length")
        row["gt_colliding_states"] = t.get("gt_colliding_states")
        row["pybullet_penetrating_states"] = sim.get("colliding_states")
        row["gt_recheck_seconds"] = t.get("gt_recheck_seconds")
        row["pybullet_seconds"] = t.get("pybullet_seconds")
        row["error"] = t.get("error", "")
        rows.append(row)

        def cell(value, fmt="{:.3f}"):
            return "–" if value is None else fmt.format(value)
        lines.append(
            f"| {t['trial']} | {row['result']} | {cell(row['planning_seconds'])} | "
            f"{cell(row['solve_seconds'])} | {cell(row['simplify_seconds'])} | "
            f"{cell(row['state_checks'], '{:d}')} | {cell(row['check_ms'], '{:.4f}')} | "
            f"{cell(row['path_length'], '{:.2f}')} | {cell(row['waypoints'], '{:d}')} | "
            f"{cell(row['gt_colliding_states'], '{:d}')} | "
            f"{cell(row['pybullet_penetrating_states'], '{:d}')} |")
    markdown = output_dir / f"{prefix}_trials_report.md"
    markdown.write_text("\n".join(lines) + "\n")

    csv_path = output_dir / f"{prefix}_trials.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    dof = len(report["joint_names"])
    order = sorted(trajectories)
    stack = lambda arrays: np.concatenate(arrays) if arrays else np.zeros((0, dof))
    npz_path = output_dir / f"{prefix}_trials_trajectories.npz"
    np.savez(
        npz_path, joint_names=np.asarray(report["joint_names"]),
        trajectory=stack([trajectories[i] for i in order]),
        trial_index=np.concatenate([np.full(len(trajectories[i]), i) for i in order])
        if order else np.zeros(0, int),
        waypoints=stack([np.asarray(trials[i]["waypoints"]) for i in order]),
        waypoint_trial_index=np.concatenate(
            [np.full(len(trials[i]["waypoints"]), i) for i in order]) if order else np.zeros(0, int),
        success=np.asarray([t["success"] for t in trials]),
        planned=np.asarray([t["planned"] for t in trials]),
        targets=np.asarray([t.get("targets") or [] for t in trials], dtype=np.float64)
        if all(t.get("targets") for t in trials) else np.zeros(0))
    print(f"[Trials] report {markdown}, {csv_path.name}, {npz_path.name}")
    return {"report": str(markdown), "csv": str(csv_path), "trajectories": str(npz_path)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("input", type=Path,
                        help="Arm config YAML (e.g. cfg/arm/robot_arm_shelf.yaml).")
    parser.add_argument("--urdf", type=Path, default=None,
                        help="Override arm_scene.yaml's urdf_path.")
    parser.add_argument("--planner", choices=sorted(PLANNERS), default=None,
                        help="Default: the config's planning.planner, else rrtconnect.")
    parser.add_argument("--timeout", type=float, default=None,
                        help="Seconds per leg. Default: planning.timeout, else 30.")
    parser.add_argument("--check-step", type=float, default=0.05,
                        help="Joint-space distance (rad, L2) between checked states on "
                             "an edge.")
    parser.add_argument("--resolution", type=float, default=None,
                        help="Override --check-step with OMPL's native fraction of the "
                             "space extent (MoveIt default 0.005 = ~0.15 rad here).")
    parser.add_argument("--simplify-time", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=None,
                        help="Default: planning.random_seed for a YAML.")
    parser.add_argument("--target-noise", type=float, default=0.0,
                        help="Gaussian noise std (rad) added to every joint of the noised "
                             "targets; redrawn until collision-free (planner checker and "
                             "GT meshes). 0 disables.")
    parser.add_argument("--noise-targets", choices=("ends", "all"), default="ends",
                        help="Which targets get noise: start and goal, or every target.")
    parser.add_argument("--trials", type=int, default=1,
                        help="Repeat the experiment N times, each with freshly drawn noisy "
                             "targets (--target-noise) and its own planner run; the checker "
                             "is built once. Writes <prefix>_trials.json with per-trial "
                             "results and a summary.")
    parser.add_argument("--replay-step", type=float, default=0.01,
                        help="Max joint step (rad) of the PyBullet re-check resampling.")
    parser.add_argument("--sim", choices=("none", "headless", "gui"), default="headless")
    parser.add_argument("--show", action="store_true", help="Open3D view of the plan.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: <model_path>/render_plan.")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    started = time.perf_counter()
    source = load_input(args.input, args.urdf)
    urdf, scene_mesh, base_pose = source["urdf"], source["mesh"], source["base_pose"]
    if not scene_mesh.is_file():
        raise FileNotFoundError(f"scene mesh not found: {scene_mesh}")
    args.planner = args.planner or source["planner"] or "rrtconnect"
    args.timeout = args.timeout if args.timeout is not None else (source["timeout"] or 30.0)
    args.seed = args.seed if args.seed is not None else source["seed"]
    tag, prefix = "[Render]", "render_plan"
    if source["arm_args"] is None:
        raise ValueError("planning needs an arm config YAML (model, spheres, voxel "
                         "settings), not a scene folder")

    # The ground-truth meshes are the referee (zero clearance, so it reports
    # real penetrations).
    build_started = time.perf_counter()
    gt = MeshCollisionChecker(urdf, scene_mesh, base_pose=base_pose, clearance=0.0)
    from robot_collision.field_state_checker import FieldStateChecker

    checker = field = FieldStateChecker(source["arm_args"])
    build_seconds = time.perf_counter() - build_started
    targets = resolve_targets(checker, source["targets"], source["nominal"])
    order = [checker.joint_names.index(name) for name in gt.joint_names]
    original_targets = [q.copy() for q in targets]
    noise = None
    if args.trials < 1:
        raise ValueError("--trials must be >= 1")
    if args.trials > 1 and (args.sim == "gui" or args.show):
        raise ValueError("--sim gui / --show visualize one run; use them without --trials")
    if args.target_noise > 0.0 and args.trials == 1:
        # Separate from OMPL's RNG; reproducible with --seed.
        noise_rng = np.random.default_rng(None if args.seed is None else args.seed + 7919)
        targets, noise = add_target_noise(
            targets, checker, gt, order, args.target_noise, args.noise_targets, noise_rng)
        for index, delta in enumerate(noise):
            if delta is not None:
                print(f"[Noise] target {index}: delta (rad) = {np.round(delta, 4).tolist()}, "
                      f"|delta| = {np.linalg.norm(delta):.4f}")
        from script.generate_arm_box_scene import print_targets

        print_targets(targets, checker.joint_names)
    print(f"{tag} {urdf.name}: joints={checker.joint_names}, "
          f"{len(field.arm.spheres)} planning spheres vs the SVRaster field "
          f"(voxel {field.resolution * 1000:.2f} mm), {build_seconds:.1f} s to build")

    if args.trials > 1:
        output_dir = args.output_dir or source["output_dir"].with_name(prefix)
        summary = run_trials(args, checker, gt, order, targets, source, tag, prefix,
                             output_dir, build_seconds, started)
        field.close()
        return summary

    plan_started = time.perf_counter()
    try:
        waypoints, dense, leg_index, legs = plan(
            checker, targets, planner=args.planner, timeout=args.timeout,
            check_step=args.check_step, resolution=args.resolution,
            simplify_time=args.simplify_time, seed=args.seed)
    finally:
        planning_seconds = time.perf_counter() - plan_started
    for leg in legs:
        print(f"{tag}[Leg {leg['leg']}] solve {leg['solve_seconds']:.3f} s, simplify "
              f"{leg['simplify_seconds']:.3f} s, {leg['state_checks']} checks, length "
              f"{leg['raw_length']:.2f} -> {leg['length']:.2f} rad, "
              f"{leg['waypoints']} waypoints")
    print(f"{tag} planning {planning_seconds:.3f} s, {checker.num_checks} state checks "
          f"({1e3 * checker.check_seconds / max(1, checker.num_checks):.3f} ms each)")

    # Re-check on the ground-truth meshes (joint order mapped by name).
    replay_path = densify(waypoints, args.replay_step)
    gt_path = replay_path[:, order]
    gt_colliding = [index for index, q in enumerate(gt_path) if not gt.is_valid(q)]
    revalidated = not gt_colliding
    simulation = {"enabled": False}
    if args.sim != "none":
        simulation = replay_pybullet(
            urdf, base_pose, scene_mesh, gt.joint_names, gt_path,
            gui=args.sim == "gui", seconds_per_state=0.01 if args.sim == "gui" else 0.0)
        simulation["enabled"] = True
    print(f"[GT] re-check on {len(replay_path)} states (<= {args.replay_step} rad steps): "
          + (f"FCL ok" if revalidated else f"FCL COLLISION in {len(gt_colliding)} state(s)")
          + ("" if not simulation["enabled"] else
             f", PyBullet {simulation['colliding_states']} penetrating / "
             f"{simulation['near_contact_states']} near-contact state(s)"))

    output_dir = args.output_dir or source["output_dir"].with_name(prefix)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(output_dir / f"{prefix}.npz", joint_names=np.asarray(checker.joint_names),
             waypoints=waypoints, dense_path=dense, leg_index=leg_index,
             replay_path=replay_path)
    report = {
        "input": source["source"],
        "checker": "spherical",
        "urdf_path": str(urdf.resolve()),
        "scene_mesh": str(scene_mesh.resolve()),
        "base_pose": base_pose,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "collision_pairs": len(gt.geom.collisionPairs),
        "field": field.stats(),
        "build_seconds": build_seconds,
        "planning_seconds": planning_seconds,
        "state_checks": checker.num_checks,
        "mean_check_ms": 1e3 * checker.check_seconds / max(1, checker.num_checks),
        "target_noise": None if noise is None else {
            "sigma": args.target_noise, "targets": args.noise_targets,
            "original": [q.tolist() for q in original_targets],
            "used": [np.asarray(q).tolist() for q in targets],
            "delta": [None if d is None else d.tolist() for d in noise]},
        "legs": legs,
        "path_length": float(sum(leg["length"] for leg in legs)),
        "revalidated_fcl": revalidated,
        "gt_colliding_states": len(gt_colliding),
        "simulation": simulation,
        "success": revalidated and simulation.get("colliding_states", 0) == 0,
        "total_seconds": time.perf_counter() - started,
    }
    (output_dir / f"{prefix}_report.json").write_text(json.dumps(report, indent=2))
    print(f"{tag} saved {output_dir / (prefix + '.npz')} and {prefix}_report.json "
          f"(success on GT meshes={report['success']})")

    if args.show:
        gt_targets = [np.asarray(q)[order] for q in targets]
        show_open3d(gt, base_pose, scene_mesh, gt_targets, np.asarray(dense)[:, order])
    field.close()
    return report


if __name__ == "__main__":
    main()
