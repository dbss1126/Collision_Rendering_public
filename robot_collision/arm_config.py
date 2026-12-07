"""Configuration loading and validation for the URDF arm planner."""

from __future__ import annotations

import copy
import os
from types import SimpleNamespace

import yaml

from robot_collision.arm_urdf import resolve_link_lengths


DEFAULT_ARM_CONFIG = {
    "model": {"model_path": None, "iteration": -1, "port": 7007},
    "arm": {
        "urdf_path": None,
        # When dof is set the URDF is generated instead of loaded; exactly one
        # of urdf_path / dof must be given.
        "dof": None,
        "generated": {
            "link_lengths": None,
            "link_radius": 0.05,
            "base_size": 0.16,
            "joint_limit_deg": 160.0,
            "output": "generated_arm.urdf",
        },
        "package_dirs": [],
        "end_effector_link": None,
        # A mapping, or the string "random" to sample a spawn pose.
        "base_pose": {
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        "random_base": {
            # null bounds fall back to voxel.crop_min / voxel.crop_max.
            "position_min": None,
            "position_max": None,
            "randomize_yaw": True,
            "attempts": 200,
            "clearance": 0.0,
            "require_scene_within_reach": True,
        },
        "nominal_joints": {},
        "locked_joints": {},
        "joint_limit_overrides": {},
        "velocity_limit_overrides": {},
    },
    "planning": {
        "targets": [],
        # When true, targets are collected in a Viser session before planning.
        "interactive_targets": False,
        # rrt_connect | rrt_star | lbkpiece (lazy: defers edge checks until an
        # edge lies on a candidate solution, so far fewer motion checks).
        "planner": "rrt_connect",
        "timeout": 20.0,
        "range": None,
        # Post-solve path simplification: none | reduce (drop redundant
        # vertices) | shortcut (reduce + partial shortcutting) | full (OMPL's
        # simplify within simplify_time, which also B-spline smooths and so
        # returns a denser path).
        "simplify": "shortcut",
        "simplify_time": 1.0,
        # Re-check every returned edge with the arm motion validator. OMPL has
        # already checked them, so this only guards against binding bugs;
        # lbkpiece always re-checks.
        "revalidate_solution": False,
        # "custom": arm motion validator (sphere-motion-adaptive, batched).
        # "ompl": OMPL's own DiscreteMotionValidator calling the state checker.
        "motion_validation": "custom",
        "max_joint_step": 0.05,
        "max_sphere_motion": None,
        # null draws from OS entropy each run instead of a fixed seed.
        "random_seed": 0,
        # Rejection-sampling budget and extra GT-mesh margin for "random" targets.
        "random_target_attempts": 200,
        "random_target_clearance": 0.0,
        "ik": {
            "max_iterations": 200,
            "restarts": 20,
            "damping": 1.0e-6,
            "step_size": 0.5,
            "position_tolerance": 1.0e-4,
            "orientation_tolerance": 1.0e-3,
        },
    },
    "collision": {
        "mode": "octomap",
        "octomap_backend": "pyoctomap",
        "sphere_padding": 0.0,
        "self_collision_clearance": 0.0,
        "self_collision_disabled_pairs": [],
    },
    "sphere_model": {
        # "urdf" loads project-specific <planning_collision_spheres> metadata
        # without changing the URDF collision geometry used by PyBullet.
        "source": "collision_then_visual",
        "pitch": None,
        "max_spheres_per_link": 128,
        "coverage_tolerance": 1.0e-6,
        "overrides": {},
        "output": "arm_spheres.json",
    },
    "spherical_render": {
        "alpha_threshold": 0.1,
        "width": 128,
        "height": 64,
        "cache_resolution": None,
        "lipschitz_bound": False,
        "angular_bound": False,
        "angular_radial_bins": 32,
        "angular_dense_max_voxels": 0,
        "angular_debug_stats": False,
        "bound_debug_stats": False,
        "save_passed_alpha_dir": None,
        "safety_radius": None,
    },
    "voxel": {
        "alpha_min": 0.2,
        "alpha_aggregation": "mean",
        "crop_min": None,
        "crop_max": None,
        "preprocess": False,
        "preprocess_mode": "local",
        "preprocess_max_voxels": 0,
        "preprocess_keep_sh": False,
        "preprocess_fill_value": -20.0,
    },
    "trajectory_optimization": {
        "enabled": True,
        "iters": 100,
        "step_size": 0.05,
        "path_length_weight": 1.0,
        "collision_weight": 1.0,
        "alpha_aggregation": "mean",
        "alpha_top_n": 32,
        "samples_per_segment": 3,
    },
    "visualization": {
        "mode": "voxel+mesh",
        "mesh_path": None,
        "max_voxels": 200000,
        "show_spheres": True,
    },
    "simulation": {
        "enabled": True,
        "gui": True,
        "world_mesh_path": None,
        "world_mesh_pose": {
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        },
        # GUI viewpoint. null distance/target frame the arm's swept workspace.
        "camera": {
            "distance": None,
            "yaw": 45.0,
            "pitch": -30.0,
            "target": None,
        },
        "physics_hz": 240,
        "velocity_scale": 0.5,
        "fallback_max_force": 100.0,
        "stop_on_collision": True,
        # In GUI mode, freeze a collision frame until the window is closed.
        "hold_on_collision": True,
        "realtime": True,
    },
    "output": {
        "trajectory": "arm_trajectory.npz",
        "report": "arm_planning_report.json",
    },
}


def _merge_known(base, override, path=""):
    if override is None:
        return base
    if not isinstance(override, dict):
        raise ValueError(f"[ArmConfig] {path or 'root'} must be a mapping.")
    for key, value in override.items():
        if key not in base:
            dotted = f"{path}.{key}" if path else key
            raise ValueError(f"[ArmConfig] unknown config key: {dotted}")
        # Only recurse when both sides are mappings, so a section may also be
        # given as a scalar shorthand (e.g. base_pose: random); the explicit
        # validation below reports anything genuinely malformed.
        if isinstance(base[key], dict) and isinstance(value, dict) and key not in {
                "nominal_joints", "locked_joints", "joint_limit_overrides",
                "velocity_limit_overrides", "overrides"}:
            _merge_known(base[key], value, f"{path}.{key}" if path else key)
        else:
            base[key] = value
    return base


def _resolve(config_path, value, *, required=False):
    if value is None:
        if required:
            raise ValueError("[ArmConfig] required path is missing.")
        return None
    value = os.path.expanduser(os.fspath(value))
    if not os.path.isabs(value):
        value = os.path.join(os.path.dirname(config_path), value)
    return os.path.abspath(value)


def _vec(name, value, length):
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"[ArmConfig] {name} must contain {length} numbers.")
    result = [float(item) for item in value]
    if not all(item == item for item in result):
        raise ValueError(f"[ArmConfig] {name} contains NaN.")
    return result


def _pose(name, value):
    if not isinstance(value, dict):
        raise ValueError(f"[ArmConfig] {name} must be a mapping.")
    return {
        "position": _vec(f"{name}.position", value.get("position"), 3),
        "quaternion_xyzw": _vec(
            f"{name}.quaternion_xyzw", value.get("quaternion_xyzw"), 4),
    }


def _target(value, index):
    if isinstance(value, str):
        if value.strip().lower() != "random":
            raise ValueError(
                f"[ArmConfig] planning.targets[{index}] string must be "
                f"'random', got {value!r}.")
        return {"kind": "random"}
    if not isinstance(value, dict):
        raise ValueError(
            f"[ArmConfig] planning.targets[{index}] must be a mapping or "
            f"'random', got {type(value).__name__}: {value!r}.")
    if "random" in value:
        if len(value) != 1 or not value["random"]:
            raise ValueError(
                f"[ArmConfig] target {index} 'random' must be the only key "
                "and truthy.")
        return {"kind": "random"}
    has_joint = "joint_angles" in value
    has_pose = "end_effector_pose" in value
    if has_joint == has_pose:
        raise ValueError(
            f"[ArmConfig] target {index} must define exactly one of "
            "joint_angles or end_effector_pose.")
    if has_joint:
        joints = value["joint_angles"]
        if isinstance(joints, str):
            # joint_angles: random is shorthand for randomizing every joint of
            # this target, same as the bare "random" target.
            if joints.strip().lower() != "random":
                raise ValueError(
                    f"[ArmConfig] target {index} joint_angles string must be "
                    f"'random', got {joints!r}.")
            return {"kind": "random"}
        if not isinstance(joints, dict) or not joints:
            raise ValueError(
                f"[ArmConfig] target {index} joint_angles must be a mapping "
                "or 'random'.")
        parsed = {}
        for key, val in joints.items():
            # A single joint may be "random" while the rest are fixed values,
            # e.g. joint_angles: {joint_1: 0.0, joint_2: random}.
            if isinstance(val, str):
                if val.strip().lower() != "random":
                    raise ValueError(
                        f"[ArmConfig] target {index} joint_angles[{key!r}] "
                        f"string must be 'random', got {val!r}.")
                parsed[str(key)] = "random"
            else:
                parsed[str(key)] = float(val)
        return {"kind": "joint", "joint_angles": parsed}
    pose = _pose(f"planning.targets[{index}].end_effector_pose",
                 value["end_effector_pose"])
    seed = value.get("seed")
    if seed is not None:
        if not isinstance(seed, dict):
            raise ValueError(f"[ArmConfig] target {index} seed must be a mapping.")
        seed = {str(key): float(val) for key, val in seed.items()}
    return {"kind": "pose", "pose": pose, "seed": seed}


def load_arm_config(config_path):
    config_path = os.path.abspath(os.fspath(config_path))
    with open(config_path, "r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream) or {}
    # Accept older arm configs while exposing an accurately named objective.
    if isinstance(loaded, dict):
        loaded_traj = loaded.get("trajectory_optimization")
        if isinstance(loaded_traj, dict) and "smoothness_weight" in loaded_traj:
            if "path_length_weight" in loaded_traj:
                raise ValueError(
                    "[ArmConfig] set only trajectory_optimization."
                    "path_length_weight; smoothness_weight is a legacy alias.")
            loaded_traj["path_length_weight"] = loaded_traj.pop(
                "smoothness_weight")
    config = _merge_known(copy.deepcopy(DEFAULT_ARM_CONFIG), loaded)

    model = config["model"]
    arm = config["arm"]
    planning = config["planning"]
    collision = config["collision"]
    spheres = config["sphere_model"]
    spherical = config["spherical_render"]
    voxel = config["voxel"]
    traj = config["trajectory_optimization"]
    vis = config["visualization"]
    sim = config["simulation"]
    output = config["output"]

    generated = arm["generated"]
    if (arm["urdf_path"] is None) == (arm["dof"] is None):
        raise ValueError(
            "[ArmConfig] set exactly one of arm.urdf_path or arm.dof "
            "(arm.dof generates the URDF).")
    if arm["dof"] is not None:
        # resolve_link_lengths owns the 1..MAX_DOF range check.
        resolve_link_lengths(arm["dof"], generated["link_lengths"])
        if not arm["end_effector_link"]:
            arm["end_effector_link"] = "tool0"
        if generated["output"] is None:
            raise ValueError("[ArmConfig] arm.generated.output is required.")
        if (float(generated["link_radius"]) <= 0 or
                float(generated["base_size"]) <= 0 or
                float(generated["joint_limit_deg"]) <= 0):
            raise ValueError(
                "[ArmConfig] arm.generated link_radius, base_size, and "
                "joint_limit_deg must be positive.")
    if not arm["end_effector_link"]:
        raise ValueError("[ArmConfig] arm.end_effector_link is required.")
    random_base = arm["random_base"]
    base_pose_value = arm["base_pose"]
    random_base_pose = False
    if isinstance(base_pose_value, str):
        if base_pose_value.strip().lower() != "random":
            raise ValueError(
                f"[ArmConfig] arm.base_pose string must be 'random', "
                f"got {base_pose_value!r}.")
        random_base_pose = True
        # Yaw is composed onto identity when the whole pose is sampled.
        base_pose_value = {
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    if int(random_base["attempts"]) <= 0:
        raise ValueError("[ArmConfig] arm.random_base.attempts must be positive.")
    if float(random_base["clearance"]) < 0:
        raise ValueError(
            "[ArmConfig] arm.random_base.clearance must be nonnegative.")
    # Default the spawn box to the region the planner already considers.
    spawn_min = random_base["position_min"]
    spawn_max = random_base["position_max"]
    spawn_min = (voxel["crop_min"] if spawn_min is None
                 else _vec("arm.random_base.position_min", spawn_min, 3))
    spawn_max = (voxel["crop_max"] if spawn_max is None
                 else _vec("arm.random_base.position_max", spawn_max, 3))
    if random_base_pose:
        if spawn_min is None or spawn_max is None:
            raise ValueError(
                "[ArmConfig] arm.base_pose: random needs spawn bounds; set "
                "arm.random_base.position_min/position_max or voxel.crop_min/"
                "crop_max.")
        spawn_min = _vec("arm.random_base.position_min", list(spawn_min), 3)
        spawn_max = _vec("arm.random_base.position_max", list(spawn_max), 3)
        if any(low >= high for low, high in zip(spawn_min, spawn_max)):
            raise ValueError(
                "[ArmConfig] arm.random_base.position_min must be strictly "
                "below position_max in every axis.")

    interactive_targets = planning["interactive_targets"]
    if not isinstance(interactive_targets, bool):
        raise ValueError(
            "[ArmConfig] planning.interactive_targets must be true or false.")
    raw_targets = planning["targets"]
    if interactive_targets:
        # The interactive session deliberately starts with an empty list. Keep
        # the configured value in args.raw so the driver can explain that it
        # is being ignored, but do not parse stale/random target definitions.
        targets = []
    else:
        if isinstance(raw_targets, str):
            # `targets: random` is shorthand for a random start and a random goal.
            if raw_targets.strip().lower() != "random":
                raise ValueError(
                    "[ArmConfig] planning.targets must be a list or 'random'.")
            raw_targets = ["random", "random"]
        if not isinstance(raw_targets, list):
            raise ValueError(
                "[ArmConfig] planning.targets must be a list or 'random'.")
        targets = [_target(value, idx) for idx, value in enumerate(raw_targets)]
        if len(targets) < 2:
            raise ValueError(
                "[ArmConfig] planning.targets requires at least start and goal.")
    if int(planning["random_target_attempts"]) <= 0:
        raise ValueError(
            "[ArmConfig] planning.random_target_attempts must be positive.")
    if float(planning["random_target_clearance"]) < 0:
        raise ValueError(
            "[ArmConfig] planning.random_target_clearance must be nonnegative.")
    if planning["planner"] not in {"rrt_connect", "rrt_star", "lbkpiece"}:
        raise ValueError(
            "[ArmConfig] planning.planner must be rrt_connect, rrt_star, or lbkpiece.")
    if planning["simplify"] not in {"none", "reduce", "shortcut", "full"}:
        raise ValueError(
            "[ArmConfig] planning.simplify must be none, reduce, shortcut, or full.")
    if planning["motion_validation"] not in {"custom", "ompl"}:
        raise ValueError(
            "[ArmConfig] planning.motion_validation must be custom or ompl.")
    if float(planning["simplify_time"]) <= 0:
        raise ValueError("[ArmConfig] planning.simplify_time must be positive.")
    if float(planning["timeout"]) <= 0 or float(planning["max_joint_step"]) <= 0:
        raise ValueError("[ArmConfig] planning timeout and max_joint_step must be positive.")
    if (planning["max_sphere_motion"] is not None and
            float(planning["max_sphere_motion"]) <= 0):
        raise ValueError("[ArmConfig] planning.max_sphere_motion must be null or positive.")
    if collision["mode"] not in {"octomap", "spherical_render"}:
        raise ValueError("[ArmConfig] collision.mode must be octomap or spherical_render.")
    if collision["octomap_backend"] != "pyoctomap":
        raise ValueError("[ArmConfig] collision.octomap_backend must be pyoctomap.")
    if vis["mode"] not in {"voxel", "mesh", "voxel+mesh"}:
        raise ValueError("[ArmConfig] visualization.mode is invalid.")
    if spheres["source"] not in {
            "collision", "collision_then_visual", "urdf"}:
        raise ValueError("[ArmConfig] sphere_model.source is invalid.")
    if int(spheres["max_spheres_per_link"]) <= 0:
        raise ValueError("[ArmConfig] max_spheres_per_link must be positive.")
    if spheres["pitch"] is not None and float(spheres["pitch"]) <= 0:
        raise ValueError("[ArmConfig] sphere_model.pitch must be null or positive.")
    if float(spheres["coverage_tolerance"]) < 0:
        raise ValueError("[ArmConfig] sphere coverage tolerance must be nonnegative.")
    if float(collision["sphere_padding"]) < 0:
        raise ValueError("[ArmConfig] sphere_padding must be nonnegative.")
    if float(collision["self_collision_clearance"]) < 0:
        raise ValueError("[ArmConfig] self_collision_clearance must be nonnegative.")
    for pair in collision["self_collision_disabled_pairs"]:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(
                "[ArmConfig] each self_collision_disabled_pairs entry "
                "must contain two link names.")
    if voxel["alpha_aggregation"] not in {"mean", "max", "min"}:
        raise ValueError("[ArmConfig] voxel.alpha_aggregation is invalid.")
    if voxel["preprocess_mode"] not in {"local", "global"}:
        raise ValueError("[ArmConfig] voxel.preprocess_mode is invalid.")
    if traj["alpha_aggregation"] not in {"mean", "top_n"}:
        raise ValueError("[ArmConfig] trajectory alpha_aggregation is invalid.")
    if (int(traj["iters"]) < 0 or float(traj["step_size"]) <= 0 or
            int(traj["samples_per_segment"]) < 2 or int(traj["alpha_top_n"]) <= 0):
        raise ValueError(
            "[ArmConfig] trajectory iters, step_size, or samples_per_segment is invalid.")
    if (float(traj["path_length_weight"]) < 0 or
            float(traj["collision_weight"]) < 0 or
            (float(traj["path_length_weight"]) == 0 and
             float(traj["collision_weight"]) == 0)):
        raise ValueError("[ArmConfig] trajectory weights must be nonnegative and not both zero.")
    if not 0 < float(sim["velocity_scale"]) <= 1:
        raise ValueError("[ArmConfig] simulation.velocity_scale must be in (0, 1].")
    if int(sim["physics_hz"]) <= 0 or float(sim["fallback_max_force"]) <= 0:
        raise ValueError("[ArmConfig] simulation physics_hz and force must be positive.")
    if not isinstance(sim["hold_on_collision"], bool):
        raise ValueError(
            "[ArmConfig] simulation.hold_on_collision must be true or false.")
    camera = sim["camera"]
    if camera["distance"] is not None and float(camera["distance"]) <= 0:
        raise ValueError(
            "[ArmConfig] simulation.camera.distance must be null or positive.")
    if camera["target"] is not None:
        _vec("simulation.camera.target", camera["target"], 3)
    ik = planning["ik"]
    if (int(ik["max_iterations"]) <= 0 or int(ik["restarts"]) < 0 or
            float(ik["damping"]) <= 0 or float(ik["step_size"]) <= 0 or
            float(ik["position_tolerance"]) <= 0 or
            float(ik["orientation_tolerance"]) <= 0):
        raise ValueError("[ArmConfig] planning.ik settings must be positive.")

    model_path = _resolve(config_path, model["model_path"], required=True)
    output_dir = model_path
    scene_mesh = _resolve(config_path, vis["mesh_path"])
    world_mesh = _resolve(config_path, sim["world_mesh_path"])
    if world_mesh is None:
        world_mesh = scene_mesh

    def output_path(value):
        if value is None:
            return None
        value = os.path.expanduser(os.fspath(value))
        return (os.path.abspath(value) if os.path.isabs(value)
                else os.path.abspath(os.path.join(output_dir, value)))

    if spheres["output"] is None or output["trajectory"] is None or output["report"] is None:
        raise ValueError("[ArmConfig] sphere and trajectory/report output paths are required.")

    return SimpleNamespace(
        raw=config,
        config_path=config_path,
        model_path=model_path,
        iteration=int(model["iteration"]),
        port=int(model["port"]),
        # A generated arm has no URDF on disk yet; the driver writes it to
        # generated_urdf_output and then fills this in.
        urdf_path=(None if arm["dof"] is not None
                   else _resolve(config_path, arm["urdf_path"], required=True)),
        dof=None if arm["dof"] is None else int(arm["dof"]),
        generated_link_lengths=generated["link_lengths"],
        generated_link_radius=float(generated["link_radius"]),
        generated_base_size=float(generated["base_size"]),
        generated_joint_limit_deg=float(generated["joint_limit_deg"]),
        generated_urdf_output=output_path(generated["output"]),
        package_dirs=[_resolve(config_path, p, required=True)
                      for p in arm["package_dirs"]],
        end_effector_link=str(arm["end_effector_link"]),
        base_pose=_pose("arm.base_pose", base_pose_value),
        random_base_pose=random_base_pose,
        random_base_position_min=spawn_min,
        random_base_position_max=spawn_max,
        random_base_randomize_yaw=bool(random_base["randomize_yaw"]),
        random_base_attempts=int(random_base["attempts"]),
        random_base_clearance=float(random_base["clearance"]),
        random_base_require_reach=bool(
            random_base["require_scene_within_reach"]),
        nominal_joints={str(k): float(v) for k, v in arm["nominal_joints"].items()},
        locked_joints={str(k): float(v) for k, v in arm["locked_joints"].items()},
        joint_limit_overrides=arm["joint_limit_overrides"],
        velocity_limit_overrides={
            str(k): float(v) for k, v in arm["velocity_limit_overrides"].items()},
        targets=targets,
        interactive_targets=interactive_targets,
        planner=planning["planner"],
        timeout=float(planning["timeout"]),
        planner_range=None if planning["range"] is None else float(planning["range"]),
        simplify=planning["simplify"],
        simplify_time=float(planning["simplify_time"]),
        revalidate_solution=bool(planning["revalidate_solution"]),
        motion_validation=planning["motion_validation"],
        max_joint_step=float(planning["max_joint_step"]),
        max_sphere_motion=(
            None if planning["max_sphere_motion"] is None
            else float(planning["max_sphere_motion"])),
        # None -> np.random.default_rng(None) draws from OS entropy, so runs
        # are not reproducible.
        random_seed=(None if planning["random_seed"] is None
                     else int(planning["random_seed"])),
        random_target_attempts=int(planning["random_target_attempts"]),
        random_target_clearance=float(planning["random_target_clearance"]),
        ik=SimpleNamespace(**planning["ik"]),
        collision_mode=collision["mode"],
        octomap_collision_backend=collision["octomap_backend"],
        sphere_padding=float(collision["sphere_padding"]),
        self_collision_clearance=float(collision["self_collision_clearance"]),
        self_collision_disabled_pairs=[
            tuple(map(str, pair)) for pair in collision["self_collision_disabled_pairs"]],
        sphere_source=spheres["source"],
        sphere_pitch=None if spheres["pitch"] is None else float(spheres["pitch"]),
        max_spheres_per_link=int(spheres["max_spheres_per_link"]),
        sphere_coverage_tolerance=float(spheres["coverage_tolerance"]),
        sphere_overrides=spheres["overrides"],
        sphere_output=output_path(spheres["output"]),
        render_alpha_threshold=float(spherical["alpha_threshold"]),
        render_width=int(spherical["width"]),
        render_height=int(spherical["height"]),
        render_cache_resolution=spherical["cache_resolution"],
        spherical_lipschitz_bound=bool(spherical["lipschitz_bound"]),
        spherical_angular_bound=bool(spherical["angular_bound"]),
        spherical_angular_radial_bins=int(spherical["angular_radial_bins"]),
        spherical_angular_dense_max_voxels=int(spherical["angular_dense_max_voxels"]),
        spherical_angular_debug_stats=bool(spherical["angular_debug_stats"]),
        spherical_bound_debug_stats=bool(spherical["bound_debug_stats"]),
        save_passed_alpha_dir=output_path(spherical["save_passed_alpha_dir"]),
        safety_radius=spherical["safety_radius"],
        voxel_alpha_min=float(voxel["alpha_min"]),
        voxel_alpha_aggregation=voxel["alpha_aggregation"],
        crop_min=voxel["crop_min"],
        crop_max=voxel["crop_max"],
        preprocess_voxel_map=bool(voxel["preprocess"]),
        voxel_preprocess_mode=voxel["preprocess_mode"],
        voxel_preprocess_max_voxels=int(voxel["preprocess_max_voxels"]),
        voxel_preprocess_keep_sh=bool(voxel["preprocess_keep_sh"]),
        voxel_preprocess_fill_value=float(voxel["preprocess_fill_value"]),
        optimize_trajectory=bool(traj["enabled"]),
        traj_opt_iters=int(traj["iters"]),
        traj_opt_step_size=float(traj["step_size"]),
        traj_opt_path_length_weight=float(traj["path_length_weight"]),
        traj_opt_collision_weight=float(traj["collision_weight"]),
        traj_opt_alpha_aggregation=traj["alpha_aggregation"],
        traj_opt_alpha_top_n=int(traj["alpha_top_n"]),
        traj_opt_samples_per_segment=int(traj["samples_per_segment"]),
        visualization_mode=vis["mode"],
        visualization_mesh_path=scene_mesh,
        max_visualization_voxels=int(vis["max_voxels"]),
        show_spheres=bool(vis["show_spheres"]),
        simulation_enabled=bool(sim["enabled"]),
        simulation_gui=bool(sim["gui"]),
        world_mesh_path=world_mesh,
        world_mesh_pose=_pose("simulation.world_mesh_pose", sim["world_mesh_pose"]),
        camera_distance=(
            None if camera["distance"] is None else float(camera["distance"])),
        camera_yaw=float(camera["yaw"]),
        camera_pitch=float(camera["pitch"]),
        camera_target=(
            None if camera["target"] is None
            else _vec("simulation.camera.target", camera["target"], 3)),
        physics_hz=int(sim["physics_hz"]),
        velocity_scale=float(sim["velocity_scale"]),
        fallback_max_force=float(sim["fallback_max_force"]),
        stop_on_collision=bool(sim["stop_on_collision"]),
        hold_on_collision=bool(sim["hold_on_collision"]),
        simulation_realtime=bool(sim["realtime"]),
        trajectory_output=output_path(output["trajectory"]),
        report_output=output_path(output["report"]),
    )
