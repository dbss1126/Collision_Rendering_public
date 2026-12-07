"""URDF-backed fixed-base manipulator kinematics and sphere geometry."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

try:
    import pinocchio as pin
except ImportError:  # pragma: no cover - exercised by dependency preflight
    pin = None

try:
    from yourdfpy import URDF
except ImportError:  # pragma: no cover
    URDF = None


@dataclass(frozen=True)
class LinkSphere:
    link_name: str
    center_local: tuple[float, float, float]
    radius: float
    source: str = "automatic"

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class JointSpec:
    name: str
    joint_id: int
    idx_q: int
    idx_v: int
    nq: int
    lower: float
    upper: float
    velocity: float
    continuous: bool


def rotation_from_xyzw(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm([x, y, z, w])
    if norm < 1e-12:
        raise ValueError("quaternion must have nonzero norm")
    x, y, z, w = np.array([x, y, z, w]) / norm
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x*x - 2*z*z, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)


def _xyzw_from_rotation(rotation):
    """Inverse of rotation_from_xyzw, via Pinocchio's quaternion order (wxyz)."""
    quaternion = pin.Quaternion(np.asarray(rotation, dtype=np.float64))
    quaternion.normalize()
    return np.array([quaternion.x, quaternion.y, quaternion.z, quaternion.w])


def rotation_about_z(angle):
    cos, sin = math.cos(float(angle)), math.sin(float(angle))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def _resolve_package_filename(urdf_dir, package_dirs):
    roots = [os.path.abspath(urdf_dir), *map(os.path.abspath, package_dirs)]

    def resolve(fname):
        value = os.fspath(fname)
        candidates = []
        if value.startswith("package://"):
            relative = value[len("package://"):]
            parts = relative.split("/", 1)
            for root in roots:
                candidates.append(os.path.join(root, relative))
                if len(parts) == 2:
                    candidates.append(os.path.join(root, parts[1]))
        elif os.path.isabs(value):
            candidates.append(value)
        else:
            candidates.extend(os.path.join(root, value) for root in roots)
        for candidate in candidates:
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
        return os.path.abspath(candidates[0] if candidates else value)

    return resolve


class ArmModel:
    """Maps a named serial URDF chain to planner vectors and link spheres."""

    def __init__(
            self,
            urdf_path: str,
            end_effector_link: str,
            *,
            base_pose=None,
            package_dirs=(),
            nominal_joints=None,
            locked_joints=None,
            joint_limit_overrides=None,
            velocity_limit_overrides=None):
        if pin is None:
            raise ImportError(
                "Robot-arm planning requires Pinocchio. Install it in the "
                "3dgs_un environment with: conda install -n 3dgs_un "
                "-c conda-forge pinocchio")
        if URDF is None:
            raise ImportError("Robot-arm planning requires yourdfpy.")
        self.urdf_path = os.path.abspath(os.fspath(urdf_path))
        self.end_effector_link = str(end_effector_link)
        self.package_dirs = list(package_dirs)
        self.model = pin.buildModelFromUrdf(self.urdf_path)
        self.data = self.model.createData()
        if not self.model.existFrame(self.end_effector_link):
            raise ValueError(
                f"end-effector link/frame {self.end_effector_link!r} "
                "does not exist in the URDF")
        self.end_effector_frame_id = self.model.getFrameId(self.end_effector_link)

        pose = base_pose or {
            "position": [0.0, 0.0, 0.0],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
        self.base_translation = np.asarray(pose["position"], dtype=np.float64)
        self.base_rotation = rotation_from_xyzw(pose["quaternion_xyzw"])
        self.base_se3 = pin.SE3(self.base_rotation, self.base_translation)

        handler = _resolve_package_filename(
            os.path.dirname(self.urdf_path), self.package_dirs)
        self._filename_handler = handler
        self.urdf = URDF.load(
            self.urdf_path,
            build_scene_graph=True,
            build_collision_scene_graph=True,
            load_meshes=True,
            load_collision_meshes=True,
            force_mesh=True,
            force_collision_mesh=True,
            filename_handler=handler)
        self._bullet_urdf_temp = None
        self.bullet_urdf_path = self._make_bullet_urdf(handler)

        self.nominal_joints = dict(nominal_joints or {})
        self.locked_joints = dict(locked_joints or {})
        self.joint_limit_overrides = dict(joint_limit_overrides or {})
        self.velocity_limit_overrides = dict(velocity_limit_overrides or {})
        self.joints = self._build_active_chain()
        self.joint_names = [joint.name for joint in self.joints]
        self.lower_limits = np.array([joint.lower for joint in self.joints])
        self.upper_limits = np.array([joint.upper for joint in self.joints])
        self.velocity_limits = np.array([joint.velocity for joint in self.joints])
        self.continuous_mask = np.array(
            [joint.continuous for joint in self.joints], dtype=bool)
        self._validate_named_joint_maps()
        self.nominal = self.named_to_active(self.nominal_joints, partial=True)
        self.spheres: list[LinkSphere] = []

    def _make_bullet_urdf(self, filename_handler):
        """Resolve mesh URIs because Bullet does not resolve ROS packages."""
        tree = ET.parse(self.urdf_path)
        changed = False
        for mesh in tree.getroot().iter("mesh"):
            filename = mesh.get("filename")
            if not filename:
                continue
            resolved = filename_handler(filename)
            if not os.path.isfile(resolved):
                raise FileNotFoundError(f"URDF mesh was not found: {resolved}")
            if resolved != filename:
                mesh.set("filename", resolved)
                changed = True
        if not changed:
            return self.urdf_path
        self._bullet_urdf_temp = tempfile.TemporaryDirectory(
            prefix="resolved_arm_urdf_")
        output = os.path.join(
            self._bullet_urdf_temp.name, os.path.basename(self.urdf_path))
        tree.write(output, encoding="utf-8", xml_declaration=True)
        return output

    def close(self):
        if getattr(self, "_bullet_urdf_temp", None) is not None:
            self._bullet_urdf_temp.cleanup()
            self._bullet_urdf_temp = None

    def __del__(self):  # pragma: no cover
        self.close()

    @property
    def dof(self):
        return len(self.joints)

    def _build_active_chain(self):
        frame = self.model.frames[self.end_effector_frame_id]
        joint_ids = []
        joint_id = int(frame.parentJoint)
        while joint_id > 0:
            joint_ids.append(joint_id)
            joint_id = int(self.model.parents[joint_id])
        joint_ids.reverse()
        result = []
        for jid in joint_ids:
            joint = self.model.joints[jid]
            if int(joint.nv) == 0:
                continue
            if int(joint.nv) != 1 or int(joint.nq) not in {1, 2}:
                raise ValueError(
                    f"joint {self.model.names[jid]!r} has nq={joint.nq}, "
                    f"nv={joint.nv}; v1 supports one-DOF serial joints only")
            name = str(self.model.names[jid])
            continuous = int(joint.nq) == 2
            idx_q, idx_v = int(joint.idx_q), int(joint.idx_v)
            if continuous:
                lower, upper = -math.pi, math.pi
            else:
                lower = float(self.model.lowerPositionLimit[idx_q])
                upper = float(self.model.upperPositionLimit[idx_q])
            if name in self.joint_limit_overrides:
                override = self.joint_limit_overrides[name]
                if not isinstance(override, (list, tuple)) or len(override) != 2:
                    raise ValueError(
                        f"joint_limit_overrides.{name} must be [lower, upper]")
                lower, upper = map(float, override)
            if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
                raise ValueError(
                    f"joint {name!r} needs finite increasing position limits")
            velocity = float(self.velocity_limit_overrides.get(
                name, self.model.velocityLimit[idx_v]))
            if not np.isfinite(velocity) or velocity <= 0:
                raise ValueError(
                    f"joint {name!r} needs a positive URDF velocity limit "
                    "or arm.velocity_limit_overrides entry")
            result.append(JointSpec(
                name, jid, idx_q, idx_v, int(joint.nq),
                lower, upper, velocity, continuous))
        if not result:
            raise ValueError("the selected base-to-end-effector chain has no active joints")
        return result

    def _validate_named_joint_maps(self):
        model_names = set(map(str, self.model.names))
        for label, mapping in (
                ("nominal_joints", self.nominal_joints),
                ("locked_joints", self.locked_joints)):
            unknown = sorted(set(mapping) - model_names)
            if unknown:
                raise ValueError(f"{label} contains unknown joints: {unknown}")

    def neutral_full(self):
        q = np.asarray(pin.neutral(self.model), dtype=np.float64).copy()
        for name, value in {**self.locked_joints, **self.nominal_joints}.items():
            jid = self.model.getJointId(name)
            joint = self.model.joints[jid]
            if joint.nq == 1:
                q[joint.idx_q] = float(value)
            elif joint.nq == 2 and joint.nv == 1:
                q[joint.idx_q:joint.idx_q + 2] = [
                    math.cos(float(value)), math.sin(float(value))]
        return q

    def active_to_full(self, active):
        active = np.asarray(active, dtype=np.float64).reshape(self.dof)
        q = self.neutral_full()
        for value, spec in zip(active, self.joints):
            if spec.continuous:
                q[spec.idx_q:spec.idx_q + 2] = [
                    math.cos(float(value)), math.sin(float(value))]
            else:
                q[spec.idx_q] = float(value)
        return q

    def full_to_active(self, q):
        q = np.asarray(q, dtype=np.float64)
        values = []
        for spec in self.joints:
            if spec.continuous:
                values.append(math.atan2(q[spec.idx_q + 1], q[spec.idx_q]))
            else:
                values.append(float(q[spec.idx_q]))
        return np.asarray(values)

    def named_to_active(self, values, *, partial=False, seed=None):
        unknown = sorted(set(values) - set(self.joint_names))
        if unknown:
            raise ValueError(f"joint target contains inactive or unknown joints: {unknown}")
        if seed is None:
            result = np.array([
                float(self.nominal_joints.get(
                    spec.name,
                    0.5 * (spec.lower + spec.upper)
                    if not spec.continuous else 0.0))
                for spec in self.joints])
        else:
            result = np.asarray(seed, dtype=np.float64).copy()
        for idx, spec in enumerate(self.joints):
            if spec.name in values:
                result[idx] = float(values[spec.name])
            elif not partial:
                raise ValueError(f"joint target is missing active joint {spec.name!r}")
        return self.project(result)

    def active_to_named(self, active):
        return dict(zip(self.joint_names, map(float, np.asarray(active))))

    def project(self, q):
        q = np.asarray(q, dtype=np.float64).copy()
        for idx, spec in enumerate(self.joints):
            if spec.continuous:
                q[idx] = (q[idx] + math.pi) % (2 * math.pi) - math.pi
            else:
                q[idx] = np.clip(q[idx], spec.lower, spec.upper)
        return q

    def clamp_bounded(self, q):
        """Clamp bounded joints without wrapping continuous joint trajectories."""
        q = np.asarray(q, dtype=np.float64).copy()
        bounded = ~self.continuous_mask
        q[bounded] = np.clip(
            q[bounded], self.lower_limits[bounded], self.upper_limits[bounded])
        return q

    def difference(self, a, b):
        delta = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
        delta[self.continuous_mask] = (
            delta[self.continuous_mask] + math.pi) % (2 * math.pi) - math.pi
        return delta

    def interpolate(self, a, b, t):
        return self.project(np.asarray(a) + float(t) * self.difference(a, b))

    def random_configuration(self, rng):
        return rng.uniform(self.lower_limits, self.upper_limits)

    def set_base_pose(self, position, rotation=None, quaternion_xyzw=None):
        """Move the mounted base in place.

        The base only enters FK through base_se3 at query time and nothing is
        cached, so re-placing the arm is far cheaper than rebuilding it.
        """
        if rotation is None:
            rotation = (self.base_rotation if quaternion_xyzw is None
                        else rotation_from_xyzw(quaternion_xyzw))
        self.base_translation = np.asarray(
            position, dtype=np.float64).reshape(3).copy()
        self.base_rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3).copy()
        self.base_se3 = pin.SE3(self.base_rotation, self.base_translation)

    def base_pose_dict(self):
        return {
            "position": self.base_translation.tolist(),
            "quaternion_xyzw": _xyzw_from_rotation(self.base_rotation).tolist(),
        }

    def estimate_reach(self, rng=None, samples=64):
        """Farthest any sphere surface gets from the base origin, by sampling.

        Independent of where the base is placed, since the base transform is
        rigid, so this can be computed once before spawn sampling.
        """
        if not self.spheres:
            return 0.0
        radii = np.asarray([sphere.radius for sphere in self.spheres])
        rng = np.random.default_rng(0) if rng is None else rng
        configurations = [np.asarray(self.nominal, dtype=np.float64)]
        configurations += [self.random_configuration(rng)
                           for _ in range(max(0, int(samples)))]
        reach = 0.0
        for active in configurations:
            offsets = self.sphere_centers(active) - self.base_translation
            reach = max(reach, float(
                (np.linalg.norm(offsets, axis=1) + radii).max()))
        return reach

    def _update_fk(self, active):
        pin.forwardKinematics(self.model, self.data, self.active_to_full(active))
        pin.updateFramePlacements(self.model, self.data)

    def frame_pose(self, active, link_name=None):
        self._update_fk(active)
        frame_id = (self.end_effector_frame_id if link_name is None
                    else self.model.getFrameId(link_name))
        local = self.data.oMf[frame_id]
        world = self.base_se3 * local
        return np.asarray(world.translation).copy(), np.asarray(world.rotation).copy()

    def sphere_centers(self, active):
        if not self.spheres:
            return np.empty((0, 3), dtype=np.float64)
        self._update_fk(active)
        centers = []
        for sphere in self.spheres:
            frame_id = self.model.getFrameId(sphere.link_name)
            world = self.base_se3 * self.data.oMf[frame_id]
            centers.append(
                np.asarray(world.translation) +
                np.asarray(world.rotation) @ np.asarray(sphere.center_local))
        return np.asarray(centers)

    def sphere_center_jacobians(self, active):
        """Return one world translational Jacobian (3 x DOF) per sphere."""
        q_full = self.active_to_full(active)
        pin.computeJointJacobians(self.model, self.data, q_full)
        pin.updateFramePlacements(self.model, self.data)
        active_cols = [spec.idx_v for spec in self.joints]
        result = []
        for sphere in self.spheres:
            frame_id = self.model.getFrameId(sphere.link_name)
            jac = np.asarray(pin.getFrameJacobian(
                self.model, self.data, frame_id,
                pin.ReferenceFrame.LOCAL_WORLD_ALIGNED))
            frame_world = self.base_se3 * self.data.oMf[frame_id]
            rotation = np.asarray(self.base_rotation)
            linear = rotation @ jac[:3, :]
            angular = rotation @ jac[3:, :]
            offset = np.asarray(frame_world.rotation) @ np.asarray(
                sphere.center_local)
            point_jac = linear - np.array([
                np.cross(offset, angular[:, col])
                for col in range(angular.shape[1])]).T
            result.append(point_jac[:, active_cols])
        return np.asarray(result)

    def end_effector_error(self, active, target_position, target_quaternion):
        self._update_fk(active)
        current = self.base_se3 * self.data.oMf[self.end_effector_frame_id]
        target = pin.SE3(
            rotation_from_xyzw(target_quaternion),
            np.asarray(target_position, dtype=np.float64))
        error = np.asarray(pin.log6(current.actInv(target)).vector)
        return error, current

    def solve_ik(
            self,
            position,
            quaternion_xyzw,
            *,
            seed,
            rng,
            is_valid=None,
            max_iterations=200,
            restarts=20,
            damping=1.0e-6,
            step_size=0.5,
            position_tolerance=1.0e-4,
            orientation_tolerance=1.0e-3):
        seeds = [self.project(seed)]
        seeds.extend(self.random_configuration(rng) for _ in range(int(restarts)))
        candidates = []
        active_cols = [spec.idx_v for spec in self.joints]
        for initial in seeds:
            q = initial.copy()
            for _ in range(int(max_iterations)):
                error, _ = self.end_effector_error(q, position, quaternion_xyzw)
                if (np.linalg.norm(error[:3]) <= float(position_tolerance) and
                        np.linalg.norm(error[3:]) <= float(orientation_tolerance)):
                    if is_valid is None or is_valid(q):
                        candidates.append(q.copy())
                    break
                q_full = self.active_to_full(q)
                jac = np.asarray(pin.computeFrameJacobian(
                    self.model, self.data, q_full,
                    self.end_effector_frame_id,
                    pin.ReferenceFrame.LOCAL))[:, active_cols]
                lhs = jac @ jac.T + float(damping) * np.eye(6)
                dq = jac.T @ np.linalg.solve(lhs, error)
                q = self.project(q + float(step_size) * dq)
        if not candidates:
            raise ValueError(
                "IK failed to find a joint-limit and collision-valid solution "
                f"for end-effector pose position={list(position)}")
        scale = np.maximum(self.upper_limits - self.lower_limits, 1e-9)
        return min(
            candidates,
            key=lambda candidate: float(np.linalg.norm(
                self.difference(seed, candidate) / scale)))

    def _link_mesh(self, link_name, source):
        link = self.urdf.link_map[link_name]
        geometries = list(link.collisions)
        if not geometries and source == "collision_then_visual":
            geometries = list(link.visuals)
        meshes = []
        for element in geometries:
            geometry = element.geometry
            if geometry.box is not None:
                mesh = trimesh.creation.box(extents=geometry.box.size)
            elif geometry.sphere is not None:
                mesh = trimesh.creation.icosphere(
                    subdivisions=2, radius=float(geometry.sphere.radius))
            elif geometry.cylinder is not None:
                mesh = trimesh.creation.cylinder(
                    radius=float(geometry.cylinder.radius),
                    height=float(geometry.cylinder.length))
            elif geometry.mesh is not None:
                filename = self._filename_handler(geometry.mesh.filename)
                if not os.path.isfile(filename):
                    raise FileNotFoundError(
                        f"URDF mesh for link {link_name!r} was not found: {filename}")
                loaded = trimesh.load(filename, force="scene")
                mesh = (loaded.dump(concatenate=True)
                        if isinstance(loaded, trimesh.Scene) else loaded)
                scale = geometry.mesh.scale
                if scale is not None:
                    mesh.apply_scale(np.asarray(scale, dtype=np.float64))
            else:
                continue
            mesh = mesh.copy()
            mesh.apply_transform(np.asarray(element.origin, dtype=np.float64))
            meshes.append(mesh)
        return trimesh.util.concatenate(meshes) if meshes else None

    def generate_spheres(
            self,
            *,
            pitch,
            max_spheres_per_link=128,
            source="collision_then_visual",
            overrides=None,
            coverage_tolerance=1.0e-6):
        if source == "urdf":
            if overrides:
                raise ValueError(
                    "sphere overrides cannot be combined with URDF planning "
                    "spheres; edit <planning_collision_spheres> instead")
            return self.load_urdf_planning_spheres()
        overrides = overrides or {}
        spheres = []
        covered_links = set()
        chain_links = [str(self.urdf.base_link)]
        # All BODY frames on the active joint chain, including the end effector.
        active_joint_ids = {spec.joint_id for spec in self.joints}
        for frame in self.model.frames:
            if (frame.type == pin.FrameType.BODY and
                    (int(frame.parentJoint) in active_joint_ids or
                     frame.name == self.end_effector_link)):
                chain_links.append(str(frame.name))
        chain_links = list(dict.fromkeys(chain_links))

        mesh_by_link = {}
        default_pitch = float(pitch) if pitch is not None else 0.05
        maximum = int(max_spheres_per_link)
        if maximum <= 0:
            raise ValueError("max_spheres_per_link must be positive")
        for link_name in chain_links:
            mesh = self._link_mesh(link_name, source)
            mesh_by_link[link_name] = mesh
            if mesh is None or len(mesh.vertices) == 0:
                continue
            points, radii = self._fit_surface_sphere_cover(
                mesh,
                pitch=default_pitch,
                maximum=maximum,
                tolerance=float(coverage_tolerance))
            spheres.extend(LinkSphere(
                link_name,
                tuple(map(float, center)),
                float(radius),
                "automatic")
                for center, radius in zip(points, radii))
            covered_links.add(link_name)

        for link_name, override in overrides.items():
            if link_name not in self.urdf.link_map:
                raise ValueError(f"sphere override references unknown link {link_name!r}")
            if link_name not in mesh_by_link:
                mesh_by_link[link_name] = self._link_mesh(link_name, source)
            if not isinstance(override, dict):
                raise ValueError(f"sphere override {link_name!r} must be a mapping")
            mode = override.get("mode", "replace")
            if mode not in {"replace", "append"}:
                raise ValueError(f"sphere override mode for {link_name!r} is invalid")
            if mode == "replace":
                spheres = [sphere for sphere in spheres
                           if sphere.link_name != link_name]
            for item in override.get("spheres", []):
                center = tuple(map(float, item["center"]))
                radius = float(item["radius"])
                if len(center) != 3 or radius <= 0:
                    raise ValueError(f"invalid sphere override for {link_name!r}")
                spheres.append(LinkSphere(
                    str(link_name), center, radius, f"override_{mode}"))
            covered_links.add(str(link_name))

        self.spheres = spheres
        self._audit_sphere_coverage(
            mesh_by_link, covered_links, float(coverage_tolerance))
        if not self.spheres:
            raise ValueError("no link spheres were generated from the URDF")
        return self.spheres

    def load_urdf_planning_spheres(self):
        """Load planning-only spheres embedded as non-collision URDF metadata.

        ``planning_collision_spheres`` is deliberately not represented by
        standard URDF ``<collision>`` elements.  Pinocchio and yourdfpy ignore
        this robot-level extension, while this planner consumes it for
        spherical-render and octomap checks.  PyBullet therefore continues to
        use only the robot's original mesh collision geometry.
        """
        root = ET.parse(self.urdf_path).getroot()
        container = root.find("planning_collision_spheres")
        if container is None:
            raise ValueError(
                "URDF sphere source requested, but the URDF has no "
                "<planning_collision_spheres> element")

        spheres = []
        for index, element in enumerate(container.findall("sphere")):
            link_name = element.get("link")
            if not link_name or link_name not in self.urdf.link_map:
                raise ValueError(
                    f"planning sphere {index} references unknown link "
                    f"{link_name!r}")
            xyz = element.get("xyz", "").split()
            if len(xyz) != 3:
                raise ValueError(
                    f"planning sphere {index} xyz must contain three numbers")
            center = tuple(float(value) for value in xyz)
            radius = float(element.get("radius", "nan"))
            if (not all(np.isfinite(center)) or
                    not np.isfinite(radius) or radius <= 0.0):
                raise ValueError(f"planning sphere {index} is invalid")
            spheres.append(LinkSphere(
                str(link_name), center, radius, "urdf_planning"))

        if not spheres:
            raise ValueError("URDF contains no positive-radius planning spheres")
        self.spheres = spheres
        return self.spheres

    @staticmethod
    def _surface_cover_points(mesh, max_edge):
        """Densely and deterministically sample every collision triangle."""
        vertices, faces = trimesh.remesh.subdivide_to_size(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
            max_edge=float(max_edge),
            max_iter=12)
        triangles = vertices[faces]
        actual_max_edge = max(
            float(np.linalg.norm(
                triangles[:, 0] - triangles[:, 1], axis=1).max()),
            float(np.linalg.norm(
                triangles[:, 1] - triangles[:, 2], axis=1).max()),
            float(np.linalg.norm(
                triangles[:, 2] - triangles[:, 0], axis=1).max()))
        # Imported DAE files contain many duplicate vertices at normal and
        # material seams. Removing them prevents those seams from biasing the
        # spatial fit while rounding only far below collision tolerances.
        points = np.unique(np.round(vertices, decimals=12), axis=0)
        return points, actual_max_edge / math.sqrt(3.0)

    @staticmethod
    def _nearest_centers(points, centers, chunk=16_384):
        labels = np.empty(len(points), dtype=np.int64)
        distances_sq = np.empty(len(points), dtype=np.float64)
        for start in range(0, len(points), int(chunk)):
            block = points[start:start + int(chunk)]
            distance = np.sum(
                (block[:, None, :] - centers[None, :, :]) ** 2,
                axis=2)
            labels[start:start + len(block)] = np.argmin(distance, axis=1)
            distances_sq[start:start + len(block)] = np.min(distance, axis=1)
        return labels, distances_sq

    @classmethod
    def _fit_surface_sphere_cover(
            cls,
            mesh,
            *,
            pitch,
            maximum,
            tolerance=1e-6,
            lloyd_iterations=12):
        """Fit variable-radius spheres to a collision mesh surface.

        The old cover circumscribed filled voxels, so enforcing a sphere-count
        cap enlarged *every* sphere on a complex link. Here collision triangles
        are subdivided to a known maximum edge length and clustered spatially.
        Each cluster gets only the radius needed by its assigned surface, plus
        the maximum unsampled distance inside a subdivided triangle. This keeps
        coverage conservative while allowing narrow and bulky regions of one
        link to use different radii.
        """
        pitch = float(pitch)
        maximum = int(maximum)
        if not np.isfinite(pitch) or pitch <= 0.0:
            raise ValueError("sphere pitch must be finite and positive")
        if maximum <= 0:
            raise ValueError("maximum sphere count must be positive")

        max_edge = pitch / 3.0
        samples, surface_guard = cls._surface_cover_points(mesh, max_edge)
        if not len(samples):
            raise ValueError("collision mesh produced no surface samples")
        count = min(maximum, len(samples))

        # Deterministic farthest-point initialization spreads centers over the
        # whole link before Lloyd refinement. This is less sensitive to uneven
        # triangle density than taking the first imported mesh vertices.
        cloud_center = samples.mean(axis=0)
        first = int(np.argmax(np.sum((samples - cloud_center) ** 2, axis=1)))
        centers = [samples[first]]
        minimum_sq = np.sum((samples - centers[0]) ** 2, axis=1)
        for _ in range(1, count):
            next_index = int(np.argmax(minimum_sq))
            next_center = samples[next_index]
            centers.append(next_center)
            minimum_sq = np.minimum(
                minimum_sq,
                np.sum((samples - next_center) ** 2, axis=1))
        centers = np.asarray(centers, dtype=np.float64)

        for _ in range(max(0, int(lloyd_iterations))):
            labels, _ = cls._nearest_centers(samples, centers)
            updated = centers.copy()
            for index in range(count):
                assigned = samples[labels == index]
                if len(assigned):
                    updated[index] = assigned.mean(axis=0)
            if np.allclose(updated, centers, rtol=0.0, atol=1e-10):
                centers = updated
                break
            centers = updated

        labels, _ = cls._nearest_centers(samples, centers)
        # For a triangle whose longest edge is <= max_edge, every interior
        # point is within max_edge/sqrt(3) of a vertex (the equilateral case is
        # the worst). Adding this guard extends discrete sample coverage to the
        # complete continuous triangle surface.
        radii = np.empty(count, dtype=np.float64)
        for index in range(count):
            assigned = samples[labels == index]
            if not len(assigned):  # Defensive; farthest-point seeds are unique.
                radii[index] = surface_guard + float(tolerance)
            else:
                radii[index] = (
                    np.linalg.norm(assigned - centers[index], axis=1).max()
                    + surface_guard
                    + float(tolerance))
        return centers, radii

    def _audit_sphere_coverage(self, mesh_by_link, covered_links, tolerance):
        by_link = {}
        for sphere in self.spheres:
            by_link.setdefault(sphere.link_name, []).append(sphere)
        for link_name in covered_links:
            mesh = mesh_by_link.get(link_name)
            if mesh is None or not len(mesh.vertices):
                continue
            link_spheres = by_link.get(link_name, [])
            if not link_spheres:
                raise ValueError(f"link {link_name!r} has geometry but no spheres")
            centers = np.asarray([sphere.center_local for sphere in link_spheres])
            radii = np.asarray([sphere.radius for sphere in link_spheres])
            vertices = np.asarray(mesh.vertices)
            chunk = 4096
            for start in range(0, len(vertices), chunk):
                distance = np.linalg.norm(
                    vertices[start:start + chunk, None, :] -
                    centers[None, :, :], axis=2)
                if np.any(np.min(distance - radii[None, :], axis=1) > tolerance):
                    raise ValueError(
                        f"sphere coverage audit failed for link {link_name!r}; "
                        "reduce sphere_model.pitch or adjust its override")

    def write_spheres(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            json.dump({
                "urdf_path": self.urdf_path,
                "end_effector_link": self.end_effector_link,
                "spheres": [sphere.to_dict() for sphere in self.spheres],
            }, stream, indent=2)
