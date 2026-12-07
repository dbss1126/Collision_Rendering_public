"""Collision composition for a sphere-covered articulated robot."""

from __future__ import annotations

import collections
import math
import os
import tempfile

import numpy as np
import trimesh

try:
    import pybullet as pyb
except ImportError:  # pragma: no cover
    pyb = None

try:
    import open3d as o3d
except ImportError:  # pragma: no cover
    o3d = None


def mesh_as_obj(mesh_path, directory):
    """Return an OBJ path suitable for PyBullet's concave mesh loader."""
    mesh_path = os.path.abspath(os.fspath(mesh_path))
    if mesh_path.lower().endswith(".obj"):
        return mesh_path
    loaded = trimesh.load(mesh_path, force="scene")
    mesh = loaded.dump(concatenate=True) if isinstance(
        loaded, trimesh.Scene) else loaded
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.vertices):
        raise ValueError(f"world collision mesh is empty: {mesh_path}")
    output = os.path.join(directory, "world_collision.obj")
    mesh.export(output)
    return output


class GroundTruthMeshCollision:
    """Per-sphere collision against a ground-truth triangle mesh.

    Builds one Open3D raycasting scene and reuses it, so rejection sampling
    stays cheap. conservativeness.mesh_sphere_collisions is the equivalent for
    the drone demo but assumes a single shared radius and rebuilds its scene per
    call, neither of which suits per-link sphere radii in a sampling loop.
    """

    def __init__(self, mesh, *, clearance=0.0, mesh_path=None):
        if o3d is None:
            raise ImportError(
                "ground-truth mesh checking requires open3d")
        self.mesh_path = mesh_path
        self.clearance = float(clearance)
        self.watertight = bool(mesh.is_watertight)
        self.face_count = int(len(mesh.faces))
        self._scene = o3d.t.geometry.RaycastingScene()
        self._scene.add_triangles(
            o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
            o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)))
        if not self.watertight:
            print("[GT][WARN] mesh is not watertight; falling back to unsigned "
                  "distance, so sphere centers inside the surface are not "
                  "reported as collisions.")

    def distances(self, centers):
        """Signed distance when watertight (negative inside), else unsigned."""
        query = o3d.core.Tensor(
            np.asarray(centers, dtype=np.float32).reshape(-1, 3))
        values = (self._scene.compute_signed_distance(query) if self.watertight
                  else self._scene.compute_distance(query))
        return values.numpy().astype(np.float64)

    def clearances(self, centers, radii, clearance=None):
        """Per-sphere clearance; `clearance` overrides the default margin."""
        radii = np.asarray(radii, dtype=np.float64).reshape(-1)
        margin = self.clearance if clearance is None else float(clearance)
        return self.distances(centers) - (radii + margin)

    def min_clearance(self, centers, radii, clearance=None):
        values = self.clearances(centers, radii, clearance)
        return float(values.min()) if len(values) else float("inf")

    def in_collision(self, centers, radii, clearance=None):
        return self.min_clearance(centers, radii, clearance) < 0.0


class PyBulletArmCollision:
    """Headless URDF mesh self-collision checker used during planning."""

    def __init__(
            self,
            urdf_path,
            base_pose,
            *,
            clearance=0.0,
            disabled_pairs=()):
        if pyb is None:
            raise ImportError(
                "Robot-arm planning requires pybullet. Install it in the "
                "3dgs_un environment with: pip install pybullet")
        self.client = pyb.connect(pyb.DIRECT)
        if self.client < 0:
            raise RuntimeError("could not connect to PyBullet DIRECT")
        self.clearance = float(clearance)
        flags = (
            pyb.URDF_USE_SELF_COLLISION |
            pyb.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT)
        self.body = pyb.loadURDF(
            os.path.abspath(urdf_path),
            basePosition=base_pose["position"],
            baseOrientation=base_pose["quaternion_xyzw"],
            useFixedBase=True,
            flags=flags,
            physicsClientId=self.client)
        if self.body < 0:
            raise ValueError(f"PyBullet failed to load URDF: {urdf_path}")
        self.joint_index = {}
        self.link_index = {
            pyb.getBodyInfo(self.body, physicsClientId=self.client)[0].decode(): -1}
        for index in range(pyb.getNumJoints(
                self.body, physicsClientId=self.client)):
            info = pyb.getJointInfo(
                self.body, index, physicsClientId=self.client)
            self.joint_index[info[1].decode()] = index
            self.link_index[info[12].decode()] = index
        self.disabled_pairs = {
            frozenset((self._link_id(a), self._link_id(b)))
            for a, b in disabled_pairs}
        self.last_contacts = []

    def _link_id(self, name):
        if name not in self.link_index:
            raise ValueError(f"unknown PyBullet link in disabled pair: {name!r}")
        return self.link_index[name]

    def close(self):
        if self.client is not None:
            try:
                pyb.disconnect(self.client)
            finally:
                self.client = None

    def __del__(self):  # pragma: no cover - defensive cleanup
        if getattr(self, "client", None) is not None:
            self.close()

    def set_configuration(self, joint_values):
        for name, value in joint_values.items():
            if name not in self.joint_index:
                raise ValueError(f"PyBullet URDF has no joint {name!r}")
            pyb.resetJointState(
                self.body, self.joint_index[name], float(value),
                physicsClientId=self.client)
        pyb.performCollisionDetection(physicsClientId=self.client)

    def in_self_collision(self, joint_values):
        self.set_configuration(joint_values)
        if self.clearance > 0:
            contacts = pyb.getClosestPoints(
                self.body, self.body, self.clearance,
                physicsClientId=self.client)
        else:
            contacts = pyb.getContactPoints(
                self.body, self.body, physicsClientId=self.client)
        accepted = []
        for contact in contacts:
            link_a, link_b = int(contact[3]), int(contact[4])
            if link_a == link_b:
                continue
            if frozenset((link_a, link_b)) in self.disabled_pairs:
                continue
            accepted.append(contact)
        self.last_contacts = accepted
        return bool(accepted)


class PyBulletArmSceneCollision:
    """Headless original-URDF-mesh collision against a static scene mesh.

    This checker is intentionally separate from :class:`ArmStateValidity`.
    It gates simulation endpoints without changing spherical-render/octomap
    state and motion validation inside OMPL.
    """

    def __init__(
            self,
            urdf_path,
            base_pose,
            *,
            world_mesh_path,
            world_mesh_pose,
            clearance=0.0):
        if pyb is None:
            raise ImportError("robot-scene mesh checking requires pybullet")
        if not world_mesh_path or not os.path.isfile(world_mesh_path):
            raise FileNotFoundError(
                f"robot-scene collision mesh was not found: {world_mesh_path}")
        self.client = pyb.connect(pyb.DIRECT)
        if self.client < 0:
            raise RuntimeError("could not connect to PyBullet DIRECT")
        self._temp = tempfile.TemporaryDirectory(prefix="arm_scene_check_")
        self.clearance = float(clearance)
        self.last_contacts = []
        try:
            self.body = pyb.loadURDF(
                os.path.abspath(urdf_path),
                basePosition=base_pose["position"],
                baseOrientation=base_pose["quaternion_xyzw"],
                useFixedBase=True,
                physicsClientId=self.client)
            if self.body < 0:
                raise ValueError(f"PyBullet failed to load URDF: {urdf_path}")
            self.joint_index = {}
            self.link_names = {
                -1: pyb.getBodyInfo(
                    self.body, physicsClientId=self.client)[0].decode()}
            for index in range(pyb.getNumJoints(
                    self.body, physicsClientId=self.client)):
                info = pyb.getJointInfo(
                    self.body, index, physicsClientId=self.client)
                self.joint_index[info[1].decode()] = index
                self.link_names[index] = info[12].decode()

            mesh_obj = mesh_as_obj(world_mesh_path, self._temp.name)
            shape = pyb.createCollisionShape(
                pyb.GEOM_MESH,
                fileName=mesh_obj,
                flags=pyb.GEOM_FORCE_CONCAVE_TRIMESH,
                physicsClientId=self.client)
            self.world = pyb.createMultiBody(
                baseMass=0.0,
                baseCollisionShapeIndex=shape,
                basePosition=world_mesh_pose["position"],
                baseOrientation=world_mesh_pose["quaternion_xyzw"],
                physicsClientId=self.client)
        except Exception:
            self.close()
            raise

    def close(self):
        if getattr(self, "client", None) is not None:
            try:
                pyb.disconnect(self.client)
            finally:
                self.client = None
        if getattr(self, "_temp", None) is not None:
            self._temp.cleanup()
            self._temp = None

    def __del__(self):  # pragma: no cover - defensive cleanup
        self.close()

    def set_configuration(self, joint_values):
        for name, value in joint_values.items():
            if name not in self.joint_index:
                raise ValueError(f"PyBullet URDF has no joint {name!r}")
            pyb.resetJointState(
                self.body, self.joint_index[name], float(value),
                physicsClientId=self.client)
        pyb.performCollisionDetection(physicsClientId=self.client)

    def contact_records(self, joint_values):
        """Return JSON-safe contacts for one named joint configuration."""
        self.set_configuration(joint_values)
        if self.clearance > 0.0:
            contacts = pyb.getClosestPoints(
                self.body, self.world, self.clearance,
                physicsClientId=self.client)
        else:
            contacts = pyb.getContactPoints(
                self.body, self.world, physicsClientId=self.client)
        self.last_contacts = list(contacts)
        return [{
            "robot_link": self.link_names.get(
                int(contact[3]), str(contact[3])),
            "robot_link_index": int(contact[3]),
            "distance": float(contact[8]),
            "position_on_robot": list(map(float, contact[5])),
            "position_on_world": list(map(float, contact[6])),
            "normal_on_world": list(map(float, contact[7])),
        } for contact in contacts]

    def failure(self, joint_values):
        contacts = self.contact_records(joint_values)
        if not contacts:
            return None
        deepest = min(contacts, key=lambda item: item["distance"])
        return {
            "type": "scene_mesh",
            "contact_count": len(contacts),
            "links": sorted({item["robot_link"] for item in contacts}),
            "min_distance": float(deepest["distance"]),
            "contact_position": deepest["position_on_world"],
            "contacts": contacts,
        }


class ArmStateValidity:
    """Combines sparse-field sphere checks and mesh self-collision."""

    def __init__(self, arm, environment_checker, self_checker, *, padding=0.0):
        self.arm = arm
        self.environment_checker = environment_checker
        self.self_checker = self_checker
        self.padding = float(padding)
        self.num_state_checks = 0
        self.num_motion_checks = 0
        self.last_failure = None
        # Move-to-front order of sphere indices: a sphere that blocked a state
        # is queried first next time, since nearby states tend to fail on it.
        self._sphere_order = list(range(len(arm.spheres)))

    def _sphere_margins(self):
        return np.asarray(
            [float(sphere.radius) + self.padding for sphere in self.arm.spheres],
            dtype=np.float64)

    def _priority_order(self):
        if len(self._sphere_order) != len(self.arm.spheres):
            self._sphere_order = list(range(len(self.arm.spheres)))
        return self._sphere_order

    def _promote(self, index):
        order = self._priority_order()
        if order[0] != index:
            order.remove(index)
            order.insert(0, index)

    def _cached_mask(self, centers, margins):
        """Which sphere queries the environment checker answers from its cache."""
        checker = self.environment_checker
        cache = getattr(checker, "cache", None)
        cache_keys = getattr(checker, "_cache_keys", None)
        cached = np.zeros((len(centers),), dtype=bool)
        if len(centers) == 0 or not cache or not callable(cache_keys):
            return cached
        # is_occupied clamps the margin the same way before keying the cache.
        keys = cache_keys(
            np.asarray(centers).reshape(-1, 3),
            np.maximum(np.asarray(margins).reshape(-1), 1e-6))
        if keys is not None:
            cached[:] = [key in cache for key in keys]
        return cached

    def _render_hints(self, centers, margins, cached=None):
        """Batched empty-space prefilter for sphere queries, or None.

        False entries are guaranteed free without a render, so passing them to
        is_occupied as `_needs_render` leaves every decision unchanged.
        """
        checker = self.environment_checker
        can_prefilter = getattr(checker, "_can_prefilter_empty", None)
        prefilter = getattr(checker, "_points_need_render", None)
        if (len(centers) == 0 or not callable(can_prefilter) or
                not callable(prefilter) or not can_prefilter()):
            return None
        centers = np.asarray(centers).reshape(-1, 3)
        # is_occupied clamps the margin the same way before rendering.
        margins = np.maximum(np.asarray(margins).reshape(-1), 1e-6)
        if cached is None:
            cached = self._cached_mask(centers, margins)
        needs = np.ones((len(centers),), dtype=bool)
        # Cached queries never consult the hint, so only prefilter the rest;
        # a fully cached state then costs no GPU round trip.
        pending = ~cached
        if pending.any():
            needs[pending] = np.asarray(
                prefilter(centers[pending], margins[pending]), dtype=bool)
        return needs

    def _environment_plan(self, q, centers=None, needs_render=None):
        """Sphere queries split into cheap and expensive, each by priority.

        Cheap queries are answered from the checker's cache or proven empty by
        the prefilter; expensive ones need a local-model build and render. A
        checker exposing neither cache nor prefilter is treated as all
        expensive. The cache is read now, not when `needs_render` was batched,
        so states checked earlier in a motion make later ones cheaper.
        """
        if centers is None:
            centers = self.arm.sphere_centers(q)
        margins = self._sphere_margins()
        cheap = self._cached_mask(centers, margins)
        if needs_render is None:
            needs_render = self._render_hints(centers, margins, cached=cheap)
        if needs_render is not None:
            cheap = cheap | ~np.asarray(needs_render, dtype=bool)
        order = self._priority_order()
        return {
            "centers": centers,
            "margins": margins,
            "needs_render": needs_render,
            "cheap": [index for index in order if cheap[index]],
            "expensive": [index for index in order if not cheap[index]],
        }

    def environment_collision(self, q, *, centers=None, needs_render=None):
        plan = self._environment_plan(q, centers, needs_render)
        return (self._environment_collision_at(plan, plan["cheap"]) or
                self._environment_collision_at(plan, plan["expensive"]))

    def _environment_collision_at(self, plan, indices):
        centers, margins = plan["centers"], plan["margins"]
        needs_render = plan["needs_render"]
        for index in indices:
            center = centers[index]
            sphere = self.arm.spheres[index]
            radius = float(margins[index])
            if needs_render is None:
                occupied = self.environment_checker.is_occupied(
                    center, margin=radius)
            else:
                occupied = self.environment_checker.is_occupied(
                    center, margin=radius,
                    _needs_render=bool(needs_render[index]))
            if occupied:
                self._promote(index)
                self.last_failure = {
                    "type": "environment",
                    "sphere_index": index,
                    "link": sphere.link_name,
                    "center": center.tolist(),
                    "radius": radius,
                }
                for source_name, output_name in (
                        ("last_alpha_raw", "alpha_raw"),
                        ("last_alpha_test", "alpha_test"),
                        ("alpha_threshold", "alpha_threshold")):
                    value = getattr(
                        self.environment_checker, source_name, None)
                    if value is not None:
                        self.last_failure[output_name] = float(value)
                return True
        return False

    def self_collision(self, q):
        if self.self_checker is None:
            return False
        collided = self.self_checker.in_self_collision(
            self.arm.active_to_named(q))
        if collided:
            self.last_failure = {
                "type": "self_collision",
                "contact_count": len(self.self_checker.last_contacts),
            }
        return collided

    def is_valid(self, q, *, centers=None, needs_render=None):
        """Check the state, cheapest test first; the verdict is order-free.

        Order: joint limits, cached/prefiltered sphere queries, mesh
        self-collision, then sphere queries that need a render. When several
        tests fail, `last_failure` reports the first one reached.
        `centers`/`needs_render` let motion checks reuse batched FK/prefilter.
        """
        self.num_state_checks += 1
        q = np.asarray(q, dtype=np.float64)
        eps = 1e-9
        bounded = ~self.arm.continuous_mask
        if (np.any(q[bounded] < self.arm.lower_limits[bounded] - eps) or
                np.any(q[bounded] > self.arm.upper_limits[bounded] + eps)):
            self.last_failure = {"type": "joint_limits"}
            return False
        plan = self._environment_plan(q, centers, needs_render)
        if self._environment_collision_at(plan, plan["cheap"]):
            return False
        if self.self_collision(q):
            return False
        if self._environment_collision_at(plan, plan["expensive"]):
            return False
        self.last_failure = None
        return True

    def motion_samples(
            self,
            a,
            b,
            *,
            max_joint_step,
            max_sphere_motion):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        joint_steps = int(math.ceil(
            np.max(np.abs(self.arm.difference(a, b))) /
            max(float(max_joint_step), 1e-9)))
        center_a = self.arm.sphere_centers(a)
        center_b = self.arm.sphere_centers(b)
        if len(center_a):
            sphere_steps = int(math.ceil(
                np.max(np.linalg.norm(center_b - center_a, axis=1)) /
                max(float(max_sphere_motion), 1e-9)))
        else:
            sphere_steps = 1
        steps = max(1, joint_steps, sphere_steps)
        return np.asarray([
            self.arm.interpolate(a, b, t)
            for t in np.linspace(0.0, 1.0, steps + 1)])

    def motion_is_valid(
            self,
            a,
            b,
            *,
            max_joint_step,
            max_sphere_motion):
        """Check every interpolated state, in bisection order.

        The verdict matches checking the states in sequence; bisection only
        reaches a blocked state sooner. All sphere centers along the motion go
        through one batched prefilter instead of one per state.
        """
        self.num_motion_checks += 1
        samples = self.motion_samples(
            a, b,
            max_joint_step=max_joint_step,
            max_sphere_motion=max_sphere_motion)
        centers = [self.arm.sphere_centers(q) for q in samples]
        sphere_count = len(self.arm.spheres)
        needs_render = None
        if sphere_count:
            flat_needs = self._render_hints(
                np.concatenate(centers),
                np.tile(self._sphere_margins(), len(samples)))
            if flat_needs is not None:
                needs_render = flat_needs.reshape(len(samples), sphere_count)
        for index in _bisection_order(len(samples)):
            if not self.is_valid(
                    samples[index],
                    centers=centers[index],
                    needs_render=(None if needs_render is None
                                  else needs_render[index])):
                return False
        return True


def _bisection_order(count):
    """Indices 0..count-1: last, then breadth-first midpoints, then first.

    The start state is usually an already-validated tree node, so it goes last.
    """
    if count <= 1:
        return list(range(count))
    order = [count - 1]
    intervals = collections.deque([(0, count - 1)])
    while intervals:
        low, high = intervals.popleft()
        if high - low < 2:
            continue
        middle = (low + high) // 2
        order.append(middle)
        intervals.append((low, middle))
        intervals.append((middle, high))
    order.append(0)
    return order
