"""Standard joint-space planning against ground-truth meshes.

The MoveIt default stack, without ROS: OMPL plans in joint space with its
stock DiscreteMotionValidator, and every state is checked by Pinocchio +
hpp-fcl (an FCL fork) on the URDF's real collision meshes and the scene mesh.
Nothing here uses the learned SVRaster field or planning spheres, so it serves
as the ground truth for robot_arm_gt_plan.py.
"""

from __future__ import annotations

import os
import re
import tempfile
import time

import hppfcl
import numpy as np
import pinocchio as pin
from ompl import base as ob
from ompl import geometric as og
from ompl import util as ou


# CLI name -> OMPL class name; only those present in the installed bindings
# are offered (this build has no Lazy* planners).
_PLANNER_CLASSES = {
    "rrtconnect": "RRTConnect",
    "rrt": "RRT",
    "rrtstar": "RRTstar",
    "informedrrtstar": "InformedRRTstar",
    "bitstar": "BITstar",
    "prm": "PRM",
    "prmstar": "PRMstar",
    "fmt": "FMT",
    "kpiece": "KPIECE1",
    "bkpiece": "BKPIECE1",
    "lbkpiece": "LBKPIECE1",
}
PLANNERS = {name: getattr(og, cls) for name, cls in _PLANNER_CLASSES.items()
            if hasattr(og, cls)}


# ---------------------------------------------------------------------------
# URDF
# ---------------------------------------------------------------------------
def resolve_urdf_xml(urdf_path):
    """URDF text with every package:// and relative mesh path made absolute.

    Mirrors robot_collision/arm_model.py::_resolve_package_filename: a
    package://pkg/rest URI resolves to <urdf_dir>/pkg/rest or <urdf_dir>/rest.
    """
    urdf_path = os.path.abspath(os.fspath(urdf_path))
    root = os.path.dirname(urdf_path)
    with open(urdf_path, "r", encoding="utf-8") as stream:
        text = stream.read()

    def resolve(match):
        value = match.group(2)
        if value.startswith("package://"):
            relative = value[len("package://"):]
            candidates = [os.path.join(root, relative)]
            if "/" in relative:
                candidates.append(os.path.join(root, relative.split("/", 1)[1]))
        elif os.path.isabs(value):
            candidates = [value]
        else:
            candidates = [os.path.join(root, value)]
        for candidate in candidates:
            if os.path.isfile(candidate):
                return f'{match.group(1)}"{os.path.abspath(candidate)}"'
        raise FileNotFoundError(f"URDF mesh not found: {value} (tried {candidates})")

    return re.sub(r'(filename=)"([^"]+)"', resolve, text)


def write_resolved_urdf(urdf_path, directory):
    """Resolved URDF on disk (PyBullet cannot resolve package:// URIs)."""
    output = os.path.join(directory, os.path.basename(os.fspath(urdf_path)))
    with open(output, "w", encoding="utf-8") as stream:
        stream.write(resolve_urdf_xml(urdf_path))
    return output


def se3_from_pose(pose):
    """SE3 from {'position': xyz, 'quaternion_xyzw': xyzw} (identity if None)."""
    if pose is None:
        return pin.SE3.Identity()
    x, y, z, w = (float(v) for v in pose["quaternion_xyzw"])
    rotation = pin.Quaternion(w, x, y, z).normalized().toRotationMatrix()
    return pin.SE3(rotation, np.asarray(pose["position"], dtype=np.float64))


# ---------------------------------------------------------------------------
# Collision checking
# ---------------------------------------------------------------------------
class MeshCollisionChecker:
    """Robot collision meshes vs. scene mesh and vs. themselves (hpp-fcl BVH).

    The scene is expressed in the robot base frame (placement = base_pose^-1),
    so the model stays fixed-base. Self-collision pairs are filtered like the
    MoveIt Setup Assistant: adjacent links and pairs that collide in almost
    every random configuration are allowed to touch.
    """

    SCENE_NAME = "scene"

    def __init__(self, urdf_path, scene_mesh_path, *, base_pose=None,
                 clearance=0.0, acm_samples=2000, acm_always_fraction=0.95,
                 seed=0):
        xml = resolve_urdf_xml(urdf_path)
        self.urdf_path = os.path.abspath(os.fspath(urdf_path))
        self.scene_mesh_path = os.path.abspath(os.fspath(scene_mesh_path))
        self.model = pin.buildModelFromXML(xml)
        if self.model.nq != self.model.nv:
            raise ValueError("only revolute/prismatic joints are supported "
                             "(continuous joints have nq != nv)")
        self.geom = pin.buildGeomFromUrdfString(
            self.model, xml, pin.GeometryType.COLLISION)
        self.robot_ids = list(range(self.geom.ngeoms))
        scene = hppfcl.MeshLoader().load(self.scene_mesh_path)
        self.scene_id = self.geom.addGeometryObject(pin.GeometryObject(
            self.SCENE_NAME, 0, 0, se3_from_pose(base_pose).inverse(), scene))
        self.joint_names = list(self.model.names)[1:]
        self.dof = self.model.nq
        self.lower = np.asarray(self.model.lowerPositionLimit, dtype=np.float64)
        self.upper = np.asarray(self.model.upperPositionLimit, dtype=np.float64)
        self.clearance = float(clearance)

        self.geom.addAllCollisionPairs()
        self._remove_pairs(self._adjacent_pairs())
        self.data = self.model.createData()
        self.gdata = pin.GeometryData(self.geom)
        self.allowed_always = self._always_colliding_pairs(
            acm_samples, acm_always_fraction, seed)
        self._remove_pairs(self.allowed_always)
        self.gdata = pin.GeometryData(self.geom)
        for index, pair in enumerate(self.geom.collisionPairs):
            if self.scene_id in (pair.first, pair.second):
                self.gdata.collisionRequests[index].security_margin = self.clearance
        self.num_checks = 0
        self.check_seconds = 0.0

    # -- allowed-collision matrix -------------------------------------------
    def _adjacent_pairs(self):
        parents = self.model.parents
        pairs = []
        for i in self.robot_ids:
            for j in self.robot_ids[i + 1:]:
                a = self.geom.geometryObjects[i].parentJoint
                b = self.geom.geometryObjects[j].parentJoint
                if a == b or parents[a] == b or parents[b] == a:
                    pairs.append((i, j))
        return pairs

    def _always_colliding_pairs(self, samples, fraction, seed):
        robot_pairs = [
            index for index, pair in enumerate(self.geom.collisionPairs)
            if self.scene_id not in (pair.first, pair.second)]
        if not robot_pairs or samples <= 0:
            return []
        rng = np.random.default_rng(seed)
        hits = np.zeros(len(robot_pairs))
        for _ in range(int(samples)):
            q = rng.uniform(self.lower, self.upper)
            pin.updateGeometryPlacements(self.model, self.data, self.geom, self.gdata, q)
            for k, index in enumerate(robot_pairs):
                hits[k] += pin.computeCollision(self.geom, self.gdata, index)
        return [
            (self.geom.collisionPairs[index].first, self.geom.collisionPairs[index].second)
            for k, index in enumerate(robot_pairs) if hits[k] >= fraction * samples]

    def _remove_pairs(self, pairs):
        for i, j in pairs:
            pair = pin.CollisionPair(i, j)
            if self.geom.existCollisionPair(pair):
                self.geom.removeCollisionPair(pair)

    # -- queries -------------------------------------------------------------
    def named_to_q(self, joint_angles):
        missing = sorted(set(self.joint_names) - set(joint_angles))
        unknown = sorted(set(joint_angles) - set(self.joint_names))
        if missing or unknown:
            raise ValueError(f"joint target mismatch: missing={missing}, unknown={unknown}")
        return np.asarray([float(joint_angles[name]) for name in self.joint_names])

    def is_valid(self, q):
        started = time.perf_counter()
        q = np.asarray(q, dtype=np.float64)
        valid = bool(np.all(q >= self.lower - 1e-9) and np.all(q <= self.upper + 1e-9))
        if valid:
            valid = not pin.computeCollisions(
                self.model, self.data, self.geom, self.gdata, q, True)
        self.num_checks += 1
        self.check_seconds += time.perf_counter() - started
        return valid

    def colliding_pairs(self, q):
        """Names of every colliding pair at q (diagnostics, not hot path)."""
        pin.computeCollisions(
            self.model, self.data, self.geom, self.gdata, np.asarray(q), False)
        names = []
        for index, pair in enumerate(self.geom.collisionPairs):
            if self.gdata.collisionResults[index].isCollision():
                names.append((self.geom.geometryObjects[pair.first].name,
                              self.geom.geometryObjects[pair.second].name))
        return names

    def posed_meshes(self, q):
        """(geometry name, 4x4 world-from-mesh) for each robot link, in base frame."""
        pin.updateGeometryPlacements(
            self.model, self.data, self.geom, self.gdata, np.asarray(q))
        return [(self.geom.geometryObjects[i], self.gdata.oMg[i].homogeneous)
                for i in self.robot_ids]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
class _Validity(ob.StateValidityChecker):
    def __init__(self, si, checker, dof):
        super().__init__(si)
        self.checker = checker
        self.dof = dof

    def isValid(self, state):
        return self.checker.is_valid([state[i] for i in range(self.dof)])


def _state(space, values):
    state = space.allocState()
    for index, value in enumerate(values):
        state[index] = float(value)
    return state


def plan(checker, targets, *, planner="rrtconnect", timeout=10.0,
         check_step=0.05, resolution=None, simplify_time=1.0, seed=None):
    """Plan start -> target_1 -> ... -> goal; one OMPL problem per leg.

    Edges are checked by OMPL's DiscreteMotionValidator every `check_step`
    radians (joint-space L2). `resolution`, if given, overrides it as OMPL's
    native fraction of the space's maximum extent (MoveIt's
    longest_valid_segment_fraction, default 0.005 -- ~0.15 rad for six +-2pi
    joints, coarse enough to pass through obstacles between checks).
    Returns (waypoints, dense_path, leg_index, legs).
    """
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; choose from {sorted(PLANNERS)}")
    if seed is not None:
        # Before any sampler/planner is created. OMPL honours this only before
        # its first random draw in the process; seed 0 is invalid, so shift.
        ou.RNG.setSeed(int(seed) + 1)
    targets = [np.asarray(q, dtype=np.float64) for q in targets]
    for index, q in enumerate(targets):
        if not checker.is_valid(q):
            raise ValueError(f"target {index} is in collision: {checker.colliding_pairs(q)}")

    dof = checker.dof
    space = ob.RealVectorStateSpace(dof)
    bounds = ob.RealVectorBounds(dof)
    for index in range(dof):
        bounds.setLow(index, float(checker.lower[index]))
        bounds.setHigh(index, float(checker.upper[index]))
    space.setBounds(bounds)
    si = ob.SpaceInformation(space)
    validity = _Validity(si, checker, dof)
    si.setStateValidityChecker(validity)
    if resolution is None:
        resolution = float(check_step) / space.getMaximumExtent()
    si.setStateValidityCheckingResolution(float(resolution))
    si.setup()

    waypoints, dense, leg_index, legs = [targets[0]], [targets[0]], [0], []
    for leg, (start, goal) in enumerate(zip(targets[:-1], targets[1:])):
        checks_before = checker.num_checks
        pdef = ob.ProblemDefinition(si)
        start_state, goal_state = _state(space, start), _state(space, goal)
        pdef.addStartState(start_state)
        pdef.setGoalState(goal_state)
        pdef.setOptimizationObjective(ob.PathLengthOptimizationObjective(si))
        algorithm = PLANNERS[planner](si)
        algorithm.setProblemDefinition(pdef)
        algorithm.setup()
        started = time.perf_counter()
        status = algorithm.solve(float(timeout))
        solve_seconds = time.perf_counter() - started
        if status.getStatus() != ob.PlannerStatus.EXACT_SOLUTION:
            raise RuntimeError(
                f"{planner} found no exact solution for leg {leg} within "
                f"{timeout:.1f} s ({status.asString()})")
        path = pdef.getSolutionPath()
        raw_states, raw_length = path.getStateCount(), path.length()
        started = time.perf_counter()
        og.PathSimplifier(si).simplify(path, float(simplify_time))
        simplify_seconds = time.perf_counter() - started
        states = [np.asarray([path.getState(i)[k] for k in range(dof)])
                  for i in range(path.getStateCount())]
        waypoints.extend(states[1:])
        path.interpolate()  # states at the validity-checking resolution
        dense.extend(np.asarray([path.getState(i)[k] for k in range(dof)])
                     for i in range(1, path.getStateCount()))
        leg_index.extend([leg] * (path.getStateCount() - 1))
        legs.append({
            "leg": leg,
            "solve_seconds": solve_seconds,
            "simplify_seconds": simplify_seconds,
            "raw_states": int(raw_states),
            "raw_length": float(raw_length),
            "waypoints": len(states),
            "length": float(path.length()),
            "state_checks": checker.num_checks - checks_before,
        })
    return np.asarray(waypoints), np.asarray(dense), np.asarray(leg_index), legs


def densify(path, max_joint_step):
    """Linear joint-space resampling so no joint moves more than max_joint_step."""
    path = np.asarray(path, dtype=np.float64)
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        steps = max(1, int(np.ceil(np.max(np.abs(b - a)) / float(max_joint_step))))
        out.extend(a + (b - a) * t for t in np.linspace(0.0, 1.0, steps + 1)[1:])
    return np.asarray(out)


def temp_directory(prefix="gt_plan_"):
    return tempfile.TemporaryDirectory(prefix=prefix)
