"""OMPL sampling-based planners (RRT and RRT*)."""

from __future__ import annotations

import numpy as np

from path_planning.path_validation import path_is_collision_free

try:
    from ompl import base as ob
    from ompl import geometric as og
    HAS_OMPL = True
except ImportError:
    HAS_OMPL = False


def plan_ompl(collision_checker, start, goal, bounds_min, bounds_max, planner,
              timeout, step=None, robot_radius=None,
              collision_check_resolution=None,
              goal_bias=None) -> list[np.ndarray] | None:
    label = "[OMPL/RRT]" if planner == "rrt" else "[OMPL/RRT*]"
    if robot_radius is None:
        robot_radius = collision_checker.resolution * 2.0
    check_step = (
        collision_checker.resolution if collision_check_resolution is None
        else float(collision_check_resolution))
    if step is None:
        step = collision_checker.resolution * 10.0
    print(f"{label} robot_radius = {robot_radius:.4f} m")
    print(f"{label} collision check resolution = {check_step:.6f} m")
    print(f"{label} range (step) = {step:.4f}")

    space = ob.RealVectorStateSpace(3)
    bounds = ob.RealVectorBounds(3)
    for axis in range(3):
        bounds.setLow(axis, float(bounds_min[axis]))
        bounds.setHigh(axis, float(bounds_max[axis]))
    space.setBounds(bounds)

    information = ob.SpaceInformation(space)
    # Keep Python references: OMPL does not own these objects.
    validity_checker = _make_validity_checker(
        information, collision_checker, robot_radius)
    information.setStateValidityChecker(validity_checker)
    if getattr(collision_checker, "continuous_motion", False):
        # Mesh adapters explicitly opt into exact continuous edge checks.
        motion_validator = _make_motion_validator(
            information, collision_checker, robot_radius)
        information.setMotionValidator(motion_validator)
    else:
        # OMPL expects motion-check spacing as a fraction of the space extent.
        information.setStateValidityCheckingResolution(
            check_step / float(np.linalg.norm(bounds_max - bounds_min)))
    information.setup()

    def make_state(point):
        # OMPL takes ownership of the state; never free it here.
        state = information.allocState()
        state[0], state[1], state[2] = (float(value) for value in point)
        return state

    problem = ob.ProblemDefinition(information)
    problem.addStartState(make_state(start))
    problem.setGoalState(make_state(goal))
    if planner == "rrt_star":
        problem.setOptimizationObjective(
            ob.PathLengthOptimizationObjective(information))

    algorithm = og.RRT(information) if planner == "rrt" else og.RRTstar(information)
    if goal_bias is not None:
        algorithm.setGoalBias(float(goal_bias))
        print(f"{label} goal bias = {goal_bias:.4f}")
    algorithm.setRange(float(step))
    algorithm.setProblemDefinition(problem)
    algorithm.setup()

    solved = algorithm.solve(timeout)
    if hasattr(solved, "asString"):
        print(f"{label} solve status: {solved.asString()}")
    if not solved:
        print(f"{label} found no solution.")
        return None

    solution = problem.getSolutionPath()
    solution.interpolate(50)
    path = [np.array([state[0], state[1], state[2]])
            for state in solution.getStates()]
    if not path_is_collision_free(
            path, collision_checker, robot_radius,
            collision_checker.resolution,
            collision_check_resolution=collision_check_resolution):
        print(f"{label} solution rejected by explicit segment "
              "collision validation.")
        return None
    print(f"{label} path found with {len(path)} waypoints.")
    return path


# The OMPL bindings require subclasses (the *Fn wrappers are not exposed in all
# builds); they are created on demand because OMPL is an optional dependency.

def _make_validity_checker(information, collision_checker, robot_radius):
    class SphereValidityChecker(ob.StateValidityChecker):
        def isValid(self, state):
            point = np.array([state[0], state[1], state[2]])
            return not collision_checker.is_occupied(point, margin=robot_radius)

    return SphereValidityChecker(information)


def _make_motion_validator(information, collision_checker, robot_radius):
    class ContinuousMotionValidator(ob.MotionValidator):
        def checkMotion(self, first, second):
            a = np.array([first[i] for i in range(3)], dtype=np.float64)
            b = np.array([second[i] for i in range(3)], dtype=np.float64)
            return collision_checker.segment_free(a, b, margin=robot_radius)

    return ContinuousMotionValidator(information)
