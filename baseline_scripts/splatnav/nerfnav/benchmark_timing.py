"""Benchmark-local observers for the unchanged NeRFNav planner."""
from contextlib import contextmanager
import csv
from functools import wraps
import time

from splatplan.query_timing import CollisionQueryLogger, summarize_queries

QUERY_TYPES = ("nerf_density",)
FIELDS = ("query_id", "query_type", "phase", "point_count", "elapsed_s", "status", "error")


class DensityQueryLogger(CollisionQueryLogger):
    def __init__(self, synchronize, clock=time.perf_counter):
        super().__init__(synchronize, clock)
        self.phase = "voxel_preparation"

    @contextmanager
    def instrument(self, planner):
        original = planner.nerf
        measured = self.wrap(original, "nerf_density", lambda args, kwargs: (
            args[0] if args else kwargs["xyz"]).numel() // 3)

        @wraps(original)
        def density(*args, **kwargs):
            index = len(self.records)
            phase = self.phase
            try:
                return measured(*args, **kwargs)
            finally:
                if len(self.records) > index:
                    record = self.records[index]
                    record["phase"] = phase
                    record["point_count"] = record.pop("gaussian_count")
                    record.pop("parent_collision_set_query_id")

        planner.nerf = density
        try:
            yield self
        finally:
            planner.nerf = original

    def save(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.records)
        return {"enabled": True, "log_path": str(path), "queries": self.records,
                "per_type": summarize_queries(self.records, QUERY_TYPES),
                "per_phase": {phase: summarize_queries(
                    [row for row in self.records if row["phase"] == phase], QUERY_TYPES)["nerf_density"]
                    for phase in ("voxel_preparation", "optimization")}}


class PlannerTiming:
    """Observe preparation -> create_path -> smoothing, without replacing any math."""
    def __init__(self, synchronize, result, clock=time.perf_counter):
        self.synchronize = synchronize
        self.result = result
        self.clock = clock
        self.seed_path = None

    def measure(self, key, function):
        self.synchronize()
        start = self.clock()
        try:
            value = function()
        except BaseException:
            # A CUDA synchronization error must not mask the original exception.
            try:
                self.synchronize()
                self.result[key] = self.clock() - start
            except BaseException:
                pass
            raise
        self.synchronize()
        self.result[key] = self.clock() - start
        return value

    def initialize_path(self, planner, voxel_type):
        original = voxel_type.create_path
        own_attribute = "create_path" in vars(voxel_type)
        self.synchronize()
        started = self.clock()
        smoothing_started = None
        astar_started = False

        @wraps(original)
        def create_path(voxel, *args, **kwargs):
            nonlocal smoothing_started, astar_started
            self.synchronize()
            self.result["voxel_preparation_runtime_s"] = self.clock() - started
            astar_started = True
            self.result["failure_phase"] = "astar"
            path = self.measure("times_astar", lambda: original(voxel, *args, **kwargs))
            self.seed_path = path  # Retain the existing return value; serialize after planning.
            self.result["failure_phase"] = "initialization_smoothing"
            smoothing_started = self.clock()
            return path

        voxel_type.create_path = create_path
        self.result["failure_phase"] = "voxel_preparation"
        try:
            # This includes the original density batch, voxel map, A*, and smoothing.
            return self.measure("astar_initialization_runtime_s", planner.a_star_init)
        finally:
            if own_attribute:
                voxel_type.create_path = original
            else:
                delattr(voxel_type, "create_path")
            elapsed = self.result.get("astar_initialization_runtime_s")
            if elapsed is not None:
                if smoothing_started is not None:
                    self.result["initialization_smoothing_runtime_s"] = self.clock() - smoothing_started
                elif not astar_started:
                    self.result["voxel_preparation_runtime_s"] = self.clock() - started
