"""Optional benchmark instrumentation; no changes to planner math or batching."""
from contextlib import contextmanager, ExitStack
import csv
from functools import wraps
import importlib
import statistics
import time


QUERY_TYPES = ("collision_set", "segment_intersection", "halfspace_pruning")
FIELDS = ("query_id", "parent_collision_set_query_id", "query_type", "gaussian_count",
          "elapsed_s", "status", "error")


def summarize_queries(records, query_types=QUERY_TYPES):
    summaries = {}
    for kind in query_types:
        queries = [row for row in records if row["query_type"] == kind]
        values = [row["elapsed_s"] for row in queries if row["elapsed_s"] is not None]
        summaries[kind] = {
            "count": len(queries), "timed_count": len(values),
            "failed_count": sum(row["status"] != "success" for row in queries),
            "total_s": sum(values), "mean_s": statistics.fmean(values) if values else None,
            "median_s": statistics.median(values) if values else None,
            "min_s": min(values) if values else None, "max_s": max(values) if values else None,
        }
    return summaries


class CollisionQueryLogger:
    def __init__(self, synchronize, clock=time.perf_counter):
        self.synchronize = synchronize
        self.clock = clock
        self.records = []
        self.parent_query_id = None

    def wrap(self, function, kind, count):
        @wraps(function)
        def measured(*args, **kwargs):
            # Metadata extraction and record creation are outside the interval.
            query_id = len(self.records)
            if kind == "collision_set":
                self.parent_query_id = query_id
            record = dict(query_id=query_id, query_type=kind,
                          parent_collision_set_query_id=(
                              None if kind == "collision_set" else self.parent_query_id),
                          gaussian_count=int(count(args, kwargs)), elapsed_s=None,
                          status="running", error=None)
            self.records.append(record)
            started = None
            try:
                self.synchronize()
                started = self.clock()
                result = function(*args, **kwargs)
            except BaseException as error:
                # Preserve the original exception even if CUDA has also failed.
                if started is not None:
                    try:
                        self.synchronize()
                        record["elapsed_s"] = self.clock() - started
                    except BaseException:
                        pass
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                raise
            try:
                self.synchronize()
                record["elapsed_s"] = self.clock() - started
            except BaseException as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                raise
            record["status"] = "success"
            return result
        return measured

    @contextmanager
    def instrument(self, planner, module=None):
        """Patch only the isolated worker's call sites, restoring them on exit."""
        if module is None:
            module = importlib.import_module("splatplan.splatplan")

        def argument_count(index, name):
            return lambda args, kwargs: (args[index] if len(args) > index else kwargs[name]).shape[0]

        with ExitStack() as stack:
            targets = (
                (planner.collision_set, "compute_set_one_step", "collision_set",
                 lambda args, kwargs: planner.collision_set.means.shape[0]),
                (module, "compute_intersection_linear_motion", "segment_intersection", argument_count(4, "mu_A")),
                (module, "ellipsoid_halfspace_intersection", "halfspace_pruning", argument_count(0, "means")),
            )
            for owner, name, kind, count in targets:
                original = getattr(owner, name)
                if name in vars(owner):
                    stack.callback(setattr, owner, name, original)
                else:
                    stack.callback(delattr, owner, name)
                setattr(owner, name, self.wrap(original, kind, count))
            yield self

    def save(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.records)
        return {"enabled": True, "log_path": str(path),
                "per_type": summarize_queries(self.records),
                # Retain records for exact aggregate medians and self-contained manifests.
                "queries": self.records}
