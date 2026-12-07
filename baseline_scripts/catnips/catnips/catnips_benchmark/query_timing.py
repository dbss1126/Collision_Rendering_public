"""Optional timing of existing CatNIPS calls, without changing their batching."""
import csv
from functools import wraps
import statistics
import time


QUERY_TYPES = ("density_batch", "astar_search", "corridor_neighbors")
FIELDS = ("query_id", "query_type", "item_count", "item_unit", "elapsed_s", "status", "error")


def summarize_queries(records):
    summaries = {}
    for kind in QUERY_TYPES:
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
        self.synchronize, self.clock = synchronize, clock
        self.records = []

    def wrap(self, function, kind, count, unit):
        @wraps(function)
        def measured(*args, **kwargs):
            record = dict(query_id=len(self.records), query_type=kind,
                          item_count=int(count(args, kwargs)), item_unit=unit,
                          elapsed_s=None, status="running", error=None)
            self.records.append(record)
            started = None
            try:
                self.synchronize()
                started = self.clock()
                output = function(*args, **kwargs)
                self.synchronize()
                record.update(elapsed_s=self.clock() - started, status="success")
                return output
            except BaseException as error:
                if started is not None:
                    try:
                        self.synchronize()
                        record["elapsed_s"] = self.clock() - started
                    except BaseException:
                        pass
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                raise
        return measured

    def save(self, path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.records)
        return {"enabled": True, "log_path": str(path),
                "per_type": summarize_queries(self.records), "queries": self.records}
