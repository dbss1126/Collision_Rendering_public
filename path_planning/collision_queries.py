"""Access to the collision queries recorded by a checker, and their timing."""

from __future__ import annotations

import csv
import os

import numpy as np

# (phase name, first query index, end query index)
Phase = tuple[str, int, int]

COLLISION_TIMING_CSV_FIELDS = (
    "query_index", "phase", "time_s", "cache_hit", "occupied", "x", "y", "z")


def recorded_queries(collision_checker) -> tuple[np.ndarray, np.ndarray]:
    """Recorded query (points, occupied); empty for non-recording checkers."""
    if (not hasattr(collision_checker, "get_collision_query_points") or
            not hasattr(collision_checker, "get_collision_query_occupied")):
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=bool)
    points = np.asarray(
        collision_checker.get_collision_query_points(),
        dtype=np.float64).reshape(-1, 3)
    occupied = np.asarray(
        collision_checker.get_collision_query_occupied(),
        dtype=bool).reshape(-1)
    if len(points) != len(occupied):
        raise ValueError(
            "collision checker recorded different point and result counts")
    return points, occupied


def query_count(collision_checker) -> int:
    return len(recorded_queries(collision_checker)[0])


def query_slice(collision_checker,
                start: int,
                end: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Copied (points, occupied) of the queries in [start, end)."""
    points, occupied = recorded_queries(collision_checker)
    return points[start:end].copy(), occupied[start:end].copy()


def occupied_points_since(collision_checker, start: int) -> np.ndarray:
    points, occupied = query_slice(collision_checker, start)
    return points[occupied]


def _timing_records(collision_checker):
    """Per-query (times, cache_hits, points, occupied), or None if unrecorded.

    The spherical checker appends one entry to each list per is_occupied
    call, so the lists are index-aligned with the collision query records.
    """
    times = getattr(collision_checker, "collision_check_times", None)
    cache_hits = getattr(collision_checker, "collision_check_cache_hits", None)
    if times is None or cache_hits is None:
        return None
    points, occupied = recorded_queries(collision_checker)
    if not len(times) == len(cache_hits) == len(points):
        return None
    return (np.asarray(times, dtype=np.float64),
            np.asarray(cache_hits, dtype=bool), points, occupied)


def summarize_collision_timing(collision_checker,
                               phases: list[Phase]) -> dict | None:
    """Per-phase count/total/mean/median/max of single collision-check times."""
    records = _timing_records(collision_checker)
    if records is None:
        return None
    times, cache_hits, _points, _occupied = records

    def stats(mask):
        selected = times[mask]
        hits = cache_hits[mask]
        uncached = selected[~hits]
        return {
            "count": int(len(selected)),
            "total_s": float(selected.sum()) if len(selected) else 0.0,
            "mean_s": float(selected.mean()) if len(selected) else None,
            "median_s": float(np.median(selected)) if len(selected) else None,
            "max_s": float(selected.max()) if len(selected) else None,
            "cache_hits": int(hits.sum()),
            "uncached_count": int(len(uncached)),
            "uncached_mean_s": float(uncached.mean()) if len(uncached) else None,
        }

    summary = {}
    all_mask = np.zeros(len(times), dtype=bool)
    for name, start, end in phases:
        mask = np.zeros(len(times), dtype=bool)
        mask[start:end] = True
        all_mask |= mask
        summary[name] = stats(mask)
    summary["all"] = stats(all_mask)
    return summary


def write_collision_timing_csv(path: str,
                               collision_checker,
                               phases: list[Phase]) -> int:
    """Atomically write one row per collision check; returns the row count."""
    records = _timing_records(collision_checker)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temporary = f"{path}.tmp"
    rows = 0
    with open(temporary, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLLISION_TIMING_CSV_FIELDS)
        if records is not None:
            times, cache_hits, points, occupied = records
            for name, start, end in phases:
                for index in range(start, min(end, len(times))):
                    writer.writerow((
                        index, name, repr(float(times[index])),
                        bool(cache_hits[index]), bool(occupied[index]),
                        *(repr(float(value)) for value in points[index])))
                    rows += 1
    os.replace(temporary, path)
    return rows
