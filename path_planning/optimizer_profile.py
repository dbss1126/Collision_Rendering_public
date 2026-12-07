"""Stage timing and collision-checker statistics of trajectory optimization."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import time

import numpy as np
import torch

_LABEL = "[TrajectoryOpt][Timing]"

STAGES = (
    "setup",
    "bspline_fit",
    "smoothness_gradient",
    "smoothness_loss",
    "path_length_gradient",
    "path_length_loss",
    "collision_gradient",
    "collision_loss",
    "gradient_update",
    "sgd_step",
    "candidate_transfer",
    "hard_collision",
    "reporting",
)
COLLISION_STAGES = (
    "trajectory_sampling",
    "sample_evaluation",
    "loss_reduction",
    "waypoint_gradient_accumulation",
)
_CHECKER_COUNTERS = (
    "num_collision_checks",
    "num_cache_hits",
    "num_renders",
    "num_local_preprocess",
    "num_local_preprocess_empty",
    "num_bound_evals",
    "num_opt_jacobian_renders",
    "num_opt_loss_renders",
)


def _checker_counters(collision_checker) -> dict[str, int]:
    return {
        name: int(getattr(collision_checker, name))
        for name in _CHECKER_COUNTERS
        if isinstance(getattr(collision_checker, name, None), (int, np.integer))
    }


def _checker_stage_times(collision_checker) -> dict[str, list[float]]:
    times = getattr(collision_checker, "collision_stage_times", None)
    return times if isinstance(times, dict) else {}


class OptimizerProfile:
    """Accumulates device-synchronized stage times over one optimization."""

    def __init__(self, collision_checker, device: torch.device, debug: bool):
        self._checker = collision_checker
        self._device = device
        self._debug = debug
        self._synchronize()
        self._started = time.perf_counter()
        self._counters_at_start = _checker_counters(collision_checker)
        self._stage_lengths_at_start = {
            name: len(values)
            for name, values in _checker_stage_times(collision_checker).items()}
        self._stage_s = defaultdict(float)
        self._stage_calls = Counter()
        # Detail of the collision cost, by kind ("gradient" or "loss").
        self._collision_s = {"gradient": defaultdict(float), "loss": defaultdict(float)}
        self._collision_calls = {"gradient": Counter(), "loss": Counter()}
        self._collision_samples = {"gradient": 0, "loss": 0}
        self._hard_collision = Counter(calls=0, free=0, blocked=0)
        self._iterations: list[dict] = []
        # Step attempts of the current iteration, counted by the optimizer.
        self.attempts = Counter()

    def _synchronize(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    @contextmanager
    def _timed(self, name, seconds, calls):
        started = time.perf_counter()
        try:
            yield
        finally:
            self._synchronize()
            seconds[name] += time.perf_counter() - started
            calls[name] += 1

    def stage(self, name: str):
        return self._timed(name, self._stage_s, self._stage_calls)

    def collision_stage(self, kind: str, name: str):
        return self._timed(
            name, self._collision_s[kind], self._collision_calls[kind])

    def add_collision_samples(self, kind: str, count: int) -> None:
        self._collision_samples[kind] += count

    @contextmanager
    def hard_collision_check(self):
        """Yields a callback that records whether the checked path was free."""
        before = _checker_counters(self._checker)

        def record(is_free: bool) -> None:
            self._hard_collision["calls"] += 1
            self._hard_collision["free" if is_free else "blocked"] += 1

        with self.stage("hard_collision"):
            yield record
            for name, value in _checker_counters(self._checker).items():
                self._hard_collision[name] += value - before.get(name, 0)

    # ── iterations ────────────────────────────────────────────────────

    def begin_iteration(self) -> None:
        self._iteration_started = time.perf_counter()
        self._iteration_stage_s = dict(self._stage_s)
        self._iteration_samples = dict(self._collision_samples)
        self.attempts = Counter(attempts=0, rejected_collision=0, rejected_cost=0)

    def end_iteration(self, index: int, outcome: str) -> None:
        self._synchronize()
        record = {
            "iteration": index,
            "outcome": outcome,
            "total_s": time.perf_counter() - self._iteration_started,
            **self.attempts,
            **{f"{kind}_samples": count - self._iteration_samples[kind]
               for kind, count in self._collision_samples.items()},
        }
        stages = {
            name: self._stage_s[name] - self._iteration_stage_s.get(name, 0.0)
            for name in STAGES}
        stages = {name: seconds for name, seconds in stages.items() if seconds > 0.0}
        record.update({f"{name}_s": seconds for name, seconds in stages.items()})
        self._iterations.append(record)
        if self._debug:
            counts = ", ".join(
                f"{name}={record[name]}" for name in (
                    "attempts", "rejected_collision", "rejected_cost",
                    "gradient_samples", "loss_samples"))
            times = ", ".join(
                f"{name}={seconds:.3f}s" for name, seconds in stages.items())
            print(f"{_LABEL}[Iter {index}] outcome={outcome}, "
                  f"total={record['total_s']:.3f}s, {counts}, {times}")

    # ── report ────────────────────────────────────────────────────────

    def finish(self) -> dict:
        """Print the timing summary and return it as a JSON-ready dict."""
        self._synchronize()
        total = time.perf_counter() - self._started
        counters = _checker_counters(self._checker)
        timing = {
            "total_s": total,
            **{f"{name}_s": self._stage_s[name] for name in STAGES},
            "other_s": max(0.0, total - sum(self._stage_s.values())),
            "stage_calls": dict(self._stage_calls),
            "collision_detail": {
                kind: self._collision_detail(kind) for kind in ("gradient", "loss")},
            "hard_collision_detail": dict(self._hard_collision),
            "checker_counters": {
                name: value - self._counters_at_start.get(name, 0)
                for name, value in counters.items()},
            "checker_stages": self._checker_stage_delta(),
            "timing_debug": self._debug,
            "iterations": self._iterations,
        }
        self._print_summary(timing)
        return timing

    def _collision_detail(self, kind: str) -> dict:
        seconds, calls = self._collision_s[kind], self._collision_calls[kind]
        samples = self._collision_samples[kind]
        total = self._stage_s[f"collision_{kind}"]
        return {
            "total_s": total,
            **{f"{name}_s": seconds[name] for name in COLLISION_STAGES},
            "unclassified_s": max(0.0, total - sum(seconds.values())),
            "objective_calls": calls["trajectory_sampling"],
            "sample_evaluations": samples,
            "sample_evaluation_avg_s": (
                seconds["sample_evaluation"] / samples if samples else 0.0),
            "stage_calls": dict(calls),
        }

    def _checker_stage_delta(self) -> dict:
        delta = {}
        for name, values in _checker_stage_times(self._checker).items():
            new_values = values[self._stage_lengths_at_start.get(name, 0):]
            if new_values:
                delta[name] = {
                    "total_s": float(np.sum(new_values)),
                    "calls": len(new_values),
                    "avg_s": float(np.mean(new_values)),
                }
        return delta

    @staticmethod
    def _print_summary(timing: dict) -> None:
        total = timing["total_s"]

        def share(seconds):
            percent = f"({100.0 * seconds / total:.1f}%)" if total > 0.0 else ""
            return f"{seconds:.3f}s{percent}"

        def checker_stages(*names):
            stages = timing["checker_stages"]
            return [f"{name}={stages[name]['total_s']:.3f}s"
                    f"(avg={1e3 * stages[name]['avg_s']:.2f}ms,"
                    f"n={stages[name]['calls']})"
                    for name in names if name in stages]

        parts = [f"{name}={share(timing[f'{name}_s'])}"
                 for name in STAGES if timing[f"{name}_s"] > 0.0]
        parts.append(f"other={share(timing['other_s'])}")
        print(f"{_LABEL}[Summary] total={total:.3f}s, " + ", ".join(parts))

        counters = timing["checker_counters"]
        parts = [f"{kind}_samples={detail['sample_evaluations']}"
                 f"(avg={1e3 * detail['sample_evaluation_avg_s']:.2f}ms)"
                 for kind, detail in timing["collision_detail"].items()]
        parts += [
            f"jacobian_renders={counters.get('num_opt_jacobian_renders', 0)}",
            f"loss_renders={counters.get('num_opt_loss_renders', 0)}"]
        parts += checker_stages(
            "opt_camera", "opt_alpha_jacobian", "opt_alpha_render", "opt_aggregate")
        print(f"{_LABEL}[Summary][Objective] " + ", ".join(parts))

        parts = [f"time={share(timing['hard_collision_s'])}"]
        parts += [f"{name}={value}"
                  for name, value in timing["hard_collision_detail"].items()]
        parts += checker_stages(
            "local_preprocess", "alpha_render", "bound_prepare",
            "ray_lipschitz", "angular_bound")
        print(f"{_LABEL}[Summary][HardCollision] " + ", ".join(parts))
