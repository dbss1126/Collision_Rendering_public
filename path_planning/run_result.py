"""Structured JSON result of one planner run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from path_planning.settings import PipelineSettings


def json_compatible(value):
    """Convert optimizer/path values to JSON-native containers and scalars."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    return value


def write_run_result_json(output_path: str, result: dict) -> None:
    """Atomically write a structured result for unattended planner runs."""
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(json_compatible(result), stream, indent=2)
        stream.write("\n")
    temporary.replace(destination)


def initial_run_result(settings: PipelineSettings,
                       effective_robot_radius: float,
                       planning_resolution: float) -> dict:
    """Every result field with its value before planning starts."""
    planner, optimizer = settings.planner, settings.optimizer
    if settings.optimize_trajectory:
        representation = optimizer.representation
    else:
        representation = (
            "bspline" if settings.bspline_fit_without_optimization else None)
    return {
        "schema_version": 1,
        "status": "running",
        "planner": planner.planner,
        "astar_connectivity": planner.astar_connectivity,
        "astar_diagonalize": planner.astar_diagonalize,
        "astar_up_axis": planner.astar_up_axis,
        "planning_runtime_s": None,
        "optimizer_runtime_s": None,
        "bspline_fit_runtime_s": None,
        "optimization_requested": settings.optimize_trajectory,
        "optimization_attempted": False,
        "optimization_accepted": False,
        "optimizer_statistics": None,
        "final_trajectory_source": None,
        "final_trajectory": None,
        "final_trajectory_point_count": 0,
        "final_path_length_m": None,
        "effective_robot_radius": float(effective_robot_radius),
        "planning_resolution": float(planning_resolution),
        "collision_check_resolution": planner.collision_check_resolution,
        "trajectory_representation": representation,
        "optimizer_collision_check_resolution": (
            optimizer.collision_check_resolution),
        "context": dict(settings.output.run_result_context),
    }
