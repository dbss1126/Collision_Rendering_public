"""Hard collision validation of a piecewise-linear path."""

from __future__ import annotations

import inspect

import numpy as np

from robot_collision.segment_sampling import sample_segment_points


def path_is_collision_free(
        path: np.ndarray,
        collision_checker,
        robot_radius: float,
        resolution: float,
        collision_samples: int | None = None,
        collision_check_resolution: float | None = None,
        first_collision_alpha_path: str | None = None) -> bool:
    """True if a sphere swept along the path never collides.

    Uses the checker's own path_free when it has one (unless an alpha image of
    the first collision is requested), else one batched segments_free call,
    else one segment at a time.
    """
    if len(path) < 2:
        return True
    resolution_kwargs = (
        {} if collision_check_resolution is None
        else {"collision_check_resolution": collision_check_resolution})

    if first_collision_alpha_path is None and hasattr(collision_checker, "path_free"):
        return collision_checker.path_free(
            path, margin=robot_radius, resolution=resolution,
            collision_samples=collision_samples, **resolution_kwargs)

    segment_samples = [
        sample_segment_points(
            a, b, resolution, collision_samples, **resolution_kwargs)
        for a, b in zip(path[:-1], path[1:])]
    segment_kwargs = {
        "margin": robot_radius,
        "save_first_collision_alpha_path": first_collision_alpha_path,
        **resolution_kwargs}
    if (hasattr(collision_checker, "segments_free") and
            all(len(samples) > 1 for samples in segment_samples)):
        # One ordered batch: same sub-segments and early exit as the loop
        # below, but the checker can prefilter and skip repeated cache cells.
        results = collision_checker.segments_free(
            [(a, b) for samples in segment_samples
             for a, b in zip(samples[:-1], samples[1:])],
            **segment_kwargs)
        return all(result is True for result in results)

    if not _accepts_alpha_path(collision_checker.segment_free):
        # Non-render checkers (OctoMapWrapper) validate the sub-segments at
        # their own default spacing, not at collision_check_resolution.
        segment_kwargs = {"margin": robot_radius}
    for samples in segment_samples:
        if len(samples) == 1:
            if collision_checker.is_occupied(samples[0], margin=robot_radius):
                return False
            continue
        for a, b in zip(samples[:-1], samples[1:]):
            if not collision_checker.segment_free(a, b, **segment_kwargs):
                return False
    return True


def _accepts_alpha_path(segment_free) -> bool:
    parameters = inspect.signature(segment_free).parameters
    return ("save_first_collision_alpha_path" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()))
