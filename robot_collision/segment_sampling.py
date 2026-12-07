"""CPU segment sampling shared with the native voxel planner."""
import numpy as np

def sample_segment_points(a: np.ndarray,
                          b: np.ndarray,
                          resolution: float,
                          collision_samples: int | None = None,
                          collision_check_resolution: float | None = None) -> np.ndarray:
    length = float(np.linalg.norm(b - a))
    if collision_samples is None:
        if length < 1e-9:
            sample_count = 1
        else:
            step = max(
                float(resolution) * 0.5
                if collision_check_resolution is None
                else float(collision_check_resolution),
                1e-4)
            sample_count = max(2, int(np.ceil(length / step)) + 1)
    else:
        sample_count = max(2, int(collision_samples))
    return np.linspace(a, b, sample_count, dtype=np.float32)
