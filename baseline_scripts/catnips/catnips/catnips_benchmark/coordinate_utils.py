"""Shared dataset/model coordinate conversion for CatNIPS benchmarks."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def transform_points(points, matrix):
    points = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def load_transform(config):
    path = config.parent / "dataparser_transforms.json"
    metadata = json.loads(path.read_text())
    transform = np.asarray(metadata["transform"], dtype=np.float64)
    if transform.shape == (3, 4):
        transform = np.vstack([transform, [0, 0, 0, 1]])
    if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
            or not np.allclose(transform[3], [0, 0, 0, 1])):
        raise ValueError("dataparser transform must be a finite rigid 3x4 or 4x4 matrix")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("dataparser rotation must be orthonormal for sphere scaling")
    scale = float(metadata.get("scale", 1))
    if not math.isfinite(scale) or scale <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    matrix = transform.copy()
    matrix[:3, :] *= scale
    return {"path": str(path), "transform": transform.tolist(), "scale": scale,
            "model_transform": matrix.tolist(),
            "source_transform": np.linalg.inv(matrix).tolist()}


def transform_bounds(lower, upper, matrix):
    corners = np.array(list(itertools.product(*zip(lower, upper))))
    transformed = transform_points(corners, matrix)
    return transformed.min(axis=0), transformed.max(axis=0)
