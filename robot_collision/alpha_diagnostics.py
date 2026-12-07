"""Stream images and query provenance for detected spherical collisions."""

import json
from pathlib import Path
import tempfile

import cv2
import numpy as np


class AlphaQueryWriter:
    def __init__(self, parent_dir, width: int, height: int):
        parent = Path(parent_dir).expanduser().resolve()
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(tempfile.mkdtemp(prefix="run_", dir=parent))
        self.log_path = self.directory / "queries.jsonl"
        self.log_path.touch()
        self.width, self.height = width, height
        self.next_image_id = 0
        self.next_query_id = 0
        print(f"[Collision] saving alpha diagnostics for detected collisions to {self.directory}")

    def _write_image(self, name, tensor):
        values = tensor.detach().cpu().numpy()
        if values.ndim == 3 and values.shape[0] == 1:
            values = values[0]
        if values.shape != (self.height, self.width):
            raise ValueError(f"Unexpected alpha map shape: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Cannot save a nonfinite alpha map")
        pixels = np.rint(np.clip(values, 0.0, 1.0) * 65535.0).astype(np.uint16)
        path = self.directory / name
        if not cv2.imwrite(str(path), pixels):
            raise OSError(f"Failed to write alpha image: {path}")

    def _append(self, record):
        # A cache entry stores only this disk offset. On a hit we read the
        # original record, including its render position, without keeping a
        # second in-memory collection of query metadata or images.
        with self.log_path.open("a", encoding="utf-8") as stream:
            offset = stream.tell()
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.next_query_id += 1
        return offset

    def save(self, *, point, radius, occupied, alpha_threshold, alpha,
             raw_alpha_max, collision_alpha, error_alpha, error_status):
        image_id = self.next_image_id
        self.next_image_id += 1
        alpha_name = f"{image_id:06d}_alpha.png"
        error_max = float(error_alpha.detach().max().item()) if error_alpha is not None else None
        error_name = (
            f"{image_id:06d}_error_alpha_max_{error_max:.6g}.png"
            if error_max is not None else None)
        self._write_image(alpha_name, alpha)
        if error_name is not None:
            self._write_image(error_name, error_alpha)
        position = np.asarray(point, dtype=float).tolist()
        return self._append({
            "query_id": self.next_query_id,
            "image_id": image_id,
            "point": position,
            "radius": float(radius),
            "occupied": bool(occupied),
            "cache_hit": False,
            "source_render_position": position,
            "source_render_radius": float(radius),
            "alpha_threshold": float(alpha_threshold),
            "raw_alpha_max": float(raw_alpha_max),
            "collision_alpha": float(collision_alpha),
            "alpha_image": alpha_name,
            "error_alpha_image": error_name,
            "error_alpha_max": error_max,
            "error_map_available": error_name is not None,
            "error_map_status": error_status,
            "width": self.width,
            "height": self.height,
            "png_value_scale": 65535,
        })

    def reuse(self, reference: int, *, point, radius):
        with self.log_path.open(encoding="utf-8") as stream:
            stream.seek(reference)
            record = json.loads(stream.readline())
        record.update(query_id=self.next_query_id,
                      point=np.asarray(point, dtype=float).tolist(),
                      radius=float(radius), cache_hit=True)
        self._append(record)
