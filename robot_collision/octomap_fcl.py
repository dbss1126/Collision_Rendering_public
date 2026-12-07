"""CPU sphere queries against a binary snapshot of a pyoctomap tree."""

import math
import time

import numpy as np


def binary_payload(data: bytes, resolution: float) -> tuple[int, bytes]:
    """Validate a native .bt header; FCL expects only readBinaryData's body."""
    if not isinstance(data, bytes):
        raise ValueError("pyoctomap.writeBinary() did not return bytes")
    header, separator, payload = data.partition(b"\ndata\n")
    if not separator or not header.startswith(b"# Octomap OcTree binary file\n"):
        raise ValueError("Invalid OctoMap binary header")
    try:
        fields = dict(line.split(maxsplit=1) for line in header.decode("ascii").splitlines()
                      if line and not line.startswith("#"))
        size = int(fields["size"])
        stored_resolution = float(fields["res"])
    except (UnicodeDecodeError, ValueError, KeyError) as error:
        raise ValueError("Invalid OctoMap binary header fields") from error
    # OctoMap's text header uses six significant digits (default ostream
    # precision), whose rounding error can approach 5e-6 relative. FCL still
    # receives the original full-precision resolution, never this rounded value.
    if (fields.get("id") != "OcTree" or size < 0 or
            not math.isfinite(stored_resolution) or stored_resolution <= 0 or
            not math.isclose(stored_resolution, resolution, rel_tol=5e-6, abs_tol=0.0)):
        raise ValueError(
            "OctoMap binary type, size, or resolution mismatch: "
            f"id={fields.get('id')!r}, size={size}, "
            f"header_resolution={stored_resolution!r}, resolution={resolution!r}")
    if (size == 0 and payload) or (size > 0 and len(payload) < 2):
        raise ValueError("Invalid OctoMap binary payload")
    return size, payload


class FclOctreeSnapshot:
    """Own the independent FCL map and reuse a sphere across sequential queries."""

    def __init__(self, resolution: float):
        try:
            import fcl
        except ImportError as error:
            raise ImportError(
                "OctoMap collision mode requires python-fcl. Install it with "
                "`conda run -n 3dgs_un python -m pip install python-fcl`.") from error
        self._fcl = fcl
        self.resolution = float(resolution)
        self.geometry = None
        self.object = None
        self.sphere = None
        self.radius = None
        self.valid = True
        self.conversion_runtime_s = 0.0
        self.request = fcl.CollisionRequest(
            num_max_contacts=1, enable_contact=False, enable_cost=False)

    def rebuild(self, tree) -> None:
        # Invalidate first: a failed rebuild must never leave an old map queryable.
        self.object = None
        self.geometry = None
        self.valid = False
        started = time.perf_counter()
        # writeBinary makes nodes maximum-likelihood and prunes homogeneous children.
        # This preserves occupied volume for the occupancy-only map we construct.
        size, payload = binary_payload(tree.writeBinary(), self.resolution)
        if size:
            # Cython converts to vector<char>; bytes >= 128 need signed values.
            self.geometry = self._fcl.OcTree(
                self.resolution, np.frombuffer(payload, dtype=np.int8))
            self.object = self._fcl.CollisionObject(self.geometry)
        self.conversion_runtime_s += time.perf_counter() - started
        self.valid = True

    def collides(self, point, radius: float) -> bool:
        if not self.valid:
            raise RuntimeError("FCL octree snapshot is invalid; rebuild after voxel insertion")
        if self.object is None:
            return False
        if self.radius != radius:
            self.sphere = self._fcl.CollisionObject(self._fcl.Sphere(float(radius)))
            self.radius = radius
        self.sphere.setTranslation(np.asarray(point, dtype=np.float64))
        # python-fcl accumulates is_collision when a result is reused.
        result = self._fcl.CollisionResult()
        self._fcl.collide(self.sphere, self.object, self.request, result)
        return bool(result.is_collision)
