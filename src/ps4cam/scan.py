"""`ps4cam scan`: fuse full-resolution stereo depth into a coloured mesh.

Runs alongside `ps4cam slam`'s session: ORB-SLAM3 tracks at half resolution
and publishes every Nth frame at full resolution on ps4cam/slam/full. Each
of those is rectified, turned into depth with SGBM, and integrated with its
pose into an Open3D TSDF volume (VoxelBlockGrid), which averages the noise
out and gives a mesh.

The scan lives in the coordinate frame of the ORB-SLAM3 map it started in.
If tracking is lost and ORB-SLAM3 starts another map, integration pauses
until it is back in (or merged into) the scan's map.
"""

import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import camera
from .slam import OK, Rectifier, pose, unpack

FULL_EVERY = 3  # integrate every 3rd camera frame (~10 Hz)
# Disparity search: 64..256 px at f~855 px and an 80 mm baseline covers
# roughly 0.27 m to 1.07 m, which suits objects on a desk.
MIN_DISP, NUM_DISP = 64, 192


@dataclass
class ScanConfig:
    voxel_m: float = 0.002
    max_depth_m: float = 1.0


@dataclass
class FullFrame:
    header: dict
    left: np.ndarray  # BGR, full resolution, not rectified
    right: np.ndarray  # grey

    @classmethod
    def parse(cls, payload: bytes):
        h, raw = unpack(payload)
        w, hh = h["w"], h["h"]
        n_left = w * hh * 3
        left = np.frombuffer(raw[:n_left], np.uint8).reshape(hh, w, 3)
        right = np.frombuffer(raw[n_left : n_left + w * hh], np.uint8).reshape(hh, w)
        return cls(h, left, right)


class ScanDepth:
    """Full-resolution SGBM depth in metres (0 where unknown)."""

    def __init__(self, K, baseline, max_depth):
        self.fb = K[0, 0] * baseline
        self.max_depth = max_depth
        block = 5
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=MIN_DISP, numDisparities=NUM_DISP, blockSize=block,
            P1=8 * block * block, P2=32 * block * block,
            uniquenessRatio=10, speckleWindowSize=200, speckleRange=2,
            disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def __call__(self, left_bgr, right_grey):
        disp = self.sgbm.compute(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), right_grey).astype(np.float32) / 16
        depth = np.zeros_like(disp)
        ok = disp >= MIN_DISP
        depth[ok] = self.fb / disp[ok]
        depth[depth > self.max_depth] = 0
        return remove_edges(depth)


def remove_edges(depth, rel=0.02):
    """Drop 'flying pixels' along depth discontinuities, which smear meshes."""
    k = np.ones((5, 5), np.uint8)
    hi = cv2.dilate(depth, k)
    lo = cv2.erode(np.where(depth > 0, depth, 1e3).astype(np.float32), k)
    out = depth.copy()
    out[(hi - lo) > rel * np.maximum(depth, 1e-3)] = 0
    return out


class Fusion:
    """TSDF volume (Open3D VoxelBlockGrid) fed with depth + colour + pose."""

    def __init__(self, K, size, voxel_m, max_depth_m):
        import open3d as o3d
        import open3d.core as o3c

        self.o3d, self.o3c = o3d, o3c
        self.K = o3c.Tensor(K.astype(np.float64))
        self.max_depth = max_depth_m
        self.vbg = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
            attr_channels=((1), (1), (3)),
            voxel_size=voxel_m, block_resolution=16, block_count=100_000,
            device=o3c.Device("CPU:0"))
        self.views = 0

    def integrate(self, depth_m, rgb, T_w_c):
        o3d, o3c = self.o3d, self.o3c
        depth = o3d.t.geometry.Image(o3c.Tensor((depth_m * 1000).astype(np.uint16)))
        color = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(rgb)))
        extrinsic = o3c.Tensor(np.linalg.inv(T_w_c))  # world -> camera
        blocks = self.vbg.compute_unique_block_coordinates(depth, self.K, extrinsic, 1000.0, self.max_depth)
        self.vbg.integrate(blocks, depth, color, self.K, self.K, extrinsic, 1000.0, self.max_depth)
        self.views += 1

    def mesh(self, min_weight=None):
        """(vertices Nx3 float32, triangles Mx3 int32, colours Nx3 uint8)."""
        # A voxel needs a few views before it is trusted; early on, show what there is.
        w = min_weight if min_weight is not None else min(3.0, max(1.0, self.views / 3))
        m = self.vbg.extract_triangle_mesh(weight_threshold=w)
        v = m.vertex.positions.numpy().astype(np.float32)
        t = m.triangle.indices.numpy().astype(np.int32)
        if not len(v):
            return v.reshape(0, 3), t.reshape(0, 3), np.zeros((0, 3), np.uint8)
        c = m.vertex.colors.numpy() if "colors" in m.vertex else np.full_like(v, 0.7)
        c = np.clip(c * 255 if c.max() <= 1.0 else c, 0, 255).astype(np.uint8)
        return v, t, c


def save_mesh(path: Path, v, t, c):
    """Binary PLY with per-vertex colour; opens in MeshLab, Blender, etc."""
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 f"element face {len(t)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        vert = np.empty(len(v), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        vert["p"], vert["c"] = v, c
        f.write(vert.tobytes())
        face = np.empty(len(t), dtype=[("n", "u1"), ("i", "<i4", 3)])
        face["n"], face["i"] = 3, t
        f.write(face.tobytes())


class Scanner:
    """Background thread: latest full-res frame -> depth -> TSDF -> mesh in Rerun."""

    def __init__(self, rr, npz: Path, cfg: ScanConfig):
        self.rr = rr
        size = (camera.EYE_WIDTH, camera.EYE_HEIGHT)
        self.rect = Rectifier(npz, size)
        self.depth = ScanDepth(self.rect.K, self.rect.baseline, cfg.max_depth_m)
        self.fusion = Fusion(self.rect.K, size, cfg.voxel_m, cfg.max_depth_m)
        self.scan_map = None
        self.paused = False
        self.triangles = 0
        self.depth_ms = 0.0
        self._latest = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, payload: bytes):
        with self._lock:
            self._latest = payload

    def status_lines(self) -> list[str]:
        if self.scan_map is None:
            return ["Scan starts once tracking is solid. Point at the object from about 30-60 cm."]
        if self.paused:
            return ["**Scan paused**: tracking moved to another map. "
                    "Go back to where the scan started and hold still until it picks up again."]
        return [f"**Scanning**: {self.fusion.views} views fused, {self.triangles:,} triangles "
                f"(depth {self.depth_ms:.0f} ms/view). Circle the object slowly, covering top and sides."]

    def _run(self):
        last_mesh, mesh_cost = 0.0, 0.0
        while not self._stop.is_set():
            with self._lock:
                payload, self._latest = self._latest, None
            if payload is None:
                time.sleep(0.005)
                continue
            fr = FullFrame.parse(payload)
            h = fr.header
            if h["state"] != OK or "Twc" not in h:
                continue
            if self.scan_map is None:
                self.scan_map = h["map_id"]
            self.paused = h["map_id"] != self.scan_map
            if self.paused:
                continue

            t0 = time.perf_counter()
            left, right = self.rect(fr.left, fr.right)
            depth = self.depth(left, right)
            self.depth_ms = 0.8 * self.depth_ms + 0.2 * (time.perf_counter() - t0) * 1000
            self.fusion.integrate(depth, cv2.cvtColor(left, cv2.COLOR_BGR2RGB), pose(h["Twc"]))

            # Re-mesh every couple of seconds, backing off as the mesh grows.
            now = time.monotonic()
            if now - last_mesh > max(2.0, 5 * mesh_cost):
                t1 = time.perf_counter()
                v, t, c = self.fusion.mesh()
                mesh_cost = time.perf_counter() - t1
                last_mesh = now
                self.triangles = len(t)
                self.rr.set_time("time", duration=h["t"])
                self.rr.log("world/scan", self.rr.Mesh3D(vertex_positions=v, triangle_indices=t, vertex_colors=c))

    def finish(self, path: Path):
        """Stop and save the final mesh; returns the path, or None if empty."""
        self._stop.set()
        self._thread.join(timeout=10)
        if self.fusion.views == 0:
            return None
        v, t, c = self.fusion.mesh()
        if not len(t):
            return None
        save_mesh(path, v, t, c)
        return path
