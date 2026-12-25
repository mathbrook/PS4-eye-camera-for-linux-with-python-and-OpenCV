"""`ps4cam slam`: live ORB-SLAM3 with a dense, coloured room in Rerun.

ORB-SLAM3 (stereo_ps4eye) runs headless and publishes over Zenoh:
  ps4cam/slam/frame  every frame: header, left BGR, right grey, keypoints
  ps4cam/slam/map    once a second: keyframe poses and map points
Each message is [u32 header length][JSON header][raw payload].

Dense depth is computed here with SGBM and stored per keyframe, in that
keyframe's coordinates. Rerun places each keyframe's points with the
keyframe's pose, so when ORB-SLAM3 corrects a keyframe (loop closure,
bundle adjustment) the coloured points move with it.

When tracking is lost ORB-SLAM3 starts a new map; earlier maps' points are
kept (hidden while another map is active) and every map is saved on exit.
"""

import json
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import camera

# ORB-SLAM3 eTrackingState
NOT_READY, NO_IMAGES, NOT_INITIALIZED, OK, RECENTLY_LOST, LOST = -1, 0, 1, 2, 3, 4

DENSE_EVERY_S = 0.1  # SGBM takes ~7 ms at 632x400, so 10 Hz is cheap
DENSE_STEP = 3  # sample every Nth pixel of the depth map
MAX_DEPTH_M = 4.0
MIN_DEPTH_M = 0.25
VOXEL_M = 0.01  # one point per 1 cm cube
KF_POINT_CAP = 300_000  # per keyframe; a safety limit, not a working one
CONSOLIDATE_EVERY = 20  # new-point batches per keyframe before re-sending its whole cloud


def unpack(payload: bytes):
    """Split a message into (header dict, raw payload bytes)."""
    (n,) = struct.unpack_from("<I", payload, 0)
    return json.loads(payload[4 : 4 + n]), memoryview(payload)[4 + n :]


def floats(raw, cols: int) -> np.ndarray:
    """float32 rows from a message buffer, copied so they are aligned.

    The payload starts after a JSON header of any length, so a view into it is
    often misaligned, and Rerun's Arrow import panics on that.
    """
    return np.frombuffer(raw, np.float32).reshape(-1, cols).copy()


def pose(values) -> np.ndarray:
    return np.asarray(values, np.float64).reshape(4, 4)


@dataclass
class Frame:
    header: dict
    left: np.ndarray  # BGR, as ORB-SLAM3 saw it (not rectified)
    right: np.ndarray  # grey
    keypoints: np.ndarray  # Nx2, rectified image coordinates

    @classmethod
    def parse(cls, payload: bytes):
        h, raw = unpack(payload)
        w, hh = h["w"], h["h"]
        n_left, n_right = w * hh * 3, w * hh
        left = np.frombuffer(raw[:n_left], np.uint8).reshape(hh, w, 3)
        right = np.frombuffer(raw[n_left : n_left + n_right], np.uint8).reshape(hh, w)
        kps = floats(raw[n_left + n_right :], 2)
        return cls(h, left, right, kps)


class Rectifier:
    """Rectify exactly as ORB-SLAM3 does (Settings::precomputeRectificationMaps)."""

    def __init__(self, calib: Path, size):
        c = np.load(calib)
        s = size[0] / camera.EYE_WIDTH
        K1, K2 = c["K1"].copy(), c["K2"].copy()
        K1[:2] *= s
        K2[:2] *= s
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, c["D1"], K2, c["D2"], size, c["R"], c["T"],
            flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1, newImageSize=size)
        self.maps = [cv2.initUndistortRectifyMap(K, D, R, P[:3, :3], size, cv2.CV_32FC1)
                     for K, D, R, P in ((K1, c["D1"], R1, P1), (K2, c["D2"], R2, P2))]
        self.K = P1[:3, :3]
        self.baseline = float(np.linalg.norm(c["T"]))

    def __call__(self, left, right):
        return (cv2.remap(left, *self.maps[0], cv2.INTER_LINEAR),
                cv2.remap(right, *self.maps[1], cv2.INTER_LINEAR))


class Dense:
    """SGBM depth -> coloured points in the camera frame."""

    def __init__(self, K, baseline):
        self.fx, self.fy, self.cx, self.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        self.fb = self.fx * baseline
        block = 5
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=64, blockSize=block,
            P1=8 * block * block, P2=32 * block * block,
            uniquenessRatio=12, speckleWindowSize=100, speckleRange=2,
            disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def points(self, left_bgr, right_grey):
        disp = self.sgbm.compute(cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY), right_grey)
        disp = disp[::DENSE_STEP, ::DENSE_STEP].astype(np.float32) / 16
        v, u = np.mgrid[0 : left_bgr.shape[0] : DENSE_STEP, 0 : left_bgr.shape[1] : DENSE_STEP]
        ok = disp > 0.5
        z = np.zeros_like(disp)
        z[ok] = self.fb / disp[ok]
        ok &= (z > MIN_DEPTH_M) & (z < MAX_DEPTH_M)
        z, u, v = z[ok], u[ok], v[ok]
        xyz = np.stack([(u - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z], 1)
        rgb = left_bgr[v, u][:, ::-1]
        return xyz.astype(np.float32), rgb


def transform(T, xyz):
    return xyz @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)


def voxel_keys(xyz, voxel=VOXEL_M) -> np.ndarray:
    """One int64 per voxel (21 bits per axis: +-10 km at 1 cm)."""
    k = np.floor(xyz / voxel).astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def voxel_thin(xyz, rgb, voxel=VOXEL_M):
    """Keep one point per voxel."""
    _, idx = np.unique(voxel_keys(xyz, voxel), return_index=True)
    return xyz[idx], rgb[idx]


class VoxelCloud:
    """Points in one keyframe's frame, at most one per voxel."""

    def __init__(self):
        self.xyz = np.zeros((0, 3), np.float32)
        self.rgb = np.zeros((0, 3), np.uint8)
        self.keys = np.zeros(0, np.int64)  # sorted, for membership tests

    def __len__(self):
        return len(self.xyz)

    def add(self, xyz, rgb):
        """Add points; returns only the ones that landed in new voxels."""
        keys, idx = np.unique(voxel_keys(xyz), return_index=True)
        xyz, rgb = xyz[idx], rgb[idx]
        if len(self.keys):
            pos = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
            fresh = self.keys[pos] != keys
            keys, xyz, rgb = keys[fresh], xyz[fresh], rgb[fresh]
        room = KF_POINT_CAP - len(self.xyz)
        keys, xyz, rgb = keys[:room], xyz[:room], rgb[:room]
        self.keys = np.sort(np.concatenate([self.keys, keys]))
        self.xyz = np.vstack([self.xyz, xyz])
        self.rgb = np.vstack([self.rgb, rgb])
        return xyz, rgb


class Room:
    """Dense clouds per keyframe, across every map ORB-SLAM3 makes.

    ORB-SLAM3 starts a new map when it loses track, and may merge maps later.
    Nothing is thrown away: each map keeps its last known keyframe poses, so
    every map can be shown again or exported.
    """

    def __init__(self):
        self.clouds: dict[int, VoxelCloud] = {}
        self.home_map: dict[int, int] = {}  # keyframe -> map it was first seen in
        self.poses: dict[int, dict[int, np.ndarray]] = {}  # map -> keyframe -> T_w_kf
        self.active_map: int | None = None

    def update_map(self, map_id: int, kf_poses: dict[int, np.ndarray]):
        self.active_map = map_id
        self.poses[map_id] = kf_poses

    def add(self, kf_id: int, xyz_kf, rgb):
        self.home_map.setdefault(kf_id, self.active_map if self.active_map is not None else 0)
        return self.clouds.setdefault(kf_id, VoxelCloud()).add(xyz_kf, rgb)

    def active_keyframes(self) -> dict[int, np.ndarray]:
        """Keyframes with clouds in the active map, with their poses."""
        poses = self.poses.get(self.active_map, {})
        return {k: T for k, T in poses.items() if k in self.clouds}

    def total_points(self) -> int:
        return sum(len(c) for c in self.clouds.values())

    def map_cloud(self, map_id: int):
        """All points of one map in its world frame, thinned to one per voxel."""
        parts = [(transform(T, self.clouds[k].xyz), self.clouds[k].rgb)
                 for k, T in self.poses.get(map_id, {}).items() if k in self.clouds]
        if not parts:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        return voxel_thin(np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]))


def status_text(f: Frame | None, stats: dict) -> tuple[str, list[str]]:
    """Headline and advice for the status panel."""
    if f is None:
        return "Starting ORB-SLAM3", ["Loading the vocabulary takes about 15 seconds."]
    state, nkp = f.header["state"], f.header["nkp"]
    advice = []
    if stats.get("brightness", 255) < 45:
        advice.append("Too dark: turn on a light.")
    if stats.get("blurry"):
        advice.append("Image is blurry: move more slowly.")
    if f.header.get("track_ms", 0) > 60:
        advice.append("SLAM is falling behind: slow down.")
    if state == NOT_INITIALIZED:
        return "Looking for a starting point", advice + [
            "Point the camera at a well-lit area with lots of detail, and hold it fairly still."]
    if state == OK:
        if nkp < 60:
            return "Tracking (weak)", advice + [
                f"Only {nkp} points matched. Aim at something with more texture, or move back toward mapped areas."]
        return "Tracking", advice or ["All good. Sweep slowly across the room to fill it in."]
    if state == RECENTLY_LOST:
        return "Lost", advice + ["Hold still, then move back to where you just were."]
    if state == LOST:
        return "Lost: starting a new map", advice + [
            "Earlier maps are kept. Point back at an area you mapped to rejoin it."]
    return "Starting ORB-SLAM3", advice


def kf_path(map_id: int, kf_id: int) -> str:
    return f"world/room/map_{map_id}/kf_{kf_id}"


class Viewer:
    """Everything that talks to Rerun.

    Each keyframe is an entity with the keyframe's pose. Its points live in
    keyframe coordinates under `base` (everything so far, re-logged every
    CONSOLIDATE_EVERY batches) and `new/b_<n>` (each batch since), so only new
    points are sent most of the time.
    """

    def __init__(self, rr, K, size, blueprint=True):
        self.rr = rr
        if blueprint:
            import rerun.blueprint as rrb

            rr.send_blueprint(rrb.Blueprint(
                rrb.Horizontal(
                    rrb.Spatial3DView(origin="world", name="Room"),
                    rrb.Vertical(
                        rrb.TextDocumentView(origin="status", name="Status"),
                        rrb.Spatial2DView(origin="world/camera/image", name="Camera"),
                        rrb.TimeSeriesView(origin="stats", name="Tracking"),
                        row_shares=[2, 3, 2],
                    ),
                    column_shares=[3, 2],
                ),
                collapse_panels=True,
            ))
        rr.log("world", rr.ViewCoordinates.RDF, static=True)  # ORB-SLAM3: x right, y down, z forward
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, resolution=list(size),
                                                image_plane_distance=0.15), static=True)
        self.trail = []
        self.shown: dict[int, int] = {}  # visible keyframe -> batches since its last base

    def status(self, f, stats, counts, extra=()):
        title, advice = status_text(f, stats)
        lines = [f"# {title}", ""] + [f"- {a}" for a in advice] + ["", *extra] + [
            "",
            f"**Keyframes** {counts['kfs']}  ·  **Map points** {counts['mappts']}  ·  "
            f"**Room points** {counts['dense']:,}  ·  **Maps** {counts['maps']}  ·  "
            f"**Path** {counts['path_m']:.1f} m",
        ]
        self.rr.log("status", self.rr.TextDocument("\n".join(lines), media_type=self.rr.MediaType.MARKDOWN))

    def frame(self, f: Frame, left_rect, stats):
        rr = self.rr
        rr.set_time("time", duration=f.header["t"])
        ok = f.header["state"] == OK
        if ok:
            Twc = pose(f.header["Twc"])
            rr.log("world/camera", rr.Transform3D(translation=Twc[:3, 3], mat3x3=Twc[:3, :3]))
            self.trail.append(Twc[:3, 3].copy())
            if len(self.trail) > 1:
                rr.log("world/path", rr.LineStrips3D([np.array(self.trail)], colors=[[255, 170, 40]], radii=0.004))
        rr.log("world/camera/image", rr.Image(cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB)).compress(jpeg_quality=70))
        colour = [80, 220, 120] if ok else [255, 80, 80]
        rr.log("world/camera/image/features", rr.Points2D(f.keypoints, colors=colour, radii=2.5))
        rr.log("stats/tracked_points", rr.Scalars(f.header["nkp"]))
        rr.log("stats/fps", rr.Scalars(stats["fps"]))
        rr.log("stats/track_ms", rr.Scalars(f.header.get("track_ms", 0)))

    def _pose(self, path, T):
        self.rr.log(path, self.rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))

    def _base(self, path, cloud: VoxelCloud):
        rr = self.rr
        rr.log(f"{path}/base", rr.Points3D(cloud.xyz, colors=cloud.rgb, radii=0.004))
        rr.log(f"{path}/new", rr.Clear(recursive=True))

    def new_points(self, room: Room, kf_id, T_w_kf, xyz, rgb):
        """Show a batch of new points for a keyframe of the active map."""
        path = kf_path(room.home_map[kf_id], kf_id)
        if kf_id not in self.shown:
            self._pose(path, T_w_kf)
            self.shown[kf_id] = 0
        if not len(xyz):
            return
        n = self.shown[kf_id]
        if n >= CONSOLIDATE_EVERY:
            self._base(path, room.clouds[kf_id])
            self.shown[kf_id] = 0
        else:
            self.rr.log(f"{path}/new/b_{n}", self.rr.Points3D(xyz, colors=rgb, radii=0.004))
            self.shown[kf_id] = n + 1

    def sync_map(self, room: Room, header, pts):
        """Follow ORB-SLAM3's keyframe corrections; show only the active map."""
        rr = self.rr
        rr.log("world/map/points", rr.Points3D(pts, colors=[150, 150, 160], radii=0.006))
        kf_pos = np.array([pose(T)[:3, 3] for _, T in header["kfs"]]) if header["kfs"] else np.zeros((0, 3))
        rr.log("world/map/keyframes", rr.Points3D(kf_pos, colors=[90, 160, 255], radii=0.012))

        active = room.active_keyframes()
        for kf_id in list(self.shown):
            if kf_id not in active:  # another map, or culled: hide (data is kept)
                rr.log(kf_path(room.home_map[kf_id], kf_id), rr.Clear(recursive=True))
                del self.shown[kf_id]
        for kf_id, T in active.items():
            path = kf_path(room.home_map[kf_id], kf_id)
            self._pose(path, T)
            if kf_id not in self.shown:  # back in view (map merged or revisited)
                self._base(path, room.clouds[kf_id])
                self.shown[kf_id] = 0

    def new_map(self):
        self.rr.log("world/path", self.rr.Clear(recursive=True))
        self.trail.clear()


def save_ply(path: Path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = xyz, rgb
        f.write(rec.tobytes())


def save_maps(clouds: dict[int, tuple], out_dir: Path, stamp: str) -> list[Path]:
    """room-<stamp>.ply for the biggest map, room-<stamp>-map<N>.ply for the rest."""
    saved = []
    ranked = sorted(((len(xyz), m) for m, (xyz, _) in clouds.items() if len(xyz)), reverse=True)
    for i, (_, m) in enumerate(ranked):
        path = out_dir / (f"room-{stamp}.ply" if i == 0 else f"room-{stamp}-map{m}.ply")
        save_ply(path, *clouds[m])
        saved.append(path)
    return saved


def _spawn_rerun(rr):
    # Prefer the viewer from nixpkgs (it matches the SDK version and runs on
    # NixOS); the copy bundled in the pip wheel needs an FHS system.
    exe = os.environ.get("PS4CAM_RERUN") or shutil.which("rerun")
    rr.spawn(executable_path=exe, memory_limit="25%")


def _die_with_parent():
    # Runs in the child before exec: have the kernel SIGTERM ORB-SLAM3 if this
    # process dies without cleaning up, so it never keeps holding the camera.
    import ctypes

    PR_SET_PDEATHSIG = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


def run(calib_dir: Path, orb_dir: Path, out_dir: Path, scan=None) -> None:
    """Live session. With `scan` (a scan.ScanConfig), fuse a mesh instead of room points."""
    import rerun as rr
    import zenoh

    settings = calib_dir / "orbslam3.yaml"
    npz = calib_dir / "stereo.npz"
    binary = orb_dir / "Examples" / "Stereo" / "stereo_ps4eye"
    vocab = orb_dir / "Vocabulary" / "ORBvoc.txt"
    for p in (settings, npz, binary, vocab):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    if camera.find_device() is None:
        raise SystemExit("PS4 camera not found. Did you run `ps4cam init`?")

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")

    rr.init("ps4cam scan" if scan else "ps4cam slam")
    _spawn_rerun(rr)

    scanner = None
    env = dict(os.environ)
    if scan:
        from .scan import FULL_EVERY, Scanner

        scanner = Scanner(rr, npz, scan)
        env["PS4EYE_FULL_EVERY"] = str(FULL_EVERY)

    latest = {"frame": None, "map": None}
    lock = threading.Lock()

    def on_frame(sample):
        with lock:
            latest["frame"] = bytes(sample.payload.to_bytes())

    def on_map(sample):
        with lock:
            latest["map"] = bytes(sample.payload.to_bytes())

    session = zenoh.open(zenoh.Config())
    subs = [session.declare_subscriber("ps4cam/slam/frame", on_frame),
            session.declare_subscriber("ps4cam/slam/map", on_map)]
    if scanner:
        subs.append(session.declare_subscriber(
            "ps4cam/slam/full", lambda sample: scanner.submit(bytes(sample.payload.to_bytes()))))

    log = open(out_dir / f"slam-{stamp}.log", "w")
    orb = subprocess.Popen([str(binary), str(vocab), str(settings), "-1", str(out_dir / f"trajectory-{stamp}")],
                           stdout=log, stderr=subprocess.STDOUT, preexec_fn=_die_with_parent, env=env)

    viewer = rect = dense = None
    room = Room()
    counts = {"kfs": 0, "mappts": 0, "dense": 0, "maps": 0, "path_m": 0.0}
    stats = {"fps": 0.0}
    last_dense = 0.0
    last_t = None
    last_pos = None
    sharp_ref = None
    f = None

    stop = False

    def on_sigint(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_sigint)
    print("ORB-SLAM3 starting; the Rerun viewer shows status. Ctrl-C here to finish.", flush=True)

    try:
        while not stop and orb.poll() is None:
            with lock:
                fr, mp = latest["frame"], latest["map"]
                latest["frame"] = latest["map"] = None

            if mp is not None and viewer is not None:
                h, raw = unpack(mp)
                if room.active_map is not None and h["map_id"] != room.active_map:
                    viewer.new_map()
                    last_pos = None
                room.update_map(h["map_id"], {int(i): pose(T) for i, T in h["kfs"]})
                pts = floats(raw, 3)
                viewer.sync_map(room, h, pts)
                counts["kfs"], counts["mappts"] = len(h["kfs"]), len(pts)
                counts["maps"] = len({m for m in room.home_map.values()})

            extra = scanner.status_lines() if scanner else ()
            if fr is None:
                if viewer is not None:
                    viewer.status(f, stats, counts, extra)
                time.sleep(0.005)
                continue

            f = Frame.parse(fr)
            size = (f.header["w"], f.header["h"])
            if viewer is None:
                rect = Rectifier(npz, size)
                dense = Dense(rect.K, rect.baseline)
                viewer = Viewer(rr, rect.K, size)

            t = f.header["t"]
            if last_t is not None and t > last_t:
                stats["fps"] = 0.8 * stats["fps"] + 0.2 / (t - last_t)
            last_t = t

            left_r, right_r = rect(f.left, f.right)
            grey = cv2.cvtColor(left_r, cv2.COLOR_BGR2GRAY)
            stats["brightness"] = float(grey.mean())
            sharp = cv2.Laplacian(grey, cv2.CV_32F).var()
            sharp_ref = sharp if sharp_ref is None else max(0.995 * sharp_ref, sharp)
            stats["blurry"] = sharp < 0.35 * sharp_ref

            viewer.frame(f, left_r, stats)
            if f.header["state"] == OK:
                pos = pose(f.header["Twc"])[:3, 3]
                if last_pos is not None:
                    counts["path_m"] += float(np.linalg.norm(pos - last_pos))
                last_pos = pos

            now = time.monotonic()
            if (not scanner and f.header["state"] == OK and "ref_kf" in f.header
                    and not stats["blurry"] and now - last_dense > DENSE_EVERY_S):
                last_dense = now
                xyz, rgb = dense.points(left_r, right_r)
                kf_id = int(f.header["ref_kf"])
                T_w_kf = pose(f.header["T_w_ref"])
                # Camera points -> world -> reference keyframe coordinates.
                T_kf_c = np.linalg.inv(T_w_kf) @ pose(f.header["Twc"])
                new_xyz, new_rgb = room.add(kf_id, transform(T_kf_c, xyz), rgb)
                viewer.new_points(room, kf_id, room.active_keyframes().get(kf_id, T_w_kf), new_xyz, new_rgb)
                counts["dense"] = room.total_points()

            viewer.status(f, stats, counts, extra)
    finally:
        for s in subs:
            s.undeclare()
        if orb.poll() is None:
            orb.send_signal(signal.SIGINT)  # lets it save the trajectory
            try:
                orb.wait(timeout=20)
            except subprocess.TimeoutExpired:
                orb.kill()
        log.close()
        session.close()

        for path in save_maps({m: room.map_cloud(m) for m in room.poses}, out_dir, stamp):
            print(f"saved {path}")
        if scanner:
            mesh = scanner.finish(out_dir / f"scan-{stamp}.ply")
            print(f"saved {mesh}" if mesh else "scan is empty: nothing saved")
        # Otherwise the viewer keeps showing the last live status forever.
        lines = ["# Stopped", ""]
        if orb.returncode not in (0, None, -signal.SIGINT):
            errors = [ln.strip() for ln in Path(log.name).read_text(errors="replace").splitlines()
                      if "ERROR" in ln or "terminate" in ln][-2:]
            lines += [f"ORB-SLAM3 exited with code {orb.returncode}."] + [f"- `{e}`" for e in errors]
            print(f"ORB-SLAM3 exited with {orb.returncode}; see {log.name}")
        else:
            lines += ["Session ended. Run `ps4cam slam` again to start a new one."]
        rr.log("status", rr.TextDocument("\n".join(lines), media_type=rr.MediaType.MARKDOWN))


def export(rrd: Path, out_dir: Path) -> list[Path]:
    """Rebuild room point clouds from a `ps4cam slam` Rerun recording.

    For each keyframe, takes the last pose and every batch of points it was
    sent (Clears from map switches are ignored, so nothing hidden is lost).
    """
    import rerun as rr

    last: dict[str, object] = {}  # column -> last non-empty value
    with rr.server.Server(host="127.0.0.1", datasets={"s": [str(rrd)]}) as srv:
        # Keep the client and dataset alive while the query streams.
        client = srv.client()
        dataset = client.get_dataset("s")
        df = dataset.filter_contents("/world/room/**").reader(index="time")
        for batch in df.execute_stream():
            b = batch.to_pyarrow()
            for name in b.schema.names:
                if "/world/room/map_" not in name:
                    continue
                col = b.column(name)
                for i in range(len(col) - 1, -1, -1):
                    v = col[i]
                    if v.is_valid and v.as_py():
                        last[name] = v
                        break

    # "/world/room/map_<m>/kf_<k>[/base|/new/b_<n>]:<Archetype>:<field>"
    by_kf: dict[tuple[int, int], dict[str, list]] = {}
    for name, v in last.items():
        path, _, comp = name.partition(":")
        parts = path.split("/")
        m, k = int(parts[3][4:]), int(parts[4][3:])
        entry = by_kf.setdefault((m, k), {"pos": [], "col": []})
        if comp.endswith("translation"):
            entry["t"] = np.array(v.as_py(), np.float32)
        elif comp.endswith("mat3x3"):
            entry["R"] = np.array(v.as_py(), np.float32).reshape(3, 3, order="F")  # Rerun is column-major
        elif comp.endswith("positions"):
            entry["pos"].append(np.array(v.as_py(), np.float32).reshape(-1, 3))
            key = name.replace("positions", "colors")
            c = np.array(last[key].as_py(), np.uint32) if key in last else np.full(len(entry["pos"][-1]), ~np.uint32(0))
            entry["col"].append(np.stack([(c >> 24) & 255, (c >> 16) & 255, (c >> 8) & 255], 1).astype(np.uint8))

    maps: dict[int, tuple[list, list]] = {}
    for (m, _), e in by_kf.items():
        if "t" not in e or "R" not in e or not e["pos"]:
            continue
        xs, cs = maps.setdefault(m, ([], []))
        xs.append(np.vstack(e["pos"]) @ e["R"].T + e["t"])
        cs.append(np.vstack(e["col"]))
    clouds = {m: voxel_thin(np.vstack(xs), np.vstack(cs)) for m, (xs, cs) in maps.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    return save_maps(clouds, out_dir, rrd.stem)
