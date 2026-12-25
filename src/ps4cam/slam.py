"""`ps4cam slam`: live ORB-SLAM3 with a dense, coloured room in Rerun.

ORB-SLAM3 (stereo_ps4eye) runs headless and publishes over Zenoh:
  ps4cam/slam/frame  every frame: header, left BGR, right grey, keypoints
  ps4cam/slam/map    once a second: keyframe poses and map points
Each message is [u32 header length][JSON header][raw payload].

Dense depth is computed here with SGBM and stored per keyframe, in that
keyframe's coordinates. Rerun places each keyframe's points with the
keyframe's pose, so when ORB-SLAM3 corrects a keyframe (loop closure,
bundle adjustment) the coloured points move with it.
"""

import json
import os
import shutil
import signal
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import camera

# ORB-SLAM3 eTrackingState
NOT_READY, NO_IMAGES, NOT_INITIALIZED, OK, RECENTLY_LOST, LOST = -1, 0, 1, 2, 3, 4

DENSE_EVERY_S = 0.4
DENSE_STEP = 3  # sample every Nth pixel of the depth map
MAX_DEPTH_M = 4.0
MIN_DEPTH_M = 0.25
KF_POINT_CAP = 40_000  # per keyframe, after voxel thinning
VOXEL_M = 0.01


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


def voxel_thin(xyz, rgb, voxel=VOXEL_M):
    """Keep one point per voxel."""
    keys = np.floor(xyz / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return xyz[idx], rgb[idx]


@dataclass
class KeyframeCloud:
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))

    def add(self, xyz, rgb):
        self.xyz, self.rgb = voxel_thin(np.vstack([self.xyz, xyz]), np.vstack([self.rgb, rgb]))
        if len(self.xyz) > KF_POINT_CAP:
            keep = np.random.default_rng(0).choice(len(self.xyz), KF_POINT_CAP, replace=False)
            self.xyz, self.rgb = self.xyz[keep], self.rgb[keep]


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
        return "Lost: starting a new map", advice + ["Point back at the area you mapped first."]
    return "Starting ORB-SLAM3", advice


class Viewer:
    """Everything that talks to Rerun."""

    def __init__(self, rr, rect: Rectifier, size):
        import rerun.blueprint as rrb

        self.rr = rr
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
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=rect.K, resolution=list(size),
                                                image_plane_distance=0.15), static=True)
        self.trail = []

    def status(self, f, stats, counts):
        title, advice = status_text(f, stats)
        lines = [f"# {title}", ""] + [f"- {a}" for a in advice] + [
            "",
            f"**Keyframes** {counts['kfs']}  ·  **Map points** {counts['mappts']}  ·  "
            f"**Room points** {counts['dense']:,}  ·  **Path** {counts['path_m']:.1f} m",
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

    def keyframe_cloud(self, kf_id, T_w_kf, cloud: KeyframeCloud):
        rr = self.rr
        path = f"world/room/kf_{kf_id}"
        rr.log(path, rr.Transform3D(translation=T_w_kf[:3, 3], mat3x3=T_w_kf[:3, :3]))
        rr.log(path, rr.Points3D(cloud.xyz, colors=cloud.rgb, radii=0.004))

    def keyframe_pose(self, kf_id, T_w_kf):
        self.rr.log(f"world/room/kf_{kf_id}", self.rr.Transform3D(translation=T_w_kf[:3, 3], mat3x3=T_w_kf[:3, :3]))

    def sparse_map(self, header, pts):
        rr = self.rr
        rr.log("world/map/points", rr.Points3D(pts, colors=[150, 150, 160], radii=0.006))
        kf_pos = np.array([pose(T)[:3, 3] for _, T in header["kfs"]]) if header["kfs"] else np.zeros((0, 3))
        rr.log("world/map/keyframes", rr.Points3D(kf_pos, colors=[90, 160, 255], radii=0.012))

    def reset(self):
        self.rr.log("world/room", self.rr.Clear(recursive=True))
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


def run(calib_dir: Path, orb_dir: Path, out_dir: Path) -> None:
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

    rr.init("ps4cam slam")
    _spawn_rerun(rr)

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

    log = open(out_dir / f"slam-{stamp}.log", "w")
    orb = subprocess.Popen([str(binary), str(vocab), str(settings), "-1", str(out_dir / f"trajectory-{stamp}")],
                           stdout=log, stderr=subprocess.STDOUT, preexec_fn=_die_with_parent)

    viewer = rect = dense = None
    clouds: dict[int, KeyframeCloud] = {}
    kf_poses: dict[int, np.ndarray] = {}
    map_id = None
    counts = {"kfs": 0, "mappts": 0, "dense": 0, "path_m": 0.0}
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
                if map_id is not None and h["map_id"] != map_id:
                    viewer.reset()
                    clouds.clear()
                    kf_poses.clear()
                    counts["path_m"] = 0.0
                    last_pos = None
                map_id = h["map_id"]
                pts = floats(raw, 3)
                viewer.sparse_map(h, pts)
                kf_poses = {int(i): pose(T) for i, T in h["kfs"]}
                for kf_id in list(clouds):
                    if kf_id in kf_poses:
                        viewer.keyframe_pose(kf_id, kf_poses[kf_id])
                    else:  # culled by ORB-SLAM3
                        viewer.rr.log(f"world/room/kf_{kf_id}", viewer.rr.Clear(recursive=True))
                        del clouds[kf_id]
                counts["kfs"], counts["mappts"] = len(kf_poses), len(pts)

            if fr is None:
                if viewer is not None:
                    viewer.status(f, stats, counts)
                time.sleep(0.01)
                continue

            f = Frame.parse(fr)
            size = (f.header["w"], f.header["h"])
            if viewer is None:
                rect = Rectifier(npz, size)
                dense = Dense(rect.K, rect.baseline)
                viewer = Viewer(rr, rect, size)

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
            if (f.header["state"] == OK and "ref_kf" in f.header and not stats["blurry"]
                    and now - last_dense > DENSE_EVERY_S):
                last_dense = now
                xyz, rgb = dense.points(left_r, right_r)
                kf_id = int(f.header["ref_kf"])
                T_w_kf = pose(f.header["T_w_ref"])
                # Camera points -> world -> reference keyframe coordinates.
                T_kf_c = np.linalg.inv(T_w_kf) @ pose(f.header["Twc"])
                cloud = clouds.setdefault(kf_id, KeyframeCloud())
                cloud.add(transform(T_kf_c, xyz), rgb)
                viewer.keyframe_cloud(kf_id, kf_poses.get(kf_id, T_w_kf), cloud)
                counts["dense"] = sum(len(c.xyz) for c in clouds.values())

            viewer.status(f, stats, counts)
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

        if clouds:
            parts = [(transform(kf_poses.get(i, np.eye(4)), c.xyz), c.rgb) for i, c in clouds.items() if i in kf_poses]
            if parts:
                xyz = np.vstack([p[0] for p in parts])
                rgb = np.vstack([p[1] for p in parts])
                ply = out_dir / f"room-{stamp}.ply"
                save_ply(ply, xyz, rgb)
                print(f"saved {len(xyz):,} coloured points to {ply}")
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
