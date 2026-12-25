"""Stereo calibration: capture chessboard pairs, solve, write ORB-SLAM3 settings."""

from pathlib import Path

import cv2
import numpy as np

from . import camera

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
FIND_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE


def _corners(gray, board):
    found, corners = cv2.findChessboardCorners(gray, board, FIND_FLAGS)
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)


def capture(out_dir: Path, board, device, swap) -> None:
    """Show both eyes; space saves a pair when the board is seen by both."""
    (out_dir / "left").mkdir(parents=True, exist_ok=True)
    (out_dir / "right").mkdir(parents=True, exist_ok=True)
    count = len(list((out_dir / "left").glob("*.png")))
    print("space: save pair   q: quit   (aim for 30+ pairs, vary angle and distance)")

    cap = camera.open_camera(device)
    for _, left, right in camera.frames(cap, swap):
        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        # Detect on a half-size image so the preview stays responsive.
        cl = _corners(cv2.pyrDown(gl), board)
        cr = _corners(cv2.pyrDown(gr), board)

        small_l, small_r = cv2.pyrDown(left), cv2.pyrDown(right)
        if cl is not None:
            cv2.drawChessboardCorners(small_l, board, cl, True)
        if cr is not None:
            cv2.drawChessboardCorners(small_r, board, cr, True)
        preview = np.hstack([small_l, small_r])
        both = cl is not None and cr is not None
        cv2.putText(preview, f"{count} saved", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0) if both else (0, 0, 255), 2)
        cv2.imshow("ps4cam calibration", preview)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and both:
            cv2.imwrite(str(out_dir / "left" / f"{count:03d}.png"), left)
            cv2.imwrite(str(out_dir / "right" / f"{count:03d}.png"), right)
            count += 1
    cap.release()
    cv2.destroyAllWindows()


def solve(pairs_dir: Path, board, square: float):
    """Run stereo calibration over saved pairs. Returns a dict of results."""
    objp = np.zeros((board[0] * board[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board[0], 0 : board[1]].T.reshape(-1, 2) * square

    obj, img_l, img_r = [], [], []
    for lpath in sorted((pairs_dir / "left").glob("*.png")):
        rpath = pairs_dir / "right" / lpath.name
        gl = cv2.imread(str(lpath), cv2.IMREAD_GRAYSCALE)
        gr = cv2.imread(str(rpath), cv2.IMREAD_GRAYSCALE)
        if gl is None or gr is None:
            continue
        cl, cr = _corners(gl, board), _corners(gr, board)
        if cl is None or cr is None:
            print(f"skipping {lpath.name}: board not found in both images")
            continue
        obj.append(objp)
        img_l.append(cl)
        img_r.append(cr)

    if len(obj) < 10:
        raise SystemExit(f"only {len(obj)} usable pairs; capture at least 10 (30+ is better)")

    size = (camera.EYE_WIDTH, camera.EYE_HEIGHT)
    err_l, K1, D1, _, _ = cv2.calibrateCamera(obj, img_l, size, None, None)
    err_r, K2, D2, _, _ = cv2.calibrateCamera(obj, img_r, size, None, None)
    err, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, img_l, img_r, K1, D1, K2, D2, size,
        criteria=CRITERIA, flags=cv2.CALIB_FIX_INTRINSIC,
    )
    print(f"{len(obj)} pairs, RMS reprojection error: left {err_l:.3f}px, "
          f"right {err_r:.3f}px, stereo {err:.3f}px")

    # OpenCV's (R, T) maps left-camera points into the right camera frame, so
    # for a correctly ordered rig T.x is negative (right eye sits at +x).
    if T[0, 0] > 0:
        print("warning: left and right look swapped; recapture with --swap")
    print(f"baseline: {np.linalg.norm(T) * 1000:.1f} mm")

    return dict(K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, rms=err)


def orbslam3_yaml(c, scale: float = 0.5, fps: int = 30) -> str:
    """ORB-SLAM3 v1.0 stereo settings. ORB-SLAM3 rectifies PinHole stereo itself.

    The settings describe images already downscaled by `scale` (the caller
    resizes frames), because ORB-SLAM3 ignores Camera.newWidth/newHeight for
    the intrinsics when it rectifies. Distortion is scale-invariant.
    """
    # Stereo.T_c1_c2 is the pose of camera 2 in camera 1: the inverse of (R, T).
    Rinv = c["R"].T
    tinv = -Rinv @ c["T"].reshape(3)
    T_c1_c2 = np.eye(4)
    T_c1_c2[:3, :3], T_c1_c2[:3, 3] = Rinv, tinv
    data = ",\n         ".join(", ".join(f"{v:.9f}" for v in row) for row in T_c1_c2)

    def cam(n, K, D):
        K, d = K * scale, D.ravel()
        return (f"Camera{n}.fx: {K[0, 0]:.6f}\nCamera{n}.fy: {K[1, 1]:.6f}\n"
                f"Camera{n}.cx: {K[0, 2]:.6f}\nCamera{n}.cy: {K[1, 2]:.6f}\n\n"
                f"Camera{n}.k1: {d[0]:.9f}\nCamera{n}.k2: {d[1]:.9f}\n"
                f"Camera{n}.p1: {d[2]:.9f}\nCamera{n}.p2: {d[3]:.9f}\n"
                f"Camera{n}.k3: {d[4]:.9f}\n")

    return f"""%YAML:1.0
# PS4 camera stereo settings, written by `ps4cam calibrate solve`.
# Stereo RMS reprojection error: {c["rms"]:.3f}px
File.version: "1.0"

Camera.type: "PinHole"

{cam(1, c["K1"], c["D1"])}
{cam(2, c["K2"], c["D2"])}
# Frames must be resized by {scale} before tracking (stereo_ps4eye does this).
Camera.width: {round(camera.EYE_WIDTH * scale)}
Camera.height: {round(camera.EYE_HEIGHT * scale)}

Camera.fps: {fps}
Camera.RGB: 0

Stereo.ThDepth: 40.0
Stereo.T_c1_c2: !!opencv-matrix
  rows: 4
  cols: 4
  dt: f
  data: [{data}]

# More features and lower FAST thresholds than ORB-SLAM3's defaults
# (1200, 20, 7): the PS4 camera is noisy and rooms are often dim.
ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 12
ORBextractor.minThFAST: 5

Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
Viewer.imageViewScale: 1.0
"""


def save(c, out_dir: Path, scale: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "stereo.npz", **c)
    (out_dir / "orbslam3.yaml").write_text(orbslam3_yaml(c, scale))
    print(f"wrote {out_dir / 'stereo.npz'} and {out_dir / 'orbslam3.yaml'}")
