"""Live viewers: raw stereo pair and a disparity/depth map."""

import time
from pathlib import Path

import cv2
import numpy as np

from . import camera


def view(device, swap) -> None:
    cap = camera.open_camera(device)
    for _, left, right in camera.frames(cap, swap):
        cv2.imshow("left | right", np.hstack([cv2.pyrDown(left), cv2.pyrDown(right)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def _rectifier(calib: Path, size):
    """Return (rectify(left, right) -> (left, right), Q) for half-size images."""
    c = np.load(calib)
    s = np.diag([0.5, 0.5, 1.0])
    K1, K2 = s @ c["K1"], s @ c["K2"]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        K1, c["D1"], K2, c["D2"], size, c["R"], c["T"], alpha=0
    )
    maps = [
        cv2.initUndistortRectifyMap(K, D, R, P, size, cv2.CV_16SC2)
        for K, D, R, P in ((K1, c["D1"], R1, P1), (K2, c["D2"], R2, P2))
    ]

    def rectify(left, right):
        return (cv2.remap(left, *maps[0], cv2.INTER_LINEAR),
                cv2.remap(right, *maps[1], cv2.INTER_LINEAR))

    return rectify, Q


def depth(device, swap, calib: Path | None) -> None:
    """Show a colour disparity map. With a calibration, also metric distance."""
    size = (camera.EYE_WIDTH // 2, camera.EYE_HEIGHT // 2)
    rectify, Q = _rectifier(calib, size) if calib else (None, None)

    min_disp, num_disp, block = 0, 64, 5  # num_disp must be divisible by 16
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=block,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        disp12MaxDiff=1, P1=8 * block**2, P2=32 * block**2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    cap = camera.open_camera(device)
    for _, left, right in camera.frames(cap, swap):
        start = time.perf_counter()
        gl = cv2.pyrDown(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
        gr = cv2.pyrDown(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))
        if rectify:
            gl, gr = rectify(gl, gr)

        disp = stereo.compute(gl, gr).astype(np.float32) / 16
        norm = np.clip((disp - min_disp) / num_disp * 255, 0, 255).astype(np.uint8)
        out = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        out[disp <= min_disp] = 0

        lines = [f"FPS: {1 / (time.perf_counter() - start):.0f}"]
        if Q is not None:
            # Median depth over a small patch in the middle of the image.
            h, w = disp.shape
            patch = disp[h // 2 - 10 : h // 2 + 10, w // 2 - 10 : w // 2 + 10]
            valid = patch[patch > min_disp]
            if valid.size:
                z = Q[2, 3] / (Q[3, 2] * np.median(valid))
                lines.append(f"centre: {abs(z):.2f} m")
            cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
        for i, text in enumerate(lines):
            cv2.putText(out, text, (8, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("depth", np.hstack([cv2.cvtColor(gl, cv2.COLOR_GRAY2BGR), out]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
