"""Record a stereo sequence in the EuRoC layout ORB-SLAM3's stereo_euroc reads."""

import time
from pathlib import Path

import cv2

from . import camera


def record(out: Path, device, swap, scale: float) -> None:
    """Write out/mav0/cam{0,1}/data/<ns>.png and out/times.txt until q or Ctrl-C."""
    cam0 = out / "mav0" / "cam0" / "data"
    cam1 = out / "mav0" / "cam1" / "data"
    cam0.mkdir(parents=True, exist_ok=True)
    cam1.mkdir(parents=True, exist_ok=True)
    size = (round(camera.EYE_WIDTH * scale), round(camera.EYE_HEIGHT * scale))

    cap = camera.open_camera(device)
    n = 0
    print(f"recording to {out} (q in the window or Ctrl-C to stop)")
    try:
        with open(out / "times.txt", "a") as times:
            for _, left, right in camera.frames(cap, swap):
                ns = time.time_ns()
                left = cv2.resize(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
                right = cv2.resize(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(cam0 / f"{ns}.png"), left)
                cv2.imwrite(str(cam1 / f"{ns}.png"), right)
                times.write(f"{ns}\n")
                n += 1
                cv2.imshow("recording", left)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    cap.release()
    cv2.destroyAllWindows()
    print(f"saved {n} stereo pairs")
