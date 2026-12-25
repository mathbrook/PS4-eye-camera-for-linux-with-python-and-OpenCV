"""Open the PS4 camera and split its side-by-side frame into a stereo pair."""

from pathlib import Path

import cv2

# Full sensor mode: both eyes side by side, plus padding and a header strip.
FULL_WIDTH, FULL_HEIGHT = 3448, 808
EYE_WIDTH, EYE_HEIGHT = 1264, 800

# Column ranges of each eye in the full frame. The first eye is the physical
# right camera; upstream's depth viewer only produces sane disparity this way.
_FIRST = slice(64, 64 + EYE_WIDTH)
_SECOND = slice(64 + EYE_WIDTH, 64 + 2 * EYE_WIDTH)


def find_device() -> int | None:
    """Return the lowest /dev/videoN index belonging to the PS4 camera (OV580)."""
    indices = []
    for node in Path("/sys/class/video4linux").glob("video*"):
        try:
            name = (node / "name").read_text()
        except OSError:
            continue
        if "OV580" in name:
            indices.append(int(node.name.removeprefix("video")))
    return min(indices) if indices else None


def open_camera(index: int | None = None) -> cv2.VideoCapture:
    if index is None:
        index = find_device()
        if index is None:
            raise SystemExit("PS4 camera not found. Did you run `ps4cam init`?")
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"could not open /dev/video{index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FULL_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FULL_HEIGHT)
    return cap


def split(frame, swap: bool = False):
    """Return (left, right) views of a full frame (no copy)."""
    left = frame[:EYE_HEIGHT, _SECOND]
    right = frame[:EYE_HEIGHT, _FIRST]
    return (right, left) if swap else (left, right)


def frames(cap: cv2.VideoCapture, swap: bool = False):
    """Yield (full_frame, left, right) until the stream ends."""
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        if frame.shape[1] != FULL_WIDTH:
            raise SystemExit(
                f"got {frame.shape[1]}x{frame.shape[0]} frames, expected "
                f"{FULL_WIDTH}x{FULL_HEIGHT}; is this the PS4 camera?"
            )
        yield (frame, *split(frame, swap))
