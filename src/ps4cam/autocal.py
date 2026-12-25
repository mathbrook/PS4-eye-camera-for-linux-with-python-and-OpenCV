"""Guided, hands-free stereo calibration against this laptop's own screen.

Shows the chessboard fullscreen, tells you how to hold the camera for each
pose, and saves a pair whenever both eyes see the board, the camera is still
and the pose is one still needed. Then solves and shows the result.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import calibrate, camera

BOARD = (9, 6)  # inner corners
COLS, ROWS = BOARD[0] + 1, BOARD[1] + 1
WINDOW = "ps4cam calibration"

# Framework 13 2.8K panel (BOE NE135A1M-NY1): 2880 px at 0.099 mm pitch.
DEFAULT_SCREEN_WIDTH_MM = 285.12

PER_POSE = 2
STILL_FRAMES = 4  # consecutive frames the corners must stay put
STILL_PX = 1.0  # max corner movement between those frames, half-res pixels
MIN_MOVE_PX = 25  # a second shot of a pose must differ from the first


@dataclass
class Features:
    cx: float  # board centre, 0..1 across the left eye's image
    cy: float
    area: float  # fraction of the image the board covers
    yaw: float  # left edge length / right edge length; >1 means seen from the left
    pitch: float  # top edge length / bottom edge length; >1 means seen from above


def features(corners, size) -> Features:
    c = corners.reshape(BOARD[1], BOARD[0], 2)
    w, h = size
    hull = cv2.convexHull(corners.reshape(-1, 2).astype(np.float32))

    def length(pts):
        return float(np.linalg.norm(pts[-1] - pts[0]))

    # OpenCV may order the corners from either end of the board, so pick the
    # left/right and top/bottom edges by where they sit in the image.
    first_col, last_col = length(c[:, 0]), length(c[:, -1])
    first_row, last_row = length(c[0]), length(c[-1])
    if c[:, 0, 0].mean() > c[:, -1, 0].mean():
        first_col, last_col = last_col, first_col
    if c[0, :, 1].mean() > c[-1, :, 1].mean():
        first_row, last_row = last_row, first_row
    return Features(
        cx=float(c[..., 0].mean() / w),
        cy=float(c[..., 1].mean() / h),
        area=float(cv2.contourArea(hull) / (w * h)),
        yaw=first_col / last_col,
        pitch=first_row / last_row,
    )


INF = float("inf")


@dataclass
class Pose:
    name: str
    need: dict  # feature name -> (low, high)

    def ok(self, f: Features) -> bool:
        return all(lo <= getattr(f, k) <= hi for k, (lo, hi) in self.need.items())

    def fixes(self, f: Features) -> list[str]:
        """What to change, most important first, in words."""
        out = []
        for k, (lo, hi) in self.need.items():
            v = getattr(f, k)
            if v < lo:
                out.append(_say(k, "low", v, lo, hi))
            elif v > hi:
                out.append(_say(k, "high", v, lo, hi))
        return out

    def met(self, f: Features) -> tuple[int, int]:
        return sum(lo <= getattr(f, k) <= hi for k, (lo, hi) in self.need.items()), len(self.need)


def _range(lo, hi, fmt):
    if hi == INF:
        return f"over {fmt(lo)}"
    if lo <= 0:
        return f"under {fmt(hi)}"
    return f"{fmt(lo)}-{fmt(hi)}"


def _say(k, side, v, lo, hi):
    pct = lambda x: f"{x * 100:.0f}%"  # noqa: E731
    deg = lambda x: f"{abs(np.degrees(np.arccos(min(x, 1 / x)))):.0f} deg"  # noqa: E731
    if k == "area":
        what = "Move CLOSER" if side == "low" else "Move BACK"
        return f"{what}  (board fills {pct(v)} of view, need {_range(lo, hi, pct)})"
    if k == "cx":
        return "Turn the camera LEFT  (board should sit further right in view)" if side == "low" \
            else "Turn the camera RIGHT  (board should sit further left in view)"
    if k == "cy":
        return "Tilt the camera UP  (board should sit lower in view)" if side == "low" \
            else "Tilt the camera DOWN  (board should sit higher in view)"
    if k == "yaw":
        what = "Swing the camera to your LEFT, keep it aimed at the screen" if side == "low" \
            else "Swing the camera to your RIGHT, keep it aimed at the screen"
        return f"{what}  (now ~{deg(v)} off)"
    if k == "pitch":
        what = "Raise the camera and aim it DOWN at the screen" if side == "low" \
            else "Lower the camera and aim it UP at the screen"
        return f"{what}  (now ~{deg(v)} off)"
    return k


# Edge-length ratio 1.15 is roughly 30 degrees off-axis at these distances.
SQUARE_ON = {"yaw": (0.92, 1.08), "pitch": (0.92, 1.08)}
POSES = [
    Pose("Straight on, board in the middle, ~30 cm",
         {"area": (0.08, 0.4), "cx": (0.35, 0.65), "cy": (0.35, 0.65), **SQUARE_ON}),
    Pose("Close, ~20 cm, whole board in view", {"area": (0.35, INF)}),
    Pose("Far, ~55 cm or more", {"area": (0, 0.06)}),
    Pose("Board in the TOP-LEFT of the view", {"cx": (0, 0.38), "cy": (0, 0.38)}),
    Pose("Board in the TOP-RIGHT of the view", {"cx": (0.62, 1), "cy": (0, 0.38)}),
    Pose("Board in the BOTTOM-LEFT of the view", {"cx": (0, 0.38), "cy": (0.62, 1)}),
    Pose("Board in the BOTTOM-RIGHT of the view", {"cx": (0.62, 1), "cy": (0.62, 1)}),
    Pose("From your LEFT, ~30 deg, aimed at the screen", {"yaw": (1.15, INF)}),
    Pose("From your RIGHT, ~30 deg, aimed at the screen", {"yaw": (0, 1 / 1.15)}),
    Pose("From ABOVE, ~30 deg, aimed down at the screen", {"pitch": (1.15, INF)}),
    Pose("From BELOW, ~30 deg, aimed up at the screen", {"pitch": (0, 1 / 1.15)}),
]


class Screen:
    """The fullscreen window: banner, board and a small camera preview."""

    WHITE, GREY, GREEN, ORANGE, YELLOW = (255, 255, 255), (190, 190, 190), (120, 230, 120), (60, 160, 255), (0, 220, 255)

    def __init__(self, width_mm: float):
        # FREERATIO: otherwise Qt letterboxes the image and the reported size is
        # the image's, not the screen's, which skews the square size.
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO | cv2.WINDOW_GUI_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        # Let the window manager apply fullscreen before reading the size.
        for _ in range(20):
            cv2.imshow(WINDOW, np.full((10, 10, 3), 255, np.uint8))
            cv2.waitKey(25)
        _, _, self.w, self.h = cv2.getWindowImageRect(WINDOW)
        self.banner = int(self.h * 0.16)
        # Half a square of white margin is enough quiet zone for detection.
        self.sq = int(min(self.w / (COLS + 3), (self.h - self.banner) / (ROWS + 1)))
        self.square_m = self.sq * width_mm / self.w / 1000

        self.base = np.full((self.h, self.w, 3), 255, np.uint8)
        x0 = (self.w - self.sq * COLS) // 2
        y0 = self.banner + (self.h - self.banner - self.sq * ROWS) // 2
        for r in range(ROWS):
            for c in range(COLS):
                if (r + c) % 2 == 0:
                    self.base[y0 + r * self.sq : y0 + (r + 1) * self.sq,
                              x0 + c * self.sq : x0 + (c + 1) * self.sq] = 0
        self.base[: self.banner] = (40, 32, 24)
        self.preview_w = int((x0 - self.sq // 2) * 0.9)

    def show(self, title, lines, meter=None, preview=None, progress=None):
        """lines: [(text, colour)]; meter: fraction 0..1 of the pose achieved."""
        img = self.base.copy()
        s = self.banner / 150

        def put(text, x, y, scale, colour, thick=1):
            cv2.putText(img, text, (int(x), int(y * s)), cv2.FONT_HERSHEY_SIMPLEX,
                        scale * s, colour, max(1, int(thick * s)), cv2.LINE_AA)

        put(title, 20 * s, 34, 0.95, self.WHITE, 2)
        if progress is not None:
            text = f"{progress[0]}/{progress[1]} saved"
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, int(2 * s))
            put(text, self.w - tw - 20 * s, 34, 0.8, self.WHITE, 2)
        for i, (text, colour) in enumerate(lines[:3]):
            put(text, 20 * s, 66 + 26 * i, 0.62, colour, 1.5)
        if meter is not None:
            x0, x1, y0, y1 = int(20 * s), int(self.w * 0.5), int(132 * s), int(142 * s)
            cv2.rectangle(img, (x0, y0), (x1, y1), (90, 80, 70), -1)
            cv2.rectangle(img, (x0, y0), (x0 + int((x1 - x0) * meter), y1),
                          self.GREEN if meter >= 1 else self.ORANGE, -1)
        if preview is not None and self.preview_w > 40:
            ph = int(preview.shape[0] * self.preview_w / preview.shape[1])
            small = cv2.resize(preview, (self.preview_w, ph), interpolation=cv2.INTER_AREA)
            y, x = self.h - ph - 10, self.w - self.preview_w - 10
            img[y : y + ph, x : x + self.preview_w] = small
        cv2.imshow(WINDOW, img)
        return cv2.waitKey(1) & 0xFF


def _draw_target(img, pose: Pose, f: Features | None):
    """Yellow box where the board centre should be; dot where it is now."""
    h, w = img.shape[:2]
    cx = pose.need.get("cx", (0, 1))
    cy = pose.need.get("cy", (0, 1))
    if "cx" in pose.need or "cy" in pose.need:
        p0 = (int(max(cx[0], 0) * w), int(max(cy[0], 0) * h))
        p1 = (int(min(cx[1], 1) * w) - 1, int(min(cy[1], 1) * h) - 1)
        cv2.rectangle(img, p0, p1, Screen.YELLOW, 3)
    if f is not None:
        colour = Screen.GREEN if pose.ok(f) else (0, 0, 255)
        cv2.circle(img, (int(f.cx * w), int(f.cy * h)), 10, colour, -1)


def run(out_dir: Path, device, swap, width_mm: float, scale: float) -> None:
    pairs = out_dir / "pairs"
    if pairs.exists() and any(pairs.rglob("*.png")):
        raise SystemExit(f"{pairs} already has captures; move it aside first")
    (pairs / "left").mkdir(parents=True, exist_ok=True)
    (pairs / "right").mkdir(parents=True, exist_ok=True)

    screen = Screen(width_mm)
    print(f"board square: {screen.square_m * 1000:.2f} mm ({screen.sq} px of {screen.w})", flush=True)
    cap = camera.open_camera(device)
    size = (camera.EYE_WIDTH // 2, camera.EYE_HEIGHT // 2)

    counts = [0] * len(POSES)
    last_saved: list = [None] * len(POSES)
    history = []
    n = 0
    total = PER_POSE * len(POSES)

    for _, left, right in camera.frames(cap, swap):
        todo = [i for i, c in enumerate(counts) if c < PER_POSE]
        if not todo:
            break
        pose = POSES[todo[0]]

        sl, sr = cv2.pyrDown(left), cv2.pyrDown(right)
        cl = calibrate._corners(cv2.cvtColor(sl, cv2.COLOR_BGR2GRAY), BOARD)
        cr = calibrate._corners(cv2.cvtColor(sr, cv2.COLOR_BGR2GRAY), BOARD)
        for img, c in ((sl, cl), (sr, cr)):
            if c is not None:
                cv2.drawChessboardCorners(img, BOARD, c, True)
        f = features(cl, size) if cl is not None else None
        _draw_target(sl, pose, f)
        preview = np.vstack([sl, sr])

        meter = None
        if cl is None or cr is None:
            history.clear()
            missing = "either eye" if cl is None and cr is None else ("the left eye" if cl is None else "the right eye")
            lines = [(f"Point the camera at the screen: {missing} can't see the whole board", Screen.ORANGE)]
        else:
            history = (history + [cl.reshape(-1, 2)])[-STILL_FRAMES:]
            still = len(history) == STILL_FRAMES and all(
                np.abs(a - b).max() < STILL_PX for a, b in zip(history, history[1:]))
            met, need = pose.met(f)
            meter = met / need
            # Count the shot towards whichever needed pose it satisfies, so
            # going the "wrong" way still makes progress.
            match = next((i for i in todo if POSES[i].ok(f)), None)
            if match is None:
                lines = [(t, Screen.ORANGE) for t in pose.fixes(f)]
            elif not still:
                lines = [("That's it! Hold still...", Screen.GREEN)]
            elif last_saved[match] is not None and np.abs(cl.reshape(-1, 2) - last_saved[match]).mean() < MIN_MOVE_PX:
                lines = [("Got that one. Shift a little for a second shot.", Screen.GREEN)]
            else:
                name = f"{n:03d}.png"
                cv2.imwrite(str(pairs / "left" / name), left)
                cv2.imwrite(str(pairs / "right" / name), right)
                counts[match] += 1
                last_saved[match] = cl.reshape(-1, 2)
                history.clear()
                n += 1
                lines = [("Saved!", Screen.GREEN)]
        lines.append(("s: skip this pose    q: finish", Screen.GREY))

        key = screen.show(pose.name, lines, meter, preview, (sum(counts), total))
        if key in (ord("q"), 27):
            break
        if key == ord("s"):  # skip a pose that won't work in this room
            counts[todo[0]] = PER_POSE
    cap.release()

    if n < 10:
        cv2.destroyAllWindows()
        raise SystemExit(f"stopped with {n} pairs; need at least 10 to solve")

    screen.show("Solving...", [(f"{n} pairs", Screen.GREY)])
    cv2.waitKey(50)
    c = calibrate.solve(pairs, BOARD, screen.square_m)
    calibrate.save(c, out_dir, scale)
    baseline = np.linalg.norm(c["T"]) * 1000
    good = c["rms"] < 0.5
    screen.show(f"Done: error {c['rms']:.2f} px, baseline {baseline:.1f} mm",
                [("Good calibration." if good else "Error is high: try again with less glare.",
                  Screen.GREEN if good else Screen.ORANGE),
                 ("Press any key to close", Screen.GREY)])
    cv2.waitKey(0)
    cv2.destroyAllWindows()
