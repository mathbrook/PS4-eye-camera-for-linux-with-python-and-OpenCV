"""Calibrate against synthetic chessboard views of a known stereo rig."""

import cv2
import numpy as np
import pytest

from ps4cam import calibrate, camera

BOARD = (9, 6)  # inner corners
SQUARE = 0.025  # metres
BASELINE = 0.08  # metres, right camera sits at +x of the left one
SIZE = (camera.EYE_WIDTH, camera.EYE_HEIGHT)
K = np.array([[900.0, 0, 630], [0, 900.0, 400], [0, 0, 1]])


def _board_image(px=40):
    cols, rows = BOARD[0] + 1, BOARD[1] + 1
    img = np.full(((rows + 2) * px, (cols + 2) * px), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[(r + 1) * px : (r + 2) * px, (c + 1) * px : (c + 2) * px] = 0
    return img, px


def _render(board_img, px, rvec, tvec, cam_x):
    """Render the board seen by a pinhole camera offset by cam_x along x."""
    R, _ = cv2.Rodrigues(rvec)
    t = tvec.reshape(3) - np.array([cam_x, 0, 0])
    # Board pixel (u, v) -> board plane metres, origin at the first inner corner.
    to_plane = np.array([[SQUARE / px, 0, -2 * SQUARE], [0, SQUARE / px, -2 * SQUARE], [0, 0, 1]])
    H = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ to_plane
    return cv2.warpPerspective(board_img, H, SIZE, borderValue=255)


@pytest.fixture
def pairs(tmp_path):
    board_img, px = _board_image()
    rng = np.random.default_rng(0)
    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()
    for i in range(15):
        rvec = rng.uniform(-0.35, 0.35, 3)
        tvec = np.array([rng.uniform(-0.12, 0.0), rng.uniform(-0.1, 0.0), rng.uniform(0.45, 0.7)])
        for side, x in (("left", 0.0), ("right", BASELINE)):
            cv2.imwrite(str(tmp_path / side / f"{i:03d}.png"), _render(board_img, px, rvec, tvec, x))
    return tmp_path


def test_solve_recovers_rig(pairs, tmp_path):
    c = calibrate.solve(pairs, BOARD, SQUARE)
    assert c["rms"] < 0.5
    np.testing.assert_allclose(c["K1"][0, 0], 900, rtol=0.02)
    np.testing.assert_allclose(c["T"].ravel(), [-BASELINE, 0, 0], atol=0.003)

    calibrate.save(c, tmp_path / "out", scale=0.5)
    fs = cv2.FileStorage(str(tmp_path / "out" / "orbslam3.yaml"), cv2.FILE_STORAGE_READ)
    T_c1_c2 = fs.getNode("Stereo.T_c1_c2").mat()
    assert fs.getNode("Camera.type").string() == "PinHole"
    assert int(fs.getNode("Camera.width").real()) == camera.EYE_WIDTH // 2
    np.testing.assert_allclose(fs.getNode("Camera1.fx").real(), 450, rtol=0.02)
    np.testing.assert_allclose(T_c1_c2[:3, 3], [BASELINE, 0, 0], atol=0.003)
    np.testing.assert_allclose(T_c1_c2[:3, :3], np.eye(3), atol=0.01)


def test_split_shapes_and_swap():
    frame = np.zeros((camera.FULL_HEIGHT, camera.FULL_WIDTH, 3), np.uint8)
    frame[:, 64 : 64 + camera.EYE_WIDTH] = 1  # first eye in the stream
    left, right = camera.split(frame)
    assert left.shape == right.shape == (camera.EYE_HEIGHT, camera.EYE_WIDTH, 3)
    assert right.min() == 1 and left.max() == 0
    left, right = camera.split(frame, swap=True)
    assert left.min() == 1
