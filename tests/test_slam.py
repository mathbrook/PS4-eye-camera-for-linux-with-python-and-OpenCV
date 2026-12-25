"""ps4cam slam: message format and keyframe anchoring, without hardware."""

import json
import struct

import cv2
import numpy as np

from ps4cam import slam


def _pack(header, *parts):
    h = json.dumps(header).encode()
    return struct.pack("<I", len(h)) + h + b"".join(p.tobytes() for p in parts)


def _rt(rvec, t):
    T = np.eye(4)
    T[:3, :3], _ = cv2.Rodrigues(np.array(rvec, float))
    T[:3, 3] = t
    return T


def test_frame_parse_roundtrip():
    w, h = 8, 4
    left = np.arange(w * h * 3, dtype=np.uint8).reshape(h, w, 3)
    right = np.full((h, w), 7, np.uint8)
    kps = np.array([[1.5, 2.5], [3.0, 1.0]], np.float32)
    Twc = _rt([0.1, 0.2, 0.3], [1, 2, 3])
    msg = _pack({"t": 1.5, "state": slam.OK, "w": w, "h": h, "nkp": 2, "Twc": Twc.ravel().tolist()},
                left, right, kps)

    f = slam.Frame.parse(msg)
    assert f.header["state"] == slam.OK
    np.testing.assert_array_equal(f.left, left)
    np.testing.assert_array_equal(f.right, right)
    np.testing.assert_array_equal(f.keypoints, kps)
    np.testing.assert_allclose(slam.pose(f.header["Twc"]), Twc)


def test_points_anchored_to_keyframe_follow_its_pose():
    rng = np.random.default_rng(1)
    xyz_cam = rng.uniform([-1, -1, 0.5], [1, 1, 3], (50, 3)).astype(np.float32)
    T_w_kf = _rt([0.0, 0.3, 0.0], [0.5, 0, 0])
    T_w_c = _rt([0.05, 0.35, 0.0], [0.6, 0.02, 0.1])

    # What slam.run stores: camera points expressed in the keyframe frame.
    local = slam.transform(np.linalg.inv(T_w_kf) @ T_w_c, xyz_cam)
    np.testing.assert_allclose(slam.transform(T_w_kf, local), slam.transform(T_w_c, xyz_cam), atol=1e-5)

    # After ORB-SLAM3 corrects the keyframe, the points move rigidly with it.
    correction = _rt([0, 0, 0.1], [0.2, 0, 0])
    moved = slam.transform(correction @ T_w_kf, local)
    np.testing.assert_allclose(moved, slam.transform(correction @ T_w_c, xyz_cam), atol=1e-5)


def test_voxel_thin_and_cap():
    xyz = np.array([[0, 0, 0], [0.001, 0, 0], [0.5, 0, 0]], np.float32)
    rgb = np.zeros((3, 3), np.uint8)
    t_xyz, _ = slam.voxel_thin(xyz, rgb, voxel=0.01)
    assert len(t_xyz) == 2


def test_save_ply(tmp_path):
    xyz = np.array([[0, 0, 1], [1, 2, 3]], np.float32)
    rgb = np.array([[255, 0, 0], [0, 255, 0]], np.uint8)
    slam.save_ply(tmp_path / "a.ply", xyz, rgb)
    data = (tmp_path / "a.ply").read_bytes()
    assert b"element vertex 2" in data
    body = data[data.index(b"end_header\n") + len(b"end_header\n") :]
    assert len(body) == 2 * (12 + 3)


def test_status_text():
    f = slam.Frame({"state": slam.RECENTLY_LOST, "nkp": 0}, None, None, np.zeros((0, 2)))
    title, advice = slam.status_text(f, {"brightness": 20})
    assert title == "Lost" and any("dark" in a for a in advice)


def test_parsed_floats_are_aligned_whatever_the_header_length():
    # Rerun's Arrow import panics on float buffers that aren't 4-byte aligned.
    w, h = 4, 2
    for pad in range(4):
        header = {"t": 0, "state": slam.OK, "w": w, "h": h, "nkp": 1, "pad": "x" * pad}
        msg = _pack(header, np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8),
                    np.array([[1.0, 2.0]], np.float32))
        f = slam.Frame.parse(msg)
        assert f.keypoints.ctypes.data % 4 == 0
        _, raw = slam.unpack(_pack({"pad": "x" * pad}, np.ones((2, 3), np.float32)))
        assert slam.floats(raw, 3).ctypes.data % 4 == 0
