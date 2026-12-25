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


def test_voxel_cloud_returns_only_new_points():
    c = slam.VoxelCloud()
    xyz = np.array([[0, 0, 1], [0.001, 0, 1], [0.5, 0, 1], [-0.5, -0.2, 2]], np.float32)
    rgb = np.zeros((4, 3), np.uint8)
    new, _ = c.add(xyz, rgb)
    assert len(new) == 3 and len(c) == 3  # two points shared a voxel
    new, _ = c.add(xyz + 0.002, rgb)  # same voxels again
    assert len(new) == 0 and len(c) == 3
    new, _ = c.add(np.array([[2, 2, 2]], np.float32), rgb[:1])
    assert len(new) == 1 and len(c) == 4


def _room_with_two_maps():
    room = slam.Room()
    rgb = np.zeros((1, 3), np.uint8)
    room.update_map(0, {1: np.eye(4), 2: _rt([0, 0, 0], [1, 0, 0])})
    room.add(1, np.array([[0, 0, 1]], np.float32), rgb)
    room.add(2, np.array([[0, 0, 1]], np.float32), rgb)
    # Tracking lost: ORB-SLAM3 starts map 1 in a fresh frame.
    room.update_map(1, {5: np.eye(4)})
    room.add(5, np.array([[0, 0, 2]], np.float32), rgb)
    return room


def test_new_map_keeps_earlier_maps():
    room = _room_with_two_maps()
    assert set(room.active_keyframes()) == {5}
    xyz0, _ = room.map_cloud(0)
    np.testing.assert_allclose(sorted(xyz0[:, 0]), [0, 1])  # map 0 kept, in its own frame
    xyz1, _ = room.map_cloud(1)
    np.testing.assert_allclose(xyz1, [[0, 0, 2]])
    # ORB-SLAM3 merges map 0 into the active map: its keyframes come back.
    room.update_map(1, {5: np.eye(4), 1: _rt([0, 0, 0], [0, 3, 0])})
    assert set(room.active_keyframes()) == {1, 5}


def test_save_maps_names_biggest_room(tmp_path):
    room = _room_with_two_maps()
    paths = slam.save_maps({m: room.map_cloud(m) for m in room.poses}, tmp_path, "x")
    assert [p.name for p in paths] == ["room-x.ply", "room-x-map1.ply"]


def test_export_rebuilds_rooms_from_recording(tmp_path):
    import rerun as rr

    room = _room_with_two_maps()
    rrd = tmp_path / "session.rrd"
    rec = rr.RecordingStream("test")
    rec.save(rrd)

    class R:  # the rerun module, bound to this recording
        def __getattr__(self, name):
            return getattr(rr, name)

        def log(self, *a, **k):
            rec.log(*a, **k)

        def set_time(self, *a, **k):
            rec.set_time(*a, **k)

    rec.set_time("time", duration=0.0)  # the live session's timeline
    v = slam.Viewer(R(), np.eye(3), (8, 4), blueprint=False)
    rgb = np.full((1, 3), 200, np.uint8)
    room0 = slam.Room()
    room0.update_map(0, {1: np.eye(4), 2: _rt([0, 0, 0], [1, 0, 0])})
    for kf in (1, 2):
        rec.set_time("time", duration=kf * 0.1)
        xyz, c = room0.add(kf, np.array([[0, 0, 1]], np.float32), rgb)
        v.new_points(room0, kf, room0.poses[0][kf], xyz, c)
    rec.set_time("time", duration=1.0)
    v.sync_map(room0, {"kfs": []}, np.zeros((0, 3), np.float32))
    # Map switch hides map 0 in the viewer; export must still find it.
    rec.set_time("time", duration=2.0)
    room0.update_map(1, {5: np.eye(4)})
    v.sync_map(room0, {"kfs": []}, np.zeros((0, 3), np.float32))
    rec.set_time("time", duration=3.0)
    xyz, c = room0.add(5, np.array([[0, 0, 2]], np.float32), rgb)
    v.new_points(room0, 5, np.eye(4), xyz, c)
    rec.flush()

    paths = slam.export(rrd, tmp_path / "out")
    assert [p.name for p in paths] == ["room-session.ply", "room-session-map1.ply"]
    body = paths[0].read_bytes().split(b"end_header\n", 1)[1]
    pts = np.frombuffer(body, dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    np.testing.assert_allclose(sorted(pts["p"][:, 0]), [0, 1], atol=1e-6)
    assert (pts["c"] == 200).all()
    assert room  # the pure-logic fixture still builds
