"""`ps4cam` command line."""

import argparse
import os
from pathlib import Path

# opencv-python's bundled Qt has no Wayland plugin; use XWayland quietly.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


def _board(text: str):
    cols, rows = text.lower().split("x")
    return int(cols), int(rows)


def main() -> None:
    p = argparse.ArgumentParser(prog="ps4cam", description="PS4 stereo camera tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="upload firmware (needs USB access to 05a9:0580)")

    cam = argparse.ArgumentParser(add_help=False)
    cam.add_argument("-d", "--device", type=int, help="/dev/videoN index (default: auto-detect)")
    cam.add_argument("--swap", action="store_true", help="swap left and right eyes")

    sub.add_parser("view", parents=[cam], help="show both eyes")

    dp = sub.add_parser("depth", parents=[cam], help="live disparity map")
    dp.add_argument("--calib", type=Path, help="stereo.npz from `calibrate solve` for metric depth")

    rp = sub.add_parser("record", parents=[cam], help="record a sequence for ORB-SLAM3 stereo_euroc")
    rp.add_argument("out", type=Path)
    rp.add_argument("--scale", type=float, default=0.5, help="must match the calibration (default 0.5)")

    sp = sub.add_parser("slam", help="live ORB-SLAM3 with a dense coloured room in Rerun")
    sp.add_argument("--calib", type=Path, default=Path("calib"),
                    help="folder with stereo.npz and orbslam3.yaml (default: calib)")
    sp.add_argument("--orbslam", type=Path, default=Path.home() / "dev" / "ORB_SLAM3",
                    help="ORB_SLAM3 checkout with stereo_ps4eye built")
    sp.add_argument("--out", type=Path, default=Path("recordings"),
                    help="where to save the trajectory, log and room scan")

    scp = sub.add_parser("scan", help="3D-scan an object into a coloured mesh (live, with ORB-SLAM3)")
    scp.add_argument("--calib", type=Path, default=Path("calib"))
    scp.add_argument("--orbslam", type=Path, default=Path.home() / "dev" / "ORB_SLAM3")
    scp.add_argument("--out", type=Path, default=Path("recordings"))
    scp.add_argument("--voxel-mm", type=float, default=2.0, help="mesh resolution (default 2 mm)")
    scp.add_argument("--max-depth", type=float, default=1.0,
                     help="ignore anything further than this, in metres (default 1.0)")

    ep = sub.add_parser("export", help="rebuild room .ply files from a saved Rerun session (.rrd)")
    ep.add_argument("rrd", type=Path)
    ep.add_argument("--out", type=Path, default=Path("recordings"))

    cp = sub.add_parser("calibrate", help="stereo calibration")
    csub = cp.add_subparsers(dest="step", required=True)
    board = argparse.ArgumentParser(add_help=False)
    board.add_argument("--board", type=_board, default=(9, 6),
                       help="inner corners, COLSxROWS (default 9x6)")
    cap = csub.add_parser("capture", parents=[cam, board], help="save chessboard pairs")
    cap.add_argument("pairs", type=Path, nargs="?", default=Path("calib/pairs"))
    auto = csub.add_parser("auto", parents=[cam],
                           help="guided capture against this laptop's screen, then solve")
    auto.add_argument("--screen-width-mm", type=float, default=None,
                      help="physical width of the screen's image area (default: Framework 13 2.8K)")
    auto.add_argument("--out", type=Path, default=Path("calib"))
    auto.add_argument("--scale", type=float, default=0.5,
                      help="image scale ORB-SLAM3 will track at (default 0.5)")
    sol = csub.add_parser("solve", parents=[board], help="solve and write ORB-SLAM3 settings")
    sol.add_argument("pairs", type=Path, nargs="?", default=Path("calib/pairs"))
    sol.add_argument("--square", type=float, required=True,
                     help="chessboard square size in metres, measured on the print")
    sol.add_argument("--out", type=Path, default=Path("calib"))
    sol.add_argument("--scale", type=float, default=0.5,
                     help="image scale ORB-SLAM3 will track at (default 0.5)")

    a = p.parse_args()

    # Import lazily so `ps4cam init` doesn't need OpenCV and vice versa.
    if a.cmd == "init":
        from .firmware import upload
        upload()
    elif a.cmd == "view":
        from .viewer import view
        view(a.device, a.swap)
    elif a.cmd == "depth":
        from .viewer import depth
        depth(a.device, a.swap, a.calib)
    elif a.cmd == "record":
        from .record import record
        record(a.out, a.device, a.swap, a.scale)
    elif a.cmd == "slam":
        from .slam import run
        run(a.calib, a.orbslam, a.out)
    elif a.cmd == "scan":
        from .scan import ScanConfig
        from .slam import run
        run(a.calib, a.orbslam, a.out, ScanConfig(voxel_m=a.voxel_mm / 1000, max_depth_m=a.max_depth))
    elif a.cmd == "export":
        from .slam import export
        for path in export(a.rrd, a.out):
            print(f"saved {path}")
    elif a.step == "auto":
        from .autocal import DEFAULT_SCREEN_WIDTH_MM, run
        run(a.out, a.device, a.swap, a.screen_width_mm or DEFAULT_SCREEN_WIDTH_MM, a.scale)
    elif a.step == "capture":
        from .calibrate import capture
        capture(a.pairs, a.board, a.device, a.swap)
    else:
        from .calibrate import save, solve
        save(solve(a.pairs, a.board, a.square), a.out, a.scale)


if __name__ == "__main__":
    main()
