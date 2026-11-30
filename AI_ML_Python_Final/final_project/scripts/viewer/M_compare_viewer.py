import argparse
import os
import sys
import time

import numpy as np

# viewer 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "data", "processed")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_sequences(raw_path, target_path, npz_path):
    """Match the professor's grouped NPY order to original video frame IDs."""
    raw = np.load(raw_path, allow_pickle=False)
    target = np.load(target_path, allow_pickle=False)
    if raw.ndim != 3 or raw.shape[1:] != (33, 3) or len(raw) == 0:
        raise ValueError(f"raw must be nonempty (T,33,3); got {raw.shape}")
    if target.shape != raw.shape:
        raise ValueError(f"raw/target shapes differ: {raw.shape}, {target.shape}")
    with np.load(npz_path, allow_pickle=False) as saved:
        rows = np.asarray(saved["data"], dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) == 0:
        raise ValueError("The original NPZ data must be a nonempty (N,6) array.")
    ids = rows[:, :2]
    if not np.isfinite(ids).all() or (ids < 0).any() or (ids != np.floor(ids)).any():
        raise ValueError("NPZ frame/landmark IDs must be finite nonnegative integers.")
    frame_ids = np.unique(rows[:, 0]).astype(np.int64)
    ordered = []
    for frame in frame_ids:
        group = rows[rows[:, 0] == frame]
        group = group[np.argsort(group[:, 1])]
        if len(group) != 33 or not np.array_equal(group[:, 1], np.arange(33)):
            raise ValueError(f"Frame {frame} does not contain exactly landmarks 0..32.")
        ordered.append(group[:, 2:5])
    reconstructed = np.stack(ordered)
    if reconstructed.shape != raw.shape or not np.allclose(
        reconstructed, raw, atol=1e-6, rtol=1e-6, equal_nan=True
    ):
        raise ValueError(
            "NPZ does not match raw.npy. Select the original NPZ used to create raw; "
            "do not match frames by sequence index alone."
        )
    return raw, target, frame_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Original MP4 path")
    parser.add_argument("--npz", required=True, help="Original p1 NPZ path")
    parser.add_argument("--raw", default=os.path.join(OUT_DIR, "test_raw.npy"))
    parser.add_argument("--target", default=os.path.join(OUT_DIR, "test_target.npy"))
    parser.add_argument("--fps", type=float, help="Override nominal FPS if verified")
    parser.add_argument("--check", action="store_true", help="Validate inputs only")
    args = parser.parse_args()
    for path in (args.video, args.npz, args.raw, args.target):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found (must not be a folder): {path}")
    raw, target, frame_ids = load_sequences(args.raw, args.target, args.npz)

    import cv2

    cap = cv2.VideoCapture(args.video)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV could not open video: {args.video}")
        fps = args.fps if args.fps is not None else cap.get(cv2.CAP_PROP_FPS)
        count_value = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS. Check the video or use a verified --fps.")
        if not np.isfinite(count_value) or count_value < 2:
            raise ValueError("Could not determine a usable video frame count.")
        total_frames = int(count_value)
        if frame_ids[-1] >= total_frames:
            raise ValueError("NPZ frame IDs exceed this video's length. Check the MP4.")
        print(f"Video: {total_frames} frames, nominal FPS={fps:g}")
        print(f"Motion: {len(raw)} frames; no extracted pose on {total_frames-len(raw)} frames")
        print("Raw/target arrays match the supplied original NPZ.")
        if args.check:
            return

        from utils.viser_test import PoseViser

        vis = PoseViser(fps=fps)
        vis._init_dual_handles(offset=1.5)
        # Hide the unused single-skeleton handles created by the original class.
        vis.pose_points.visible = False
        vis.pose_lines.visible = False
        skeleton_handles = (vis.raw_points, vis.raw_lines, vis.refined_points, vis.refined_lines)
        gui = vis.server.gui
        gui.configure_theme(control_width="large")
        gui.add_markdown("**Original video / RAW (left) / TARGET (right)**")
        image = gui.add_image(np.zeros((2, 2, 3), dtype=np.uint8), label="Original video")
        slider = gui.add_slider("Video frame", min=0, max=total_frames-1, step=1, initial_value=0)
        play = gui.add_checkbox("Play", initial_value=False)
        speed = gui.add_slider("Playback speed", min=0.25, max=2.0, step=0.25, initial_value=1.0)
        previous = gui.add_button("Previous frame")
        following = gui.add_button("Next frame")
        status = gui.add_text("Frame / Time / Pose", initial_value="", disabled=True)

        @previous.on_click
        def on_previous(_):
            play.value = False
            slider.value = max(0, int(slider.value)-1)

        @following.on_click
        def on_following(_):
            play.value = False
            slider.value = min(total_frames-1, int(slider.value)+1)

        frame_to_row = {int(frame): i for i, frame in enumerate(frame_ids)}
        rendered = -1
        last_read = -1
        expected = 0
        last_controls = (False, 1.0)
        anchor_frame, anchor_time = 0, time.perf_counter()
        print("Open the Viser URL printed above. Initially paused; stop with Ctrl+C.")
        while True:
            now = time.perf_counter()
            frame = int(slider.value)
            controls = (bool(play.value), float(speed.value))
            if frame != expected or controls != last_controls:
                anchor_frame, anchor_time = frame, now
            if controls[0]:
                frame = min(total_frames-1, anchor_frame + int((now-anchor_time)*fps*controls[1]))
                if int(slider.value) != frame:
                    slider.value = frame
                if frame == total_frames-1:
                    play.value = False
            expected = frame
            last_controls = (bool(play.value), float(speed.value))
            if frame != rendered:
                if frame != last_read+1:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                        raise RuntimeError(f"Video seek failed at frame {frame}.")
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f"Video decode failed at frame {frame}.")
                last_read = frame
                if bgr.shape[1] > 640:
                    h = max(1, round(bgr.shape[0]*640/bgr.shape[1]))
                    bgr = cv2.resize(bgr, (640, h))
                image.image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                row = frame_to_row.get(frame)
                visible = bool(row is not None and np.isfinite(raw[row]).all() and np.isfinite(target[row]).all())
                for handle in skeleton_handles:
                    handle.visible = visible
                if visible:
                    vis._update_dual_frame(raw[row], target[row])
                pose_status = f"row {row}" if visible else "missing/invalid: skeletons hidden"
                status.value = f"frame {frame} | ~{frame/fps:.3f}s (FPS-based) | {pose_status}"
                rendered = frame
            time.sleep(0.005)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        cap.release()


if __name__ == "__main__":
    main()
