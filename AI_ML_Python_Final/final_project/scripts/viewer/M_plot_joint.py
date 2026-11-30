"""Save in final_project/scripts/viewer/. Does not change the original data or code.

Example (replace the input paths with your actual matching files):
  cd scripts/viewer
  python M_plot_joint.py --video ../../data/raw_videos/blackpink_dance_60fps.mp4 --npz ../../data/raw_keypoints/blackpink_dance_kp_60fps.npz --joint 27

Raw/target default to data/processed/test_raw.npy and test_target.npy.
Time is original frame_id / nominal FPS, appropriate for CFR inspection.
For VFR or edited/resampled videos, use actual frame timestamps instead.
No filtering, interpolation, or automatic error classification is performed.
"""

import argparse
import os
import sys

import numpy as np

# viewer 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "data", "processed")
# 그림 저장 위치를 공통 도구 한 곳에서만 정하도록 common 폴더를 경로에 넣고 RESULTS_DIR 을 가져온다
COMMON_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
if COMMON_DIR not in sys.path:
    sys.path.insert(0, COMMON_DIR)
from M_motion_tools import RESULTS_DIR
JOINT_NAMES = {15: "Left wrist", 16: "Right wrist", 27: "Left ankle", 28: "Right ankle"}


def load_joint_series(raw_path, target_path, npz_path, joint, total_frames):
    """Reconstruct the original timeline, preserving missing frames as NaN."""
    if not 0 <= joint < 33:
        raise ValueError("Joint ID must be between 0 and 32.")
    raw = np.load(raw_path, allow_pickle=False)
    target = np.load(target_path, allow_pickle=False)
    if raw.ndim != 3 or raw.shape[1:] != (33, 3) or len(raw) == 0:
        raise ValueError(f"Expected nonempty raw (T,33,3), got {raw.shape}.")
    if target.shape != raw.shape:
        raise ValueError("raw and target shapes differ.")
    with np.load(npz_path, allow_pickle=False) as saved:
        rows = np.asarray(saved["data"], dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) == 0:
        raise ValueError("Original NPZ data must have nonempty shape (N,6).")
    ids = rows[:, :2]
    if not np.isfinite(ids).all() or (ids < 0).any() or (ids != np.floor(ids)).any():
        raise ValueError("Frame/landmark IDs must be nonnegative integers.")
    frames = np.unique(rows[:, 0]).astype(np.int64)
    reconstructed, visibility = [], []
    for frame in frames:
        group = rows[rows[:, 0] == frame]
        group = group[np.argsort(group[:, 1])]
        if len(group) != 33 or not np.array_equal(group[:, 1], np.arange(33)):
            raise ValueError(f"Frame {frame} must contain landmarks 0..32 exactly once.")
        reconstructed.append(group[:, 2:5])
        visibility.append(group[joint, 5])
    reconstructed = np.stack(reconstructed)
    if reconstructed.shape != raw.shape or not np.allclose(
        reconstructed, raw, atol=1e-6, rtol=1e-6, equal_nan=True
    ):
        raise ValueError("NPZ does not match raw.npy. Choose the original matching NPZ.")
    if total_frames <= 0 or frames[-1] >= total_frames:
        raise ValueError("NPZ frame IDs exceed the video length. Check the input video.")
    raw_full = np.full((total_frames, 3), np.nan)
    target_full = np.full((total_frames, 3), np.nan)
    visibility_full = np.full(total_frames, np.nan)
    raw_full[frames] = raw[:, joint, :]
    target_full[frames] = target[:, joint, :]
    visibility_full[frames] = visibility
    raw_full[~np.isfinite(raw_full)] = np.nan
    target_full[~np.isfinite(target_full)] = np.nan
    return raw_full, target_full, visibility_full, frames


def make_figure(raw, target, fps, joint):
    import matplotlib.pyplot as plt

    times = np.arange(len(raw)) / fps
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for axis, name in enumerate(("x", "y", "z")):
        axes[axis].plot(times, raw[:, axis], color="#2563a6", label="RAW", linewidth=1.5)
        axes[axis].plot(times, target[:, axis], color="#c45819", label="TARGET", linestyle="--", linewidth=1.3)
        axes[axis].set_ylabel(f"{name} (m, estimated)")
        axes[axis].grid(alpha=0.25)
        axes[axis].legend(loc="upper right")
    axes[-1].set_xlabel("Original video time (s, frame / nominal FPS)")
    label = JOINT_NAMES.get(joint, "Landmark")
    fig.suptitle(f"{label} — joint {joint}: RAW vs TARGET")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig, axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--raw", default=os.path.join(OUT_DIR, "test_raw.npy"))
    parser.add_argument("--target", default=os.path.join(OUT_DIR, "test_target.npy"))
    parser.add_argument("--joint", type=int, choices=range(33), default=27)
    parser.add_argument("--fps", type=float, help="Use only if the actual nominal FPS is verified")
    parser.add_argument("--start", type=float, help="Zoom start time in seconds")
    parser.add_argument("--end", type=float, help="Zoom end time in seconds")
    parser.add_argument("--output", help="PNG path; a matching CSV will also be saved")
    parser.add_argument("--no-show", action="store_true", help="Save files without opening a window")
    args = parser.parse_args()
    for path in (args.video, args.npz, args.raw, args.target):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"File not found (not a folder): {path}")

    import cv2

    cap = cv2.VideoCapture(args.video)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {args.video}")
        fps = args.fps if args.fps is not None else cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0 or not np.isfinite(count) or count < 1:
        raise ValueError("Could not determine video FPS/frame count.")
    count = int(count)
    raw, target, visibility, frames = load_joint_series(
        args.raw, args.target, args.npz, args.joint, count
    )
    import matplotlib.pyplot as plt

    fig, axes = make_figure(raw, target, fps, args.joint)
    start = 0.0 if args.start is None else args.start
    end = count / fps if args.end is None else args.end
    if not np.isfinite(start) or not np.isfinite(end) or not 0 <= start < end <= count / fps:
        raise ValueError(f"Choose 0 <= start < end <= {count / fps:.6f} seconds.")
    axes[-1].set_xlim(start, end)
    output = args.output or os.path.join(RESULTS_DIR, "joint_plots", f"joint_{args.joint}_xyz.png")
    if not output.lower().endswith(".png"):
        raise ValueError("--output must end with .png")
    output = os.path.abspath(output)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, dpi=180)
    times = np.arange(count) / fps
    csv_path = os.path.splitext(output)[0] + ".csv"
    np.savetxt(
        csv_path,
        np.column_stack((np.arange(count), times, raw, target, visibility)),
        delimiter=",", fmt="%.10g", comments="",
        header="frame,time_sec,raw_x,raw_y,raw_z,target_x,target_y,target_z,visibility",
    )
    print(f"FPS={fps:g}, video frames={count}, extracted pose frames={len(frames)}")
    print(f"Missing pose frames={count-len(frames)}; these remain NaN (line breaks).")
    print(f"Saved PNG: {output}\nSaved CSV: {csv_path}")
    print("x/z should overlap for the provided height-only correction.")
    if not args.no_show:
        cursor_lines = [ax.axvline(start, color="#555555", alpha=0.6) for ax in axes]

        def on_click(event):
            if event.inaxes not in axes or event.xdata is None:
                return
            frame = int(np.clip(round(event.xdata * fps), 0, count-1))
            for line in cursor_lines:
                line.set_xdata([times[frame], times[frame]])
            print(f"Selected: frame={frame}, time~{times[frame]:.3f}s, "
                  f"visibility={visibility[frame]:.3f}, RAW={raw[frame]}, TARGET={target[frame]}")
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect("button_press_event", on_click)
        print("Click a curve to print its original video frame/time; inspect that frame in Viser.")
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
