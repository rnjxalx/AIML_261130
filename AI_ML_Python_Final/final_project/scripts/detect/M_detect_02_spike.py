###--------------------M02--------------------###
##주변 프레임과 동떨어진 관절 위치인 순간 튐을 찾아 확대 그래프로 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_02_spike.py
# 결과물: HandIn/results/detect/M02_spike.png

import os
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 카테고리 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SCRIPTS_DIR)
# 어느 폴더에서 실행해도 utils 와 수업 파일과 공통 도구를 찾도록 세 경로를 모두 넣는다
for path in (ROOT, SCRIPTS_DIR, os.path.join(SCRIPTS_DIR, "common")):
    if path not in sys.path:
        sys.path.insert(0, path)
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, local_outliers, JOINT_NAMES

OUT_DIR = os.path.join(RESULTS_DIR, "detect")
# 사람 관절이 주변 프레임보다 15cm 이상 혼자 떨어져 있을 수는 없다고 보고 기준으로 정했다
THRESHOLD = 0.15
WINDOW = 5

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def rolling_median(values, window):
    """한 관절 좌표의 이동 중앙값을 계산해 튐이 없을 때의 기대 위치로 사용한다"""
    half = window // 2
    result = np.full(len(values), np.nan)
    for t in range(len(values)):
        start = max(0, t - half)
        end = min(len(values), t + half + 1)
        result[t] = np.nanmedian(values[start:end])
    return result


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    outlier, deviation = local_outliers(motion, WINDOW, THRESHOLD)
    spike_frames = np.where(outlier.any(axis=1))[0]

    # 몸통 관절 중 튐이 가장 많은 관절을 골라야 대표 예시가 분명하게 보인다
    body_joints = [13, 14, 15, 16, 25, 26, 27, 28]
    counts = outlier[:, body_joints].sum(axis=0)
    joint = body_joints[int(np.argmax(counts))]

    # 그 관절에서 가장 크게 튄 프레임을 중심으로 1초 구간을 확대한다
    worst = int(np.nanargmax(deviation[:, joint]))
    start = max(0, worst - 30)
    end = min(VALID_FRAMES, worst + 30)
    frames = np.arange(start, end)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7))

    # 1) 실제 좌표와 이동 중앙값을 겹쳐 그리면 혼자 튀어나간 점이 바로 보인다
    for axis, name, color in [(0, "x", "#2563a6"), (1, "y", "#16a34a"), (2, "z", "#e8710a")]:
        values = motion[:, joint, axis]
        median = rolling_median(values, WINDOW)
        axes[0].plot(frames, values[start:end], color=color, lw=1.5, marker="o", ms=3, label=f"{name} raw")
        axes[0].plot(frames, median[start:end], color=color, lw=1, ls="--", alpha=0.7, label=f"{name} 5-frame median")
    joint_spikes = frames[outlier[start:end, joint]]
    for frame in joint_spikes:
        axes[0].axvline(frame, color="#d62728", alpha=0.25, lw=4)
    axes[0].set_xlabel("frame")
    axes[0].set_ylabel("position (m)")
    axes[0].set_title(f"{JOINT_NAMES[joint]} around frame {worst}: red bands = spike (> {THRESHOLD} m from local median)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)

    # 2) 전체 영상에서 관절별 최대 이탈 거리를 그려 튐이 어디에 몰려 있는지 확인한다
    times = np.arange(VALID_FRAMES) / FPS
    max_dev = np.nanmax(deviation, axis=1)
    axes[1].plot(times, max_dev, color="#6b7280", lw=0.8)
    axes[1].scatter(spike_frames / FPS, max_dev[spike_frames], color="#d62728", s=8, zorder=3)
    axes[1].axhline(THRESHOLD, color="#d62728", ls="--", lw=1)
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("max deviation (m)")
    axes[1].set_title(f"Whole video: {len(spike_frames)} spike frames")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M02_spike.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"example joint: {JOINT_NAMES[joint]}, worst frame: {worst}, deviation {deviation[worst, joint]:.2f} m")
    print(f"spike frames: {len(spike_frames)}")
    # 보고서 표의 최대 이탈 거리는 예시 관절이 아니라 모든 관절 중 가장 크게 튄 값이라 따로 출력한다
    overall = int(np.nanargmax(max_dev))
    print(f"worst spike over all joints: frame {overall}, deviation {max_dev[overall]:.2f} m")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
