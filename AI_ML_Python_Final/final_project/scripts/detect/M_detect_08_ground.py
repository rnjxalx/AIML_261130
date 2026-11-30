###--------------------M08--------------------###
##골반 중심 좌표계 때문에 발이 지면 아래에 있는 문제를 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_08_ground.py
# 결과물: HandIn/results/detect/M08_ground.png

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
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, POSE_CONNECTIONS, FOOT_JOINTS

OUT_DIR = os.path.join(RESULTS_DIR, "detect")
EXAMPLE_FRAME = 150

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    # 발 관절 여섯 개 중 가장 낮은 높이를 그 프레임의 발바닥 높이로 본다
    lowest_foot = np.nanmin(motion[:, FOOT_JOINTS, 1], axis=1)
    hip_y = (motion[:, 23, 1] + motion[:, 24, 1]) / 2
    valid = np.isfinite(lowest_foot)
    below_ratio = np.mean(lowest_foot[valid] < -0.01) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 2]})

    # 1) 바닥 격자인 y=0과 함께 스켈레톤을 그리면 몸의 절반이 바닥 아래에 박혀 있다
    pose = motion[EXAMPLE_FRAME]
    for a, b in POSE_CONNECTIONS:
        axes[0].plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color="#2563a6", lw=2.5)
    axes[0].axhspan(-1.2, 0, color="#8b5a2b", alpha=0.15)
    axes[0].axhline(0, color="#8b5a2b", lw=2, label="ground y = 0 (Unity / Viser grid)")
    axes[0].scatter(pose[23:25, 0], pose[23:25, 1], color="#d62728", s=40, zorder=3, label="hips = origin (0, 0, 0)")
    axes[0].set_xlim(-0.9, 0.9)
    axes[0].set_ylim(-1.1, 0.8)
    axes[0].set_aspect("equal")
    axes[0].set_title(f"frame {EXAMPLE_FRAME}: legs sink below the ground")
    axes[0].legend(loc="upper left", fontsize=8)

    # 2) 발과 골반 높이를 전체 시간으로 그리면 골반은 0에 고정되고 발은 항상 음수이다
    times = np.arange(VALID_FRAMES) / FPS
    # 골반 선이 지면 선에 가려지지 않도록 지면을 먼저 그리고 골반을 위에 덧그린다
    axes[1].axhline(0, color="#8b5a2b", lw=4, alpha=0.4, label="ground y = 0")
    axes[1].plot(times, hip_y, color="#d62728", lw=1.5, label="hip height (always ~0)")
    axes[1].plot(times, lowest_foot, color="#2563a6", lw=1, label="lowest foot height")
    axes[1].set_xlabel("time (s)")
    axes[1].set_ylabel("height y (m)")
    axes[1].set_title(f"Hip is fixed at 0 and feet stay below ground in {below_ratio:.1f}% of frames")
    axes[1].legend(loc="lower right", fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M08_ground.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"hip height range: {np.nanmin(hip_y):.3f} to {np.nanmax(hip_y):.3f} m")
    print(f"lowest foot mean: {np.nanmean(lowest_foot):.3f} m, below ground {below_ratio:.1f} %")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
