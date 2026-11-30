###--------------------M03--------------------###
##몸통 방향이 순간적으로 뒤집히는 좌우 관절 뒤바뀜을 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_03_lr_swap.py
# 결과물: HandIn/results/detect/M03_lr_swap.png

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
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, torso_yaw, yaw_jumps, POSE_CONNECTIONS, LEFT_JOINTS

OUT_DIR = os.path.join(RESULTS_DIR, "detect")
# 사람이 1/30초 만에 60도 이상 몸을 돌릴 수는 없으므로 이 값을 넘으면 좌우 뒤바뀜으로 본다
THRESHOLD = 60.0
# 상체가 짧게 뒤집혔다 돌아오는 대표 장면이다
EXAMPLE_FRAMES = [505, 506, 511]

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def draw_skeleton(ax, pose):
    """왼쪽 팔다리는 파란색 오른쪽은 주황색으로 그려 좌우가 바뀌면 색이 뒤집혀 보이게 한다"""
    for a, b in POSE_CONNECTIONS:
        if a in LEFT_JOINTS and b in LEFT_JOINTS:
            color = "#2563a6"
        elif a not in LEFT_JOINTS and b not in LEFT_JOINTS and (a, b) not in [(11, 12), (23, 24)]:
            color = "#e8710a"
        else:
            color = "#9ca3af"
        ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color=color, lw=2.5)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    # 정면이 180도 근처라서 0에서 360도 범위로 바꿔야 정상 구간이 끊기지 않고 보인다
    yaw = np.mod(torso_yaw(motion), 360)
    jumps = yaw_jumps(motion, THRESHOLD)

    fig = plt.figure(figsize=(13, 7))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.4])

    # 1) 전체 영상의 몸통 방향과 순간 반전 지점을 표시한다
    top = fig.add_subplot(grid[0, :])
    times = np.arange(VALID_FRAMES) / FPS
    top.plot(times, yaw, color="#6b7280", lw=0.9)
    top.scatter(jumps / FPS, yaw[jumps], color="#d62728", s=14, zorder=3, label=f"jump > {THRESHOLD:g} deg in 1 frame")
    top.axvspan(EXAMPLE_FRAMES[0] / FPS, EXAMPLE_FRAMES[-1] / FPS, color="#fde68a", alpha=0.8, label="example below")
    top.set_xlabel("time (s)")
    top.set_ylabel("torso yaw (deg)")
    top.set_title(f"Torso direction from shoulder line: {len(jumps)} sudden flips")
    top.legend(loc="lower left", fontsize=8)
    top.grid(alpha=0.25)

    # 2) 뒤집히기 직전과 뒤집힌 순간과 돌아온 뒤의 자세를 나란히 비교한다
    labels = ["before", "LEFT/RIGHT SWAPPED", "recovered"]
    for i, frame in enumerate(EXAMPLE_FRAMES):
        ax = fig.add_subplot(grid[1, i])
        draw_skeleton(ax, motion[frame])
        ax.set_title(f"frame {frame}: {labels[i]}", color="#d62728" if i == 1 else "black")
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-1.0, 0.9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)
        if i == 0:
            ax.plot([], [], color="#2563a6", label="left limbs")
            ax.plot([], [], color="#e8710a", label="right limbs")
            ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M03_lr_swap.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"flip frames: {jumps.tolist()}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
