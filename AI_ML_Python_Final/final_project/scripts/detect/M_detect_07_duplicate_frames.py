###--------------------M07--------------------###
##60fps 영상 안에 같은 장면이 두 번씩 반복되는 중복 프레임을 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_07_duplicate_frames.py
# 결과물: HandIn/results/detect/M07_duplicate_frames.png

import os
import sys
import warnings

import cv2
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
from M_motion_tools import RESULTS_DIR, load_timeline

# 이 문제는 원본 60fps 파일에서만 나타나므로 다른 스크립트와 달리 원본 영상과 원본 추출 결과를 사용한다
VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "blackpink_dance_60fps.mp4")
NPZ_PATH = os.path.join(ROOT, "data", "raw_keypoints", "blackpink_dance_kp_60fps.npz")
FPS = 60.0
OUT_DIR = os.path.join(RESULTS_DIR, "detect")
START, END = 170, 230
# 바로 앞 프레임과 거의 같은 장면으로 판단할 평균 밝기 차이 기준이다
SAME_LIMIT = 0.2

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def read_gray_frames(start, end):
    """지정한 구간의 영상 프레임을 흑백으로 읽어 밝기 비교에 사용한다"""
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for i in range(end - start):
        ok, image = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float))
    cap.release()
    return frames


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, 1631)

    # 앞뒤 프레임의 픽셀 밝기 차이가 거의 0이면 새 장면이 아니라 같은 장면을 복사한 것이다
    gray = read_gray_frames(START - 1, END)
    changes = []
    for i in range(1, len(gray)):
        changes.append(np.abs(gray[i] - gray[i - 1]).mean())
    changes = np.array(changes)
    frames = np.arange(START, END)

    # 관절 속도도 같은 구간에서 계산해 영상 중복이 모션 데이터에 남긴 흔적을 확인한다
    speed = np.linalg.norm(np.diff(motion[:, 25], axis=0), axis=1) * FPS

    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.3])

    # 1) 프레임 사이 밝기 변화량 막대가 높고 낮음을 번갈아 반복한다
    ax1 = fig.add_subplot(grid[0, :])
    colors = ["#d62728" if c < SAME_LIMIT else "#6b7280" for c in changes]
    ax1.bar(frames, changes, color=colors)
    ax1.set_ylabel("mean pixel change")
    ax1.set_title("Video frame difference: red bars = almost identical to previous frame (duplicated)")

    # 2) 무릎 속도도 같은 리듬으로 0 근처와 큰 값을 오간다
    ax2 = fig.add_subplot(grid[1, :], sharex=ax1)
    ax2.plot(frames, speed[START - 1:END - 1], color="#2563a6", marker="o", ms=3)
    ax2.set_xlabel("frame")
    ax2.set_ylabel("L knee speed (m/s)")
    ax2.set_title("Joint speed zig-zags in the same rhythm: still, jump, still, jump")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)

    # 3) 실제로 같은 장면인지 두 프레임과 그 차이 이미지를 보여준다
    same_index = int(np.argmin(changes))
    previous = gray[same_index]
    current = gray[same_index + 1]
    difference = np.abs(current - previous)
    panels = [(previous, f"frame {START + same_index - 1}"), (current, f"frame {START + same_index}"),
              (difference, "absolute difference (black = same)")]
    for i, (image, title) in enumerate(panels):
        ax = fig.add_subplot(grid[2, i])
        if i < 2:
            ax.imshow(image[:, 420:1500], cmap="gray")
        else:
            ax.imshow(image[:, 420:1500], cmap="gray", vmin=0, vmax=40)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M07_duplicate_frames.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    duplicated = np.sum(changes < SAME_LIMIT)
    print(f"frames {START}-{END - 1}: {duplicated} of {len(changes)} frames are near-copies of the previous one")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
