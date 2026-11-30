###--------------------M01--------------------###
##포즈 검출에 실패한 결측 프레임을 찾아 타임라인과 실제 영상 장면으로 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_01_missing.py
# 결과물: HandIn/results/detect/M01_missing.png

import os
import sys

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
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline

OUT_DIR = os.path.join(RESULTS_DIR, "detect")

os.makedirs(OUT_DIR, exist_ok=True)


def find_missing_groups(missing_frames):
    """연속된 결측 프레임을 하나의 구간으로 묶는다"""
    groups = []
    start = missing_frames[0]
    previous = missing_frames[0]
    for frame in missing_frames[1:]:
        # 바로 다음 번호가 아니면 새로운 결측 구간이 시작된 것이다
        if frame != previous + 1:
            groups.append((int(start), int(previous)))
            start = frame
        previous = frame
    groups.append((int(start), int(previous)))
    return groups


def read_frame(frame):
    """영상에서 원하는 프레임 하나를 읽어 RGB로 돌려준다"""
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    cap.release()
    # 무용수가 화면 가운데에 있으므로 정사각형으로 잘라야 그림 안에서 잘 보인다
    return cv2.cvtColor(image[:, 420:1500], cv2.COLOR_BGR2RGB)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    # 프레임 번호가 npz에 없으면 MediaPipe가 그 프레임에서 사람을 찾지 못한 것이다
    detected = np.zeros(VALID_FRAMES, dtype=bool)
    detected[frame_ids] = True
    missing_frames = np.where(~detected)[0]
    groups = find_missing_groups(missing_frames)

    fig = plt.figure(figsize=(13, 6.5))
    grid = fig.add_gridspec(2, len(groups), height_ratios=[1, 2.2])

    # 1) 위쪽 타임라인에 검출 성공은 회색 결측은 빨간색으로 칠한다
    timeline = fig.add_subplot(grid[0, :])
    times = np.arange(VALID_FRAMES) / FPS
    timeline.bar(times, detected.astype(float), width=1 / FPS, color="#d1d5db")
    timeline.bar(times[~detected], np.ones(len(missing_frames)), width=3 / FPS, color="#d62728")
    timeline.set_yticks([])
    timeline.set_xlim(0, VALID_FRAMES / FPS)
    timeline.set_xlabel("time (s)")
    timeline.set_title(f"Pose detection timeline: {len(missing_frames)} missing frames (red) out of {VALID_FRAMES}")

    # 2) 아래쪽에는 결측 구간마다 가운데 프레임의 실제 영상 장면을 보여줘서 원인을 확인한다
    for i, (start, end) in enumerate(groups):
        middle = (start + end) // 2
        ax = fig.add_subplot(grid[1, i])
        ax.imshow(read_frame(middle))
        ax.set_title(f"frames {start}-{end} (show {middle})", fontsize=9)
        ax.axis("off")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M01_missing.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"missing frames: {missing_frames.tolist()}")
    print(f"missing groups: {groups}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
