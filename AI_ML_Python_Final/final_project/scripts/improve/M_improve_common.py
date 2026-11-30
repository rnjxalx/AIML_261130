###--------------------IMPROVE COMMON--------------------###
##개선 스크립트들이 함께 쓰는 경로 설정과 그림 도구와 결과 저장 도구##

import os
import sys

import cv2

IMPROVE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.dirname(IMPROVE_DIR)
ROOT = os.path.dirname(SCRIPTS_DIR)

# 공통 도구와 수업 제공 함수와 f3 후처리 함수를 어느 폴더에서 실행해도 불러올 수 있게 경로를 등록한다
for path in (ROOT, SCRIPTS_DIR, os.path.join(SCRIPTS_DIR, "common"), IMPROVE_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from M_motion_tools import RESULTS_DIR, POSE_CONNECTIONS, LEFT_JOINTS, VIDEO_PATH

OUT_DIR = os.path.join(RESULTS_DIR, "improve")
os.makedirs(OUT_DIR, exist_ok=True)

LEFT_COLOR = "#2563a6"
RIGHT_COLOR = "#e8710a"
CENTER_COLOR = "#9ca3af"

# 그래프마다 같은 결과는 같은 색으로 보여야 비교하기 쉬워서 색을 한 곳에 모아 둔다
COLORS = {
    "before": "#9ca3af",
    "after": "#2563a6",
    "f3": "#e8710a",
    "alt": "#16a34a",
    "bad": "#d62728",
}


def draw_skeleton(ax, pose, title):
    """왼쪽 팔다리는 파란색 오른쪽은 주황색으로 그려 좌우가 바뀌었는지 색으로 바로 보이게 한다"""
    for a, b in POSE_CONNECTIONS:
        if a in LEFT_JOINTS and b in LEFT_JOINTS:
            color = LEFT_COLOR
        elif a not in LEFT_JOINTS and b not in LEFT_JOINTS and (a, b) not in [(11, 12), (23, 24)]:
            color = RIGHT_COLOR
        else:
            color = CENTER_COLOR
        ax.plot([pose[a, 0], pose[b, 0]], [pose[a, 1], pose[b, 1]], color=color, lw=2.5)
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-1.0, 0.9)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def read_video_frame(frame):
    """스켈레톤과 나란히 놓고 비교할 수 있도록 영상 프레임 하나를 RGB로 읽는다"""
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    cap.release()
    # 무용수가 화면 가운데에 있어서 가운데를 정사각형으로 잘라야 그림 안에서 크게 보인다
    return cv2.cvtColor(image[:, 420:1500], cv2.COLOR_BGR2RGB)


def save_result(name, lines):
    """화면에 출력한 개선 결과를 같은 내용의 텍스트 파일로도 남겨 보고서에 옮겨 적기 쉽게 한다"""
    path = os.path.join(OUT_DIR, f"{name}.txt")
    with open(path, "w", encoding="utf-8") as file:
        for line in lines:
            print(line)
            file.write(line + "\n")
    print(f"saved {path}")
