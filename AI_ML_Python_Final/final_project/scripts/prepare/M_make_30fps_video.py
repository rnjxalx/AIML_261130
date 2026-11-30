###--------------------M09--------------------###
##60fps 파일 안에 두 번씩 들어 있는 중복 프레임을 빼서 실제 장면 속도인 30fps 영상으로 다시 만드는 프로그램##

# 실행 예시: cd scripts/prepare 후 python M_make_30fps_video.py
# 결과물: data/raw_videos/blackpink_dance_30fps.mp4 와 HandIn/results/detect/M09_30fps_check.png
# 원본 파일은 그대로 두고 새 파일로 저장한다
#
# ffmpeg의 -r 30 은 프레임을 무조건 한 장씩 건너뛰어서 중복 위치가 바뀌는 구간에서 진짜 프레임을 버린다
# mpdecimate 필터는 원래 정지한 장면까지 지워 시간이 짧아질 수 있다
# 그래서 구간마다 어느 쪽 번호가 중복인지 직접 판단해서 중복 쪽만 뺀다

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# prepare 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "blackpink_dance_60fps.mp4")
OUT_PATH = os.path.join(ROOT, "data", "raw_videos", "blackpink_dance_30fps.mp4")
# 결과 저장 위치를 공통 도구 한 곳에서만 정하도록 common 폴더를 경로에 넣고 RESULTS_DIR 을 가져온다
COMMON_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "common")
if COMMON_DIR not in sys.path:
    sys.path.insert(0, COMMON_DIR)
from M_motion_tools import RESULTS_DIR
CHECK_DIR = os.path.join(RESULTS_DIR, "detect")
# 앞뒤 30프레임씩 1초 구간을 보고 홀수와 짝수 중 변화가 작은 쪽을 중복으로 판단한다
HALF_WINDOW = 30
# 1611번 프레임부터는 페이드아웃이라 모든 프레임의 밝기가 바뀌어 중복을 구분할 수 없다
FADE_START = 1600

os.makedirs(CHECK_DIR, exist_ok=True)


def frame_changes(path):
    """연속한 두 프레임의 평균 밝기 차이를 모든 프레임에 대해 계산한다"""
    cap = cv2.VideoCapture(path)
    changes = [0.0]
    previous = None
    while True:
        ok, image = cap.read()
        if not ok:
            break
        # 작게 줄여서 비교해야 속도가 빠르고 압축 노이즈의 영향도 줄어든다
        gray = cv2.cvtColor(cv2.resize(image, (480, 270)), cv2.COLOR_BGR2GRAY).astype(float)
        if previous is not None:
            changes.append(np.abs(gray - previous).mean())
        previous = gray
    cap.release()
    return np.array(changes)


def duplicate_parity(changes):
    """프레임마다 홀수와 짝수 중 어느 쪽이 중복 프레임인지 정한다"""
    count = len(changes)
    parity = np.zeros(count, dtype=int)
    for i in range(count):
        start = max(1, i - HALF_WINDOW)
        end = min(count, i + HALF_WINDOW + 1)
        index = np.arange(start, end)
        even_mean = changes[index[index % 2 == 0]].mean()
        odd_mean = changes[index[index % 2 == 1]].mean()
        # 직전 프레임과의 변화가 작은 번호가 복사된 프레임이다
        if even_mean < odd_mean:
            parity[i] = 0
        else:
            parity[i] = 1
    # 페이드아웃 구간은 판단이 불가능하므로 바로 앞 구간의 규칙을 그대로 이어 쓴다
    parity[FADE_START:] = parity[FADE_START - 1]
    return parity


def write_video(keep_frames, fps):
    """고른 프레임만 ffmpeg로 보내 H.264 영상으로 저장하고 원본 소리도 붙인다"""
    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
        "-i", VIDEO_PATH, "-map", "0:v", "-map", "1:a?", "-c:a", "copy",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-shortest", OUT_PATH,
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    keep = set(keep_frames.tolist())
    index = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if index in keep:
            process.stdin.write(image.tobytes())
        index += 1
    cap.release()
    process.stdin.close()
    process.wait()


def plot_check(before, after):
    """변환 전후의 프레임 변화량을 비교해 중복이 사라졌는지 확인한다"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.5))
    axes[0].bar(np.arange(170, 230), before[170:230], color="#6b7280")
    axes[0].set_title("Before (60 fps file): every other frame is a copy")
    axes[1].bar(np.arange(85, 115), after[85:115], color="#2563a6")
    axes[1].set_title("After (30 fps): every frame is a new scene (same time range)")
    for ax in axes:
        ax.set_xlabel("frame")
        ax.set_ylabel("mean pixel change")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(CHECK_DIR, "M09_30fps_check.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required (conda install ffmpeg)")

    changes = frame_changes(VIDEO_PATH)
    parity = duplicate_parity(changes)

    # 중복 쪽 번호가 아닌 프레임만 남긴다
    frames = np.arange(len(changes))
    keep_frames = frames[frames % 2 != parity]
    print(f"input frames: {len(changes)}, kept frames: {len(keep_frames)}")

    switches = np.where(np.diff(parity) != 0)[0] + 1
    print(f"duplicate parity switches at frames: {switches.tolist()}")

    write_video(keep_frames, 30)

    after = frame_changes(OUT_PATH)
    near_copy = np.mean(after[1:1611 // 2] < 0.15) * 100
    print(f"near-copy frames after conversion (before fade-out): {near_copy:.1f} %")
    print(f"saved {OUT_PATH}")
    print(f"saved {plot_check(changes, after)}")


if __name__ == "__main__":
    main()
