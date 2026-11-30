###--------------------M_RENDER_COMPARE_VIDEO--------------------###
##원본 영상과 후처리 전후 스켈레톤을 나란히 재생하는 비교 영상을 만드는 프로그램##

# 실행 예시: cd scripts/viewer 후 python M_render_compare_video.py  (improve/M_post_processing.py 를 먼저 실행해야 한다)
# 결과물: HandIn/results/final/f5_compare.mp4 와 슬라이드용 캡처 이미지 f5_frame_*.png
# 보고서 1장 Fig 2 가 f5_frame_150.png 라서 출력 파일 이름은 예전 그대로 둔다
# Viser처럼 서버를 띄우지 않아도 발표 자료에 바로 넣을 수 있는 영상 파일을 만드는 것이 목적이다

import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

# viewer 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SCRIPTS_DIR)
# 어느 폴더에서 실행해도 공통 도구를 찾도록 scripts/common 을 경로에 넣는다
for path in (ROOT, os.path.join(SCRIPTS_DIR, "common")):
    if path not in sys.path:
        sys.path.insert(0, path)
from M_motion_tools import RESULTS_DIR, PROCESSED_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, POSE_CONNECTIONS, LEFT_JOINTS, yaw_jumps, pick_flip_example, longest_missing_run

DATA_DIR = PROCESSED_DIR
OUT_DIR = os.path.join(RESULTS_DIR, "final")

# 패널 하나의 크기와 1미터를 몇 픽셀로 그릴지 정한다
PANEL = 420
SCALE = 190
# 무용수가 화면 가운데 부근에서 움직이므로 정사각형으로 잘라 패널 크기를 맞춘다
CROP_X0, CROP_X1 = 420, 1500

# OpenCV는 BGR 순서로 색을 받는다
LEFT_COLOR = (166, 99, 37)
RIGHT_COLOR = (10, 113, 232)
CENTER_COLOR = (175, 163, 156)


os.makedirs(OUT_DIR, exist_ok=True)


def to_pixel(point, ground_based):
    """3D 좌표를 패널 위 2D 픽셀 위치로 바꾼다"""
    x = PANEL / 2 + point[0] * SCALE
    # 지면 보정된 데이터는 y=0이 바닥이므로 패널 아래쪽에 바닥을 둔다
    # 원본은 골반이 원점이라 패널 가운데보다 조금 위에 골반을 둔다
    if ground_based:
        y = PANEL - 40 - point[1] * SCALE
    else:
        y = PANEL / 2 - 20 - point[1] * SCALE
    return int(round(x)), int(round(y))


def draw_panel(pose, title, ground_based):
    """한 프레임의 스켈레톤을 정면에서 본 모습으로 패널에 그린다"""
    panel = np.full((PANEL, PANEL, 3), 255, dtype=np.uint8)
    floor_y = PANEL - 40
    if ground_based:
        cv2.line(panel, (20, floor_y), (PANEL - 20, floor_y), (200, 200, 200), 2)

    cv2.putText(panel, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)

    # 검출에 실패한 프레임은 빈 패널에 표시만 해야 결측이 영상에서도 드러난다
    if pose is None or not np.isfinite(pose).all():
        cv2.putText(panel, "MISSING", (PANEL // 2 - 70, PANEL // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 40, 214), 2, cv2.LINE_AA)
        return panel

    for a, b in POSE_CONNECTIONS:
        if a in LEFT_JOINTS and b in LEFT_JOINTS:
            color = LEFT_COLOR
        elif a not in LEFT_JOINTS and b not in LEFT_JOINTS and (a, b) not in [(11, 12), (23, 24)]:
            color = RIGHT_COLOR
        else:
            color = CENTER_COLOR
        cv2.line(panel, to_pixel(pose[a], ground_based), to_pixel(pose[b], ground_based), color, 4, cv2.LINE_AA)

    # 얼굴 위치는 코 하나로만 표시해 머리 방향을 알아볼 수 있게 한다
    cv2.circle(panel, to_pixel(pose[0], ground_based), 7, CENTER_COLOR, -1, cv2.LINE_AA)
    return panel


def main():
    raw = np.load(os.path.join(DATA_DIR, "final_raw.npy"))
    provided = np.load(os.path.join(DATA_DIR, "final_provided.npy"))
    ours = np.load(os.path.join(DATA_DIR, "final_ours_sg.npy"))

    # 슬라이드에 넣을 대표 장면으로 좌우 뒤바뀜 순간과 가장 긴 결측 구간의 가운데와 평범한 장면을 고른다
    flip_start, flip_end = pick_flip_example(raw, yaw_jumps(raw))
    gap_start, gap_end = longest_missing_run(raw)
    snapshot_frames = [int(flip_start), int((gap_start + gap_end) // 2), int(5 * FPS)]
    print(f"snapshot frames: {snapshot_frames}")

    cap = cv2.VideoCapture(VIDEO_PATH)
    temp_path = os.path.join(OUT_DIR, "f5_compare_temp.mp4")
    out_path = os.path.join(OUT_DIR, "f5_compare.mp4")
    width = PANEL * 4
    height = PANEL + 40
    writer = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))

    for frame in range(VALID_FRAMES):
        ok, image = cap.read()
        if not ok:
            break
        crop = cv2.resize(image[:, CROP_X0:CROP_X1], (PANEL, PANEL))
        cv2.putText(crop, "Video", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        panels = [
            crop,
            draw_panel(raw[frame], "RAW (MediaPipe)", False),
            draw_panel(provided[frame], "Provided (ground)", True),
            draw_panel(ours[frame], "Ours (full pipeline)", True),
        ]
        canvas = np.full((height, width, 3), 255, dtype=np.uint8)
        canvas[:PANEL] = np.hstack(panels)
        info = f"frame {frame}   {frame / FPS:5.2f} s     blue = left limbs   orange = right limbs"
        cv2.putText(canvas, info, (12, PANEL + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 1, cv2.LINE_AA)
        writer.write(canvas)

        if frame in snapshot_frames:
            cv2.imwrite(os.path.join(OUT_DIR, f"f5_frame_{frame}.png"), canvas)

    cap.release()
    writer.release()

    # mp4v 코덱은 맥의 QuickTime과 파워포인트에서 재생되지 않아 ffmpeg가 있으면 H.264로 다시 저장한다
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", temp_path, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "23", out_path], check=True)
        os.remove(temp_path)
    else:
        os.replace(temp_path, out_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
