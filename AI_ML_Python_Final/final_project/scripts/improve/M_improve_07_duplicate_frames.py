###--------------------I07--------------------###
##60fps 파일 속 중복 프레임을 30fps 재인코딩으로 없앤 효과를 추출 결과에서 확인하는 프로그램##

# 실행 예시: python M_improve_07_duplicate_frames.py
# 결과물: HandIn/results/improve/M_improve_07_duplicate_frames.png 와 M_improve_07_duplicate_frames.txt
#
# 중복 프레임은 후처리로 고치기보다 데이터 획득 단계에서 원인을 없애는 편이 확실해서 M_make_30fps_video.py로 영상을 다시 만들었다
# 여기서는 원본 60fps 추출 결과와 30fps 추출 결과를 같은 시간 구간에서 비교해 관절 움직임의 정지와 점프 반복이 사라졌는지 확인한다

import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import ROOT, OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, ORIGINAL_VIDEO_PATH, load_timeline
from M_motion_tools import video_frame_change

ORIGINAL_NPZ = os.path.join(ROOT, "data", "raw_keypoints", "blackpink_dance_kp_60fps.npz")
ORIGINAL_FPS = 60.0
ORIGINAL_FRAMES = VALID_FRAMES * 2
# 바로 앞 프레임과 거의 같은 장면으로 판단하는 평균 밝기 차이 기준으로 보고서 수치를 낸 첫 문제 분석과 같은 값이다
SAME_LIMIT = 0.15
# 앞뒤 프레임 움직임 평균의 30%도 안 움직인 프레임은 새 장면이 아니라 멈춘 프레임으로 본다
STILL_RATIO = 0.3
ZOOM_START, ZOOM_END = 2.8, 3.8

warnings.filterwarnings("ignore", category=RuntimeWarning)


def frame_motion(motion):
    """프레임마다 33개 관절이 직전 프레임에서 움직인 평균 거리를 구한다"""
    return np.nanmean(np.linalg.norm(np.diff(motion, axis=0), axis=2), axis=1)


def still_ratio(move):
    """앞뒤 프레임보다 훨씬 덜 움직여 멈춘 것처럼 보이는 프레임의 비율을 구한다"""
    neighbors = (move[:-2] + move[2:]) / 2
    middle = move[1:-1]
    valid = np.isfinite(middle) & np.isfinite(neighbors) & (neighbors > 1e-6)
    return float(np.mean(middle[valid] < neighbors[valid] * STILL_RATIO) * 100)


def main():
    original, _, original_ids = load_timeline(ORIGINAL_NPZ, ORIGINAL_FRAMES)
    converted, _, converted_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    original_change = video_frame_change(ORIGINAL_VIDEO_PATH, ORIGINAL_FRAMES)
    converted_change = video_frame_change(VIDEO_PATH, VALID_FRAMES)
    original_copy = float(np.mean(original_change < SAME_LIMIT) * 100)
    converted_copy = float(np.mean(converted_change < SAME_LIMIT) * 100)

    # 속도는 프레임 사이 거리에 프레임 속도를 곱해 두 파일을 같은 m/s 단위로 비교한다
    original_speed = frame_motion(original) * ORIGINAL_FPS
    converted_speed = frame_motion(converted) * FPS
    original_still = still_ratio(original_speed)
    converted_still = still_ratio(converted_speed)

    original_times = np.arange(1, ORIGINAL_FRAMES) / ORIGINAL_FPS
    converted_times = np.arange(1, VALID_FRAMES) / FPS

    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5))

    # 1) 같은 1초 구간의 관절 평균 속도를 겹쳐 그려 지그재그가 사라졌는지 본다
    ax = axes[0]
    zoom = (original_times >= ZOOM_START) & (original_times <= ZOOM_END)
    ax.plot(original_times[zoom], original_speed[zoom], color=COLORS["before"], marker="o", ms=4, lw=1,
            label=f"original 60 fps file: still frames {original_still:.1f} %")
    zoom = (converted_times >= ZOOM_START) & (converted_times <= ZOOM_END)
    ax.plot(converted_times[zoom], converted_speed[zoom], color=COLORS["after"], marker="o", ms=4, lw=2,
            label=f"re-encoded 30 fps: still frames {converted_still:.1f} %")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean joint speed (m/s)")
    ax.set_title("Same 1 second: still, jump, still, jump zig-zag disappears after re-encoding")
    ax.legend(fontsize=8)

    # 2) 영상 프레임 복사 비율과 관절 정지 프레임 비율을 막대로 비교한다
    ax = axes[1]
    labels = ["video near-copy frames (%)", "joint still frames (%)"]
    before = [original_copy, original_still]
    after = [converted_copy, converted_still]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, before, width=0.4, color=COLORS["before"], label="original 60 fps file")
    ax.bar(x + 0.2, after, width=0.4, color=COLORS["after"], label="re-encoded 30 fps")
    for i in range(len(labels)):
        ax.text(i - 0.2, before[i], f"{before[i]:.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + 0.2, after[i], f"{after[i]:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("%")
    ax.set_title("Duplicated scenes and frozen joints are gone")
    ax.legend(fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_07_duplicate_frames.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    save_result("M_improve_07_duplicate_frames", [
        f"video near-copy frames: original {original_copy:.1f} %, 30 fps {converted_copy:.1f} %",
        f"joint still frames (moved < 30 % of neighbors): original {original_still:.1f} %, 30 fps {converted_still:.1f} %",
        f"detected frames: original {len(original_ids)} / {ORIGINAL_FRAMES}, 30 fps {len(converted_ids)} / {VALID_FRAMES}",
        f"saved {out_path}",
    ])


if __name__ == "__main__":
    main()
