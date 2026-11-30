###--------------------M05--------------------###
##MediaPipe가 관절마다 주는 visibility로 신뢰도가 낮은 구간을 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_05_visibility.py
# 결과물: HandIn/results/detect/M05_visibility.png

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
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, JOINT_NAMES

OUT_DIR = os.path.join(RESULTS_DIR, "detect")
# visibility가 절반 아래면 관절이 화면에 보일 확률이 낮다고 모델이 판단한 것이다
THRESHOLD = 0.5
# 얼굴과 손가락 끝을 빼고 팔다리 주요 관절만 보아야 히트맵이 읽기 쉽다
SHOW_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    names = [JOINT_NAMES[j] for j in SHOW_JOINTS]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [3, 1]})

    # 1) 관절을 세로축 시간을 가로축에 두고 색으로 visibility를 표시하면 어두운 구간이 문제 구간이다
    image = axes[0].imshow(visibility[:, SHOW_JOINTS].T, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                           extent=[0, VALID_FRAMES / FPS, len(SHOW_JOINTS) - 0.5, -0.5], interpolation="nearest")
    axes[0].set_yticks(range(len(SHOW_JOINTS)))
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].set_xlabel("time (s)")
    axes[0].set_title("Visibility heatmap (red = unreliable, white gaps = missing frames)")
    fig.colorbar(image, ax=axes[0], fraction=0.025, pad=0.01, label="visibility")

    # 2) 관절별로 기준 미만인 프레임 비율을 막대로 그려 어떤 관절이 가장 불안정한지 비교한다
    low_ratio = np.nanmean(visibility[:, SHOW_JOINTS] < THRESHOLD, axis=0) * 100
    axes[1].barh(names, low_ratio, color="#d62728")
    axes[1].invert_yaxis()
    for i in range(len(names)):
        axes[1].text(low_ratio[i] + 0.5, i, f"{low_ratio[i]:.1f}%", va="center", fontsize=8)
    axes[1].set_xlabel(f"frames with visibility < {THRESHOLD} (%)")
    axes[1].set_title("Low-confidence ratio")
    axes[1].grid(alpha=0.25, axis="x")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M05_visibility.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    for i in range(len(names)):
        print(f"{names[i]:>10}: {low_ratio[i]:.1f} %")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
