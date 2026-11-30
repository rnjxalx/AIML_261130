###--------------------M04--------------------###
##일정해야 하는 뼈 길이가 프레임마다 변하는 문제를 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_04_bone_length.py
# 결과물: HandIn/results/detect/M04_bone_length.png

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
from M_motion_tools import RESULTS_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, bone_lengths, LIMB_BONES, BONE_NAMES

OUT_DIR = os.path.join(RESULTS_DIR, "detect")

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    lengths = bone_lengths(motion)
    names = [BONE_NAMES[bone] for bone in LIMB_BONES]

    # 뼈마다 실제 길이가 다르므로 중앙값으로 나눠야 여러 뼈의 흔들림을 같은 눈금에서 비교할 수 있다
    median = np.nanmedian(lengths, axis=0)
    ratio = lengths / median

    # 변동계수는 표준편차를 평균으로 나눈 값이라 0%에 가까울수록 길이가 일정하다
    cv = np.nanstd(lengths, axis=0) / np.nanmean(lengths, axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})

    # 1) 상자 그림으로 뼈마다 길이가 중앙값의 몇 배까지 늘고 줄었는지 보여준다
    data = [ratio[np.isfinite(ratio[:, i]), i] for i in range(len(LIMB_BONES))]
    axes[0].boxplot(data, vert=True, showfliers=True, flierprops={"markersize": 2, "alpha": 0.4})
    axes[0].axhline(1.0, color="#16a34a", ls="--", lw=1.2, label="constant length (ideal)")
    axes[0].set_xticks(range(1, len(names) + 1))
    axes[0].set_xticklabels(names, rotation=45, ha="right")
    axes[0].set_ylabel("length / median length")
    axes[0].set_title("Bone length spread per bone (ideal = flat line at 1.0)")
    axes[0].legend(loc="upper left", fontsize=8)

    # 2) 변동계수를 막대로 그려 어느 뼈가 가장 불안정한지 순위를 매긴다
    order = np.argsort(cv)
    axes[1].barh([names[i] for i in order], cv[order], color="#2563a6")
    for rank, i in enumerate(order):
        axes[1].text(cv[i] + 0.5, rank, f"{cv[i]:.1f}%", va="center", fontsize=8)
    axes[1].set_xlabel("coefficient of variation (%)")
    axes[1].set_title(f"Bone length CV (mean {np.mean(cv):.1f}%)")

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M04_bone_length.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    for i in range(len(names)):
        print(f"{names[i]:>11}: median {median[i]:.3f} m, CV {cv[i]:.1f} %")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
