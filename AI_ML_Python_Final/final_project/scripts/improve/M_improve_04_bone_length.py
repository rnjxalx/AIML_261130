###--------------------I04--------------------###
##프레임마다 늘었다 줄었다 하는 팔다리 뼈 길이를 한 사람의 고정된 길이로 맞추는 프로그램##

# 실행 예시: python M_improve_04_bone_length.py
# 결과물: HandIn/results/improve/M_improve_04_bone_length.png 와 M_improve_04_bone_length.txt
#
# MediaPipe는 프레임마다 따로 추정해서 같은 사람의 뼈 길이가 계속 바뀐다
# 사람의 뼈 길이는 영상 안에서 변하지 않으므로 뼈마다 중앙값 길이로 고정하고 방향만 원래 값을 따른다
# 스무딩 뒤에 적용해야 튐 때문에 방향이 크게 흔들린 프레임이 줄어들어 고정한 결과가 자연스럽다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, bone_lengths, LIMB_BONES, BONE_NAMES
from M_post_processing import fill_missing, smooth_savgol, fix_bone_lengths
from M_improve_03_lr_swap import fix_swap_viterbi
from M_improve_05_visibility import remove_outliers_visibility

# 변동이 큰 아래팔과 길이가 긴 정강이를 골라 시간축 그래프로 보여준다
EXAMPLE_BONES = [(13, 15), (26, 28)]

warnings.filterwarnings("ignore", category=RuntimeWarning)


def bone_cv(motion):
    """뼈마다 길이의 변동계수를 퍼센트로 구한다"""
    lengths = bone_lengths(motion)
    return np.nanstd(lengths, axis=0) / np.nanmean(lengths, axis=0) * 100


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)
    cleaned, _ = remove_outliers_visibility(swapped, visibility)
    smoothed = smooth_savgol(fill_missing(cleaned))
    fixed = fix_bone_lengths(smoothed)

    cv_raw = bone_cv(raw)
    cv_before = bone_cv(smoothed)
    cv_after = bone_cv(fixed)
    names = [BONE_NAMES[bone] for bone in LIMB_BONES]

    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.6])

    # 1) 뼈마다 변동계수를 가로 막대로 놓아 모든 뼈가 0 근처로 줄었는지 한눈에 본다
    ax = fig.add_subplot(grid[:, 0])
    y = np.arange(len(names))
    ax.barh(y - 0.27, cv_raw, height=0.27, color="#d1d5db", label=f"RAW: mean {np.mean(cv_raw):.1f} %")
    ax.barh(y, cv_before, height=0.27, color=COLORS["before"], label=f"after smoothing: mean {np.mean(cv_before):.1f} %")
    ax.barh(y + 0.27, cv_after, height=0.27, color=COLORS["after"], label=f"after length fix: mean {np.mean(cv_after):.2f} %")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("length coefficient of variation (%)")
    ax.set_title("Bone length variation per bone")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25, axis="x")

    # 2) 대표 뼈 두 개의 길이를 시간축으로 그려 출렁이던 선이 평평해졌는지 본다
    times = np.arange(VALID_FRAMES) / FPS
    for row, bone in enumerate(EXAMPLE_BONES):
        index = LIMB_BONES.index(bone)
        ax = fig.add_subplot(grid[row, 1])
        ax.plot(times, bone_lengths(raw)[:, index], color="#d1d5db", lw=0.8, label="RAW")
        ax.plot(times, bone_lengths(smoothed)[:, index], color=COLORS["before"], lw=1, label="after smoothing")
        ax.plot(times, bone_lengths(fixed)[:, index], color=COLORS["after"], lw=2, label="after length fix")
        ax.set_ylabel("length (m)")
        ax.set_title(f"{BONE_NAMES[bone]} length over time")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.25)
    ax.set_xlabel("time (s)")

    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_04_bone_length.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    lines = [f"mean bone length CV: raw {np.mean(cv_raw):.2f} %, after smoothing {np.mean(cv_before):.2f} %, after length fix {np.mean(cv_after):.4f} %"]
    for i, name in enumerate(names):
        lines.append(f"    {name:>12}: {cv_raw[i]:5.1f} -> {cv_before[i]:5.1f} -> {cv_after[i]:.4f} %")
    lines.append(f"saved {out_path}")
    save_result("M_improve_04_bone_length", lines)


if __name__ == "__main__":
    main()
