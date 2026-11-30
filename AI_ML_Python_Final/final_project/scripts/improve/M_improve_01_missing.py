###--------------------I01--------------------###
##검출에 실패한 결측 프레임을 PCHIP 보간으로 채우고 보간 방법별 정확도를 비교하는 프로그램##

# 실행 예시: python M_improve_01_missing.py
# 결과물: HandIn/results/improve/M_improve_01_missing.png 와 M_improve_01_missing.txt
#
# 결측 프레임에는 정답이 없어서 보간이 얼마나 정확한지 바로 잴 수 없다
# 그래서 정상 프레임을 일부러 지운 뒤 다시 채워 보고 원래 값과의 차이로 보간 방법을 비교한다

import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, JOINT_NAMES
from M_post_processing import fill_missing
from M_improve_03_lr_swap import fix_swap_viterbi
from M_improve_05_visibility import remove_outliers_visibility

# 실제 결측은 모두 1프레임짜리이고 튐 제거로 생긴 빈칸은 2에서 3프레임까지 이어져서 두 길이로 시험한다
TEST_GAPS = [1, 3]
TEST_COUNT = 200
EXAMPLE_JOINT = 15
EXAMPLE_MISSING = 359

warnings.filterwarnings("ignore", category=RuntimeWarning)


def interpolate(values, known, method):
    """한 관절 한 축의 값에서 빈칸을 고른 방법으로 채운다"""
    times = np.arange(len(values))
    filled = values.copy()
    if method == "hold previous":
        # 가장 단순한 방법으로 직전 프레임 값을 그대로 이어 붙인다
        for t in range(len(values)):
            if not known[t] and t > 0:
                filled[t] = filled[t - 1]
    elif method == "linear":
        filled[~known] = np.interp(times[~known], times[known], values[known])
    elif method == "cubic spline":
        filled[~known] = CubicSpline(times[known], values[known])(times[~known])
    else:
        filled[~known] = PchipInterpolator(times[known], values[known])(times[~known])
    return filled


def holdout_test(motion, gap, methods):
    """정상 프레임을 일부러 지우고 다시 채워서 방법별 평균 오차를 구한다"""
    # 같은 결과가 다시 나오도록 난수 시작값을 고정한다
    rng = np.random.default_rng(0)
    valid = np.isfinite(motion).all(axis=(1, 2))
    errors = {method: [] for method in methods}
    starts = rng.choice(np.arange(10, len(motion) - 10), TEST_COUNT, replace=False)

    for start in starts:
        # 지울 구간 앞뒤에도 정상 값이 있어야 실제 결측과 같은 조건이 된다
        if not valid[start - 3:start + gap + 3].all():
            continue
        known = valid.copy()
        known[start:start + gap] = False
        truth = motion[start:start + gap]
        for method in methods:
            guess = np.zeros_like(truth)
            for joint in range(33):
                for axis in range(3):
                    guess[:, joint, axis] = interpolate(motion[:, joint, axis], known, method)[start:start + gap]
            errors[method].append(np.linalg.norm(guess - truth, axis=2).mean())

    return {method: float(np.mean(values)) * 100 for method, values in errors.items()}


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)
    cleaned, _ = remove_outliers_visibility(swapped, visibility)
    filled = fill_missing(cleaned)

    missing_frames = int((~np.isfinite(swapped).all(axis=(1, 2))).sum())
    empty_before = int(np.isnan(cleaned).any(axis=2).sum())
    empty_after = int(np.isnan(filled).any(axis=2).sum())

    methods = ["hold previous", "linear", "cubic spline", "PCHIP"]
    results = {gap: holdout_test(swapped, gap, methods) for gap in TEST_GAPS}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.4]})

    # 1) 방법별 평균 오차를 막대로 비교해 PCHIP이 가장 작은지 확인한다
    ax = axes[0]
    x = np.arange(len(methods))
    for i, gap in enumerate(TEST_GAPS):
        values = [results[gap][m] for m in methods]
        bars = ax.bar(x + (i - 0.5) * 0.38, values, width=0.38, label=f"{gap}-frame gap",
                      color=["#9ca3af", "#2563a6"][i])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("mean joint error (cm)")
    ax.set_title("Hold-out test: hide real frames and refill them")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    # 2) 실제 결측 구간에서 채운 궤적을 원래 점과 함께 그려 끊긴 곳이 자연스럽게 이어졌는지 본다
    ax = axes[1]
    start, end = EXAMPLE_MISSING - 15, EXAMPLE_MISSING + 16
    frames = np.arange(start, end)
    ax.plot(frames, swapped[start:end, EXAMPLE_JOINT, 1], color=COLORS["before"], marker="o", ms=4, lw=1, label="detected values")
    ax.plot(frames, filled[start:end, EXAMPLE_JOINT, 1], color=COLORS["after"], lw=2, label="after PCHIP fill")
    gap_frames = frames[~np.isfinite(swapped[start:end]).all(axis=(1, 2))]
    for frame in gap_frames:
        ax.axvspan(frame - 0.5, frame + 0.5, color=COLORS["bad"], alpha=0.15)
    ax.scatter(gap_frames, filled[gap_frames, EXAMPLE_JOINT, 1], color=COLORS["bad"], zorder=3, label="filled missing frame")
    ax.set_xlabel("frame")
    ax.set_ylabel("height y (m)")
    ax.set_title(f"{JOINT_NAMES[EXAMPLE_JOINT]} around missing frames {gap_frames.tolist()}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_01_missing.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    lines = [
        f"missing frames: {missing_frames} -> 0 after fill",
        f"empty joint values including removed spikes: before {empty_before}, after {empty_after}",
    ]
    for gap in TEST_GAPS:
        text = ", ".join(f"{m} {results[gap][m]:.2f}" for m in methods)
        lines.append(f"hold-out mean error for {gap}-frame gap (cm): {text}")
    lines.append(f"saved {out_path}")
    save_result("M_improve_01_missing", lines)


if __name__ == "__main__":
    main()
