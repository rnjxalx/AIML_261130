###--------------------I05--------------------###
##MediaPipe의 관절 신뢰도를 튐 판단에 반영해 신뢰도가 낮은 관절을 더 엄격하게 거르는 프로그램##

# 실행 예시: python M_improve_05_visibility.py
# 결과물: HandIn/results/improve/M_improve_05_visibility.png 와 M_improve_05_visibility.txt
#
# f3는 visibility 값을 쓰지 않고 모든 관절에 같은 15cm 기준을 적용했다
# 신뢰도가 낮은 관절은 MediaPipe 스스로도 위치를 잘 모른다는 뜻이므로 더 작은 이탈에도 지우고 믿을 만한 앞뒤 값으로 다시 채운다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, local_outliers, JOINT_NAMES
from M_post_processing import remove_outliers, fill_missing
from M_improve_03_lr_swap import fix_swap_viterbi

# 수업 자료와 M05 분석에서 쓴 기준과 같이 visibility 0.5 미만을 신뢰도가 낮은 관절로 본다
LOW_LIMIT = 0.5
# 10cm와 8cm와 5cm를 시험했을 때 8cm까지는 신뢰도 높은 관절에 영향이 없고 5cm부터는 뼈 길이 변동이 오히려 커져서 8cm로 정했다
STRICT_THRESHOLD = 0.08
NORMAL_THRESHOLD = 0.15
EXAMPLE_JOINT = 16
WINDOW = 60

warnings.filterwarnings("ignore", category=RuntimeWarning)


def remove_outliers_visibility(motion, visibility, low_limit=LOW_LIMIT, strict=STRICT_THRESHOLD):
    """신뢰도가 높은 관절은 15cm 신뢰도가 낮은 관절은 8cm 기준으로 튐을 지운다"""
    cleaned = motion.copy()
    normal, deviation = local_outliers(motion, threshold=NORMAL_THRESHOLD)
    low = visibility < low_limit
    # 기본 기준에 걸린 값에 더해 신뢰도가 낮으면서 작은 기준을 넘는 값도 함께 지운다
    outlier = normal | (low & (deviation > strict))
    cleaned[outlier] = np.nan
    return cleaned, int(outlier.sum())


def acceleration(motion):
    """관절마다 프레임별 가속도 크기를 구해 신뢰도가 낮은 구간의 흔들림을 따로 비교한다"""
    return np.linalg.norm(np.diff(motion, n=2, axis=0), axis=2) * FPS * FPS


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)

    plain_cleaned, plain_removed = remove_outliers(swapped)
    vis_cleaned, vis_removed = remove_outliers_visibility(swapped, visibility)
    plain = fill_missing(plain_cleaned)
    improved = fill_missing(vis_cleaned)

    # 가속도는 앞뒤 한 프레임씩 줄어들므로 visibility도 가운데 프레임만 맞춰 쓴다
    low = (visibility < LOW_LIMIT)[1:-1]
    high = (visibility >= LOW_LIMIT)[1:-1]
    results = {"input": swapped, "f3: same 15 cm for all": plain, "visibility-aware: 8 cm if vis < 0.5": improved}
    low_acc = {name: float(np.nanmean(acceleration(m)[low])) for name, m in results.items()}
    high_acc = {name: float(np.nanmean(acceleration(m)[high])) for name, m in results.items()}

    # 신뢰도가 낮은 프레임이 가장 많이 몰린 구간을 골라야 차이가 그림에서 잘 보인다
    low_joint = visibility[:, EXAMPLE_JOINT] < LOW_LIMIT
    window_counts = np.convolve(low_joint.astype(float), np.ones(WINDOW), mode="valid")
    start = int(np.argmax(window_counts))
    frames = np.arange(start, start + WINDOW)

    fig = plt.figure(figsize=(14, 7))
    grid = fig.add_gridspec(2, 2, width_ratios=[2.2, 1])

    # 1) 오른손목 높이와 신뢰도를 함께 그려 신뢰도가 낮은 프레임에서 곡선이 어떻게 바뀌는지 본다
    ax = fig.add_subplot(grid[0, 0])
    for i in range(WINDOW):
        if low_joint[start + i]:
            ax.axvspan(frames[i] - 0.5, frames[i] + 0.5, color="#fde68a", alpha=0.6, lw=0)
    ax.plot(frames, swapped[frames, EXAMPLE_JOINT, 1], color=COLORS["before"], marker="o", ms=3, lw=1, label="input")
    ax.plot(frames, plain[frames, EXAMPLE_JOINT, 1], color=COLORS["f3"], lw=1.5, label="f3: same 15 cm for all")
    ax.plot(frames, improved[frames, EXAMPLE_JOINT, 1], color=COLORS["after"], lw=2, label="visibility-aware")
    ax.set_ylabel("height y (m)")
    ax.set_title(f"{JOINT_NAMES[EXAMPLE_JOINT]} height: yellow = visibility below 0.5")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(grid[1, 0], sharex=ax)
    ax.plot(frames, visibility[frames, EXAMPLE_JOINT], color="#6b7280", marker="o", ms=3)
    ax.axhline(LOW_LIMIT, color=COLORS["bad"], ls="--", lw=1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("frame")
    ax.set_ylabel("visibility")
    ax.grid(alpha=0.25)

    # 2) 신뢰도가 낮은 값과 높은 값의 평균 가속도를 막대로 비교해 낮은 쪽만 줄었는지 확인한다
    ax = fig.add_subplot(grid[:, 1])
    names = list(results.keys())
    x = np.arange(len(names))
    ax.bar(x - 0.2, [low_acc[n] for n in names], width=0.4, color=COLORS["bad"], label="joints with vis < 0.5")
    ax.bar(x + 0.2, [high_acc[n] for n in names], width=0.4, color=COLORS["after"], label="joints with vis >= 0.5")
    for i, n in enumerate(names):
        ax.text(i - 0.2, low_acc[n], f"{low_acc[n]:.0f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + 0.2, high_acc[n], f"{high_acc[n]:.0f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["input", "f3\n15 cm", "visibility\naware"])
    ax.set_ylabel("mean acceleration before smoothing (m/s^2)")
    ax.set_title("Only low-visibility joints get calmer")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25, axis="y")

    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_05_visibility.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    plain_name, vis_name = names[1], names[2]
    change = (low_acc[vis_name] - low_acc[plain_name]) / low_acc[plain_name] * 100
    save_result("M_improve_05_visibility", [
        f"removed joint values: f3 {plain_removed}, visibility-aware {vis_removed}",
        f"low-visibility joint acceleration before smoothing: input {low_acc['input']:.1f}, f3 {low_acc[plain_name]:.1f}, visibility-aware {low_acc[vis_name]:.1f} m/s^2 ({change:+.0f} % vs f3)",
        f"high-visibility joint acceleration before smoothing: input {high_acc['input']:.1f}, f3 {high_acc[plain_name]:.1f}, visibility-aware {high_acc[vis_name]:.1f} m/s^2",
        f"saved {out_path}",
    ])


if __name__ == "__main__":
    main()
