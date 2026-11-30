###--------------------I08--------------------###
##수업 제공 지면 보정을 후처리 마지막 단계에 적용해 발을 지면에 세우면서 부작용을 줄이는 프로그램##

# 실행 예시: python M_improve_08_ground.py
# 결과물: HandIn/results/improve/M_improve_08_ground.png 와 M_improve_08_ground.txt
#
# 수업 제공 방법은 매 프레임 낮은 발끝을 높이 0으로 옮기기 때문에 발 관절의 떨림이 몸 전체 높이로 퍼진다
# 제공 함수는 그대로 쓰고 앞 단계에서 발 위치를 먼저 안정시킨 뒤에 적용해서 같은 함수로도 결과가 좋아지게 한다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, quality_metrics, FOOT_JOINTS
from M_post_processing import fill_missing, smooth_savgol, fix_bone_lengths
from M_motion_tools import count_clamped
from p1_2_post_processing import create_height_corrected_target
from M_improve_03_lr_swap import fix_swap_viterbi
from M_improve_05_visibility import remove_outliers_visibility

# 골반이 위아래로 떨리는 모습이 잘 보이는 2초 구간이다
ZOOM_START, ZOOM_END = 15.0, 17.0

warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)
    cleaned, _ = remove_outliers_visibility(swapped, visibility)
    prepared = fix_bone_lengths(smooth_savgol(fill_missing(cleaned)))

    # 수업 제공 방법만 쓴 결과는 결측 프레임을 빼고 검출된 프레임에만 적용한다
    provided_only = np.full_like(raw, np.nan)
    provided_only[frame_ids] = create_height_corrected_target(raw[frame_ids])
    provided_last = create_height_corrected_target(prepared)

    results = {"RAW": raw, "provided on RAW": provided_only, "provided after our steps": provided_last}
    colors = {"RAW": COLORS["before"], "provided on RAW": COLORS["f3"], "provided after our steps": COLORS["after"]}
    metrics = {name: quality_metrics(motion, FPS) for name, motion in results.items()}
    clamp = {"provided on RAW": count_clamped(raw, provided_only), "provided after our steps": count_clamped(prepared, provided_last)}

    times = np.arange(VALID_FRAMES) / FPS
    zoom = (times >= ZOOM_START) & (times <= ZOOM_END)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # 1) 가장 낮은 발 높이를 그려 보정 전에는 지면 아래에 있고 보정 후에는 0 위에 서는지 본다
    ax = axes[0, 0]
    for name, motion in results.items():
        lowest = np.nanmin(motion[:, FOOT_JOINTS, 1], axis=1)
        ax.plot(times, lowest, color=colors[name], lw=1, label=f"{name}: below ground {metrics[name]['below_ground_percent']:.0f} %")
    ax.axhline(0, color="#8b5a2b", lw=4, alpha=0.3, zorder=0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("lowest foot height (m)")
    ax.set_title("Feet are lifted onto the ground y = 0")
    ax.legend(fontsize=8)

    # 2) 골반 높이를 확대해 보정 방식에 따라 몸 전체가 얼마나 위아래로 떨리는지 비교한다
    ax = axes[0, 1]
    for name in ["provided on RAW", "provided after our steps"]:
        motion = results[name]
        hip = (motion[:, 23, 1] + motion[:, 24, 1]) / 2
        ax.plot(times[zoom], hip[zoom], color=colors[name], marker="o", ms=2.5, lw=1.2,
                label=f"{name}: hip height acc {metrics[name]['root_y_acc']:.1f} m/s^2")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("hip height (m)")
    ax.set_title("Hip height: foot jitter no longer shakes the whole body")
    ax.legend(fontsize=8)

    # 3) 0 아래를 잘라내는 clamp가 관절을 몇 개나 바꿨는지 비교한다
    ax = axes[1, 0]
    names = list(clamp.keys())
    x = np.arange(len(names))
    joint_values = [clamp[n][0] for n in names]
    frame_values = [clamp[n][1] for n in names]
    ax.bar(x - 0.2, frame_values, width=0.4, color="#9ca3af", label="frames with clamped joints (%)")
    ax.bar(x + 0.2, joint_values, width=0.4, color=COLORS["bad"], label="clamped joint heights (%)")
    for i in range(len(names)):
        ax.text(i - 0.2, frame_values[i], f"{frame_values[i]:.1f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + 0.2, joint_values[i], f"{joint_values[i]:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("%")
    ax.set_title("Clamp side effect: joints pushed up to y = 0")
    ax.legend(fontsize=8)

    # 4) 같은 제공 함수를 쓴 두 결과의 주요 지표를 표로 정리한다
    ax = axes[1, 1]
    ax.axis("off")
    rows = [
        ["below ground (%)"] + [f"{metrics[n]['below_ground_percent']:.1f}" for n in results],
        ["hip height acc (m/s^2)"] + [f"{metrics[n]['root_y_acc']:.2f}" for n in results],
        ["bone length CV (%)"] + [f"{metrics[n]['bone_cv_percent']:.2f}" for n in results],
        ["mean acc (m/s^2)"] + [f"{metrics[n]['mean_acc']:.1f}" for n in results],
    ]
    table = ax.table(cellText=rows, colLabels=["metric"] + list(results.keys()), loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    ax.set_title("Same provided function, different input")

    for ax in axes.flat[:3]:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_08_ground.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    lines = []
    for name in results:
        m = metrics[name]
        lines.append(f"{name}: below ground {m['below_ground_percent']:.1f} %, hip height acc {m['root_y_acc']:.2f} m/s^2, bone CV {m['bone_cv_percent']:.2f} %")
    for name in clamp:
        lines.append(f"{name}: clamp changed {clamp[name][0]:.2f} % of joint heights in {clamp[name][1]:.1f} % of frames")
    lines.append(f"saved {out_path}")
    save_result("M_improve_08_ground", lines)


if __name__ == "__main__":
    main()
