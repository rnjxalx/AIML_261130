###--------------------I02--------------------###
##주변 프레임과 동떨어진 순간 튐을 지우고 다시 채워 없애는 프로그램##

# 실행 예시: python M_improve_02_spike.py
# 결과물: HandIn/results/improve/M_improve_02_spike.png 와 M_improve_02_spike.txt
#
# 튄 값을 그대로 둔 채 평균을 내면 주변 프레임까지 끌려가서 흔들리므로 먼저 지우고 PCHIP 보간으로 다시 채운다
# 입력은 좌우 뒤바뀜을 먼저 고친 데이터이다 좌우가 뒤바뀐 채로 검사하면 정상 관절이 통째로 튐으로 지워지기 때문이다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, local_outliers, JOINT_NAMES
from M_post_processing import remove_outliers, fill_missing
from M_improve_03_lr_swap import fix_swap_viterbi

# 튐을 판단하는 기준은 motion_tools와 같은 주변 5프레임 중앙값에서 15cm 이탈이다
THRESHOLD = 0.15
HALF_RANGE = 30

warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)

    cleaned, removed = remove_outliers(swapped)
    filled = fill_missing(cleaned)

    outlier_before, deviation_before = local_outliers(swapped)
    outlier_after, deviation_after = local_outliers(filled)

    # 튐이 가장 많이 나온 관절을 골라야 개선 전후 차이가 그림에서 잘 드러난다
    # 손가락 끝처럼 이름 없는 작은 관절보다 보고서에서 다루는 주요 관절 중에서 고른다
    named = list(JOINT_NAMES.keys())
    counts = outlier_before[:, named].sum(axis=0)
    joint = named[int(np.argmax(counts))]
    worst = int(np.nanargmax(deviation_before[:, joint]))
    start = max(worst - HALF_RANGE, 0)
    end = min(worst + HALF_RANGE, VALID_FRAMES)
    frames = np.arange(start, end)
    removed_frames = frames[np.isnan(cleaned[start:end, joint, 0]) & np.isfinite(swapped[start:end, joint, 0])]

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=False)
    name = JOINT_NAMES[joint]

    # 1~3) 관절의 x y z를 따로 그려 지운 점과 다시 채운 곡선을 비교한다
    for axis, label in enumerate(["x", "y", "z"]):
        ax = axes[axis]
        ax.plot(frames, swapped[start:end, joint, axis], color=COLORS["before"], marker="o", ms=3, lw=1, label="before")
        ax.plot(frames, filled[start:end, joint, axis], color=COLORS["after"], lw=2, label="after: removed and refilled")
        ax.scatter(removed_frames, swapped[removed_frames, joint, axis], color=COLORS["bad"], marker="x", s=40, zorder=3, label="removed spike")
        ax.set_ylabel(f"{label} (m)")
        ax.grid(alpha=0.25)
    axes[0].set_title(f"{name} around frame {worst}: spikes are removed then refilled by PCHIP")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[2].set_xlabel("frame")

    # 4) 전체 영상에서 프레임마다 가장 크게 벗어난 관절 거리를 그려 기준선을 넘는 점이 사라졌는지 본다
    ax = axes[3]
    times = np.arange(VALID_FRAMES) / FPS
    ax.plot(times, np.nanmax(deviation_before, axis=1), color=COLORS["before"], lw=0.8, label=f"before: {int(outlier_before.any(axis=1).sum())} spike frames")
    ax.plot(times, np.nanmax(deviation_after, axis=1), color=COLORS["after"], lw=0.8, label=f"after: {int(outlier_after.any(axis=1).sum())} spike frames")
    ax.axhline(THRESHOLD, color=COLORS["bad"], ls="--", lw=1, label="15 cm limit")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("max deviation (m)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_02_spike.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    save_result("M_improve_02_spike", [
        f"removed joint values: {removed}",
        f"spike frames: before {int(outlier_before.any(axis=1).sum())}, after {int(outlier_after.any(axis=1).sum())}",
        f"max deviation: before {np.nanmax(deviation_before):.2f} m, after {np.nanmax(deviation_after):.2f} m",
        f"mean of per-frame max deviation: before {np.nanmean(np.nanmax(deviation_before, axis=1)) * 100:.1f} cm, after {np.nanmean(np.nanmax(deviation_after, axis=1)) * 100:.1f} cm",
        f"example joint: {name}, worst frame {worst}",
        f"saved {out_path}",
    ])


if __name__ == "__main__":
    main()
