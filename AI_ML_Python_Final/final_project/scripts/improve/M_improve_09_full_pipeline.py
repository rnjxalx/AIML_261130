###--------------------I09--------------------###
##개선 방법을 모두 순서대로 적용해 단계별로 무엇이 좋아졌는지와 최종 결과를 비교하는 프로그램##

# 실행 예시: python M_improve_09_full_pipeline.py
# 결과물: HandIn/results/improve/M_improve_09_steps.png 와 M_improve_09_compare.png 와 M_improve_09_metrics.csv
#         data/processed/best.npy 와 Unity용 best_unity.csv 와 Unity 프로젝트 Assets/Data/CSV/best_unity.csv
#
# 적용 순서와 이유
#   1 좌우 뒤바뀜 수정 Viterbi   : 좌우가 뒤바뀐 채로 튐을 검사하면 정상 관절이 통째로 지워진다
#   2 신뢰도 반영 튐 제거        : 튄 값이 남아 있으면 보간과 스무딩이 그 값을 따라간다
#   3 PCHIP 보간                : 스무딩 필터는 빈칸이 있으면 계산할 수 없다
#   4 Savitzky-Golay 스무딩     : 뼈 길이를 고정하기 전에 방향의 떨림을 먼저 줄인다
#   5 뼈 길이 고정              : 스무딩과 보간이 관절을 따로 움직여 생긴 길이 변화까지 마지막에 정리한다
#   6 수업 제공 지면 보정        : 발이 안정된 뒤에 적용해야 발 떨림이 몸 전체로 퍼지지 않는다

import os
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import ROOT, OUT_DIR, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, PROCESSED_DIR, BEST_CSV, load_timeline, quality_metrics, copy_to_unity
from M_post_processing import fill_missing, smooth_savgol, fix_bone_lengths, run_ours
from p1_2_post_processing import create_height_corrected_target, export_unity_csv
from M_improve_03_lr_swap import fix_swap_viterbi, wrong_facing_frames, twist_angle
from M_improve_05_visibility import remove_outliers_visibility

DATA_DIR = PROCESSED_DIR

# 표와 그래프에 넣을 지표와 그 표시 이름이다
METRICS = [
    ("missing_frames", "missing frames"),
    ("spike_frames", "spike frames"),
    ("lr_flip_jumps", "L/R swap jumps"),
    ("wrong_facing", "wrong facing 499-522"),
    ("twisted", "upper/lower twisted"),
    ("bone_cv_percent", "bone length CV (%)"),
    ("mean_acc", "mean acc (m/s^2)"),
    ("mean_jerk", "mean jerk (m/s^3)"),
    ("root_y_acc", "hip height acc (m/s^2)"),
    ("below_ground_percent", "below ground (%)"),
]

warnings.filterwarnings("ignore", category=RuntimeWarning)


def all_metrics(motion):
    """공통 품질 지표에 좌우 방향 확인 지표 두 개를 더해 한 번에 계산한다"""
    result = quality_metrics(motion, FPS)
    result["wrong_facing"] = wrong_facing_frames(motion)
    result["twisted"] = int(np.nansum(twist_angle(motion) > 90))
    return result


def run_improved(raw, visibility):
    """개선 방법을 순서대로 적용하고 단계마다 중간 결과를 함께 돌려준다"""
    steps = {"RAW": raw}
    step, _ = fix_swap_viterbi(raw)
    steps["1 L/R fix (Viterbi)"] = step
    step, _ = remove_outliers_visibility(step, visibility)
    # 튐을 지운 직후에는 빈칸이 있어 지표를 잴 수 없으므로 보간까지 한 결과를 한 단계로 본다
    step = fill_missing(step)
    steps["2+3 spike removal + PCHIP fill"] = step
    step = smooth_savgol(step)
    steps["4 SG smoothing"] = step
    step = fix_bone_lengths(step)
    steps["5 bone length fix"] = step
    step = create_height_corrected_target(step)
    steps["6 provided ground"] = step
    return steps


def draw_table(ax, rows, columns, title, highlight_last=False):
    """지표 표를 그림으로 그리고 각 지표에서 가장 좋은 값을 굵게 표시한다"""
    ax.axis("off")
    text = []
    for key, label in METRICS:
        line = [label]
        for row in rows:
            value = row[key]
            line.append(f"{value:.0f}" if key in ("missing_frames", "spike_frames", "lr_flip_jumps", "wrong_facing", "twisted", "mean_jerk") else f"{value:.2f}")
        text.append(line)
    table = ax.table(cellText=text, colLabels=["metric"] + columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1, 1.6)
    for col in range(len(columns) + 1):
        table[0, col].set_facecolor("#3b1f4a")
        table[0, col].get_text().set_color("white")
    if highlight_last:
        for r in range(1, len(METRICS) + 1):
            table[r, len(columns)].set_facecolor("#dee8f4")
    ax.set_title(title, fontsize=11)


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    steps = run_improved(raw, visibility)
    improved = steps["6 provided ground"]
    provided = np.full_like(raw, np.nan)
    provided[frame_ids] = create_height_corrected_target(raw[frame_ids])
    f3_result, _, _ = run_ours(raw, smooth_savgol)

    step_metrics = {name: all_metrics(m) for name, m in steps.items()}
    final = {"RAW": raw, "Provided only": provided, "f3 Ours + SG": f3_result, "Improved": improved}
    final_metrics = {name: all_metrics(m) for name, m in final.items()}

    # 1) 단계별 지표 표로 각 개선 방법이 어떤 지표를 줄였는지 보여준다
    fig, ax = plt.subplots(figsize=(15, 5.2))
    short = ["RAW", "1 L/R fix\nViterbi", "2+3 spike removal\n+ PCHIP fill", "4 SG\nsmoothing", "5 bone\nlength fix", "6 provided\nground"]
    draw_table(ax, list(step_metrics.values()), short, "Each step fixes its own problem")
    fig.tight_layout()
    steps_path = f"{OUT_DIR}/M_improve_09_steps.png"
    fig.savefig(steps_path, dpi=150)
    plt.close(fig)

    # 2) 최종 결과를 원본과 제공 방법과 이전 f3 결과와 비교한다
    fig, ax = plt.subplots(figsize=(12, 5.2))
    draw_table(ax, list(final_metrics.values()), list(final.keys()), "Final comparison: improved pipeline vs earlier results", highlight_last=True)
    fig.tight_layout()
    compare_path = f"{OUT_DIR}/M_improve_09_compare.png"
    fig.savefig(compare_path, dpi=150)
    plt.close(fig)

    # 숫자를 보고서와 PPT에 그대로 옮길 수 있도록 CSV로도 저장한다
    csv_path = f"{OUT_DIR}/M_improve_09_metrics.csv"
    with open(csv_path, "w", encoding="utf-8") as file:
        names = list(step_metrics.keys()) + ["Provided only", "f3 Ours + SG"]
        file.write("metric," + ",".join(names) + "\n")
        for key, label in METRICS:
            values = [step_metrics[n][key] for n in step_metrics] + [final_metrics["Provided only"][key], final_metrics["f3 Ours + SG"][key]]
            file.write(label + "," + ",".join(f"{v:.3f}" for v in values) + "\n")

    # Unity에서 바로 재생할 수 있도록 최종 결과를 수업 제공 CSV 형식으로 내보낸다
    # 모든 보정을 거친 결과라는 것이 이름에 드러나도록 best 라는 이름으로 저장한다
    best_npy = os.path.join(DATA_DIR, "best.npy")
    np.save(best_npy, improved)
    export_unity_csv(improved, BEST_CSV)
    # USAGI 캐릭터가 이 파일을 바로 읽도록 Unity CSV 폴더에도 같은 이름으로 넣어 둔다
    copy_to_unity(BEST_CSV)

    lines = []
    for key, label in METRICS:
        values = ", ".join(f"{name} {final_metrics[name][key]:.2f}" for name in final)
        lines.append(f"{label}: {values}")
    lines += [f"saved {steps_path}", f"saved {compare_path}", f"saved {csv_path}",
              f"saved {best_npy} and {BEST_CSV}"]
    save_result("M_improve_09_full_pipeline", lines)


if __name__ == "__main__":
    main()
