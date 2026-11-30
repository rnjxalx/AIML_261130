###--------------------I06--------------------###
##관절 떨림을 Savitzky-Golay 필터와 One Euro 필터로 줄이고 두 방법을 비교하는 프로그램##

# 실행 예시: python M_improve_06_jitter.py
# 결과물: HandIn/results/improve/M_improve_06_jitter.png 와 M_improve_06_jitter.txt
#
# 떨림은 사람이 거의 만들 수 없는 높은 주파수 성분이므로 6Hz 이상 성분이 얼마나 줄었는지와 가속도와 저크로 효과를 잰다
# 스무딩은 동작을 늦게 따라가게 만들 수 있어서 출력이 입력보다 몇 프레임 늦는지도 함께 잰다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, JOINT_NAMES
from M_post_processing import fill_missing, smooth_savgol, smooth_one_euro
from M_improve_03_lr_swap import fix_swap_viterbi
from M_improve_05_visibility import remove_outliers_visibility

NOISE_FREQ = 6.0
EXAMPLE_JOINT = 25
START, END = 70, 130
MAX_LAG = 5

warnings.filterwarnings("ignore", category=RuntimeWarning)


def high_freq_share(motion):
    """모든 관절과 축의 주파수 성분 중 6Hz 이상이 차지하는 비율을 구한다"""
    signal = motion - motion.mean(axis=0)
    spectrum = np.abs(np.fft.rfft(signal, axis=0))
    freqs = np.fft.rfftfreq(len(motion), 1 / FPS)
    # 0Hz 성분은 평균 위치라서 떨림과 관계가 없으므로 비율 계산에서 뺀다
    total = spectrum[1:].sum()
    high = spectrum[freqs > NOISE_FREQ].sum()
    return float(high / total * 100), freqs, spectrum.mean(axis=(1, 2))


def jitter_numbers(motion):
    """떨림의 세기를 평균 가속도와 평균 저크로 나타낸다"""
    acc = np.linalg.norm(np.diff(motion, n=2, axis=0), axis=2) * FPS ** 2
    jerk = np.linalg.norm(np.diff(motion, n=3, axis=0), axis=2) * FPS ** 3
    return float(acc.mean()), float(jerk.mean())


def delay_frames(smoothed, original):
    """출력 속도와 입력 속도가 가장 잘 겹치는 시간 차이로 스무딩 지연을 구한다"""
    # 위치를 그대로 비교하면 느린 큰 움직임이 결과를 지배해서 속도끼리 비교한다
    a = np.diff(original, axis=0).reshape(len(original) - 1, -1)
    b = np.diff(smoothed, axis=0).reshape(len(smoothed) - 1, -1)
    scores = []
    for lag in range(MAX_LAG + 1):
        scores.append(np.sum(a[:len(a) - lag] * b[lag:]))
    return int(np.argmax(scores))


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    swapped, _ = fix_swap_viterbi(raw)
    cleaned, _ = remove_outliers_visibility(swapped, visibility)
    filled = fill_missing(cleaned)

    results = {"input": filled, "Savitzky-Golay": smooth_savgol(filled), "One Euro": smooth_one_euro(filled)}
    colors = {"input": COLORS["before"], "Savitzky-Golay": COLORS["after"], "One Euro": COLORS["alt"]}

    numbers = {}
    for name, motion in results.items():
        share, freqs, spectrum = high_freq_share(motion)
        acc, jerk = jitter_numbers(motion)
        numbers[name] = {"share": share, "freqs": freqs, "spectrum": spectrum, "acc": acc, "jerk": jerk,
                         "delay": delay_frames(motion, filled)}

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # 1) 무릎 x 좌표를 확대해 톱니 모양이 매끈한 곡선으로 바뀌었는지 본다
    ax = axes[0, 0]
    frames = np.arange(START, END)
    for name, motion in results.items():
        style = {"marker": "o", "ms": 3, "lw": 1} if name == "input" else {"lw": 2}
        ax.plot(frames, motion[START:END, EXAMPLE_JOINT, 0], color=colors[name], label=name, **style)
    ax.set_xlabel("frame")
    ax.set_ylabel("x (m)")
    ax.set_title(f"{JOINT_NAMES[EXAMPLE_JOINT]} x zoom: saw-tooth becomes smooth")
    ax.legend(fontsize=8)

    # 2) 평균 주파수 스펙트럼을 겹쳐 6Hz 이상 성분만 줄었는지 확인한다
    ax = axes[0, 1]
    for name in results:
        ax.semilogy(numbers[name]["freqs"][1:], numbers[name]["spectrum"][1:], color=colors[name], lw=1,
                    label=f"{name}: {numbers[name]['share']:.1f} % above 6 Hz")
    ax.axvspan(NOISE_FREQ, FPS / 2, color=COLORS["bad"], alpha=0.1)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("mean amplitude")
    ax.set_title("Spectrum: noise band above 6 Hz is cut")
    ax.legend(fontsize=8)

    # 3) 가속도와 저크를 막대로 비교해 떨림이 얼마나 줄었는지 숫자로 보여준다
    ax = axes[1, 0]
    names = list(results.keys())
    x = np.arange(len(names))
    acc_values = [numbers[n]["acc"] for n in names]
    bars = ax.bar(x, acc_values, color=[colors[n] for n in names])
    for bar, n in zip(bars, names):
        ax.text(bar.get_x() + bar.get_width() / 2, numbers[n]["acc"], f"acc {numbers[n]['acc']:.1f}\njerk {numbers[n]['jerk']:.0f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, max(acc_values) * 1.3)
    ax.set_ylabel("mean acceleration (m/s^2)")
    ax.set_title("Jitter strength")

    # 4) 지연 프레임 수를 비교해 실시간용 필터가 동작을 늦게 따라오는지 확인한다
    ax = axes[1, 1]
    delays = [numbers[n]["delay"] for n in names[1:]]
    bars = ax.bar(names[1:], delays, color=[colors[n] for n in names[1:]])
    for bar, value in zip(bars, delays):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value} frame = {value / FPS * 1000:.0f} ms", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, MAX_LAG)
    ax.set_ylabel("delay (frames)")
    ax.set_title("Delay: SG looks both ways so it has none")

    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = f"{OUT_DIR}/M_improve_06_jitter.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    lines = []
    for name in names:
        n = numbers[name]
        lines.append(f"{name}: mean acc {n['acc']:.1f} m/s^2, mean jerk {n['jerk']:.0f} m/s^3, above 6 Hz {n['share']:.1f} %, delay {n['delay']} frames")
    lines.append(f"saved {out_path}")
    save_result("M_improve_06_jitter", lines)


if __name__ == "__main__":
    main()
