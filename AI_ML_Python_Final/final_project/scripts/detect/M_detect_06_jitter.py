###--------------------M06--------------------###
##관절 위치의 가속도와 주파수 성분으로 떨림을 찾아 보여주는 프로그램##

# 실행 예시: cd scripts/detect 후 python M_detect_06_jitter.py
# 결과물: HandIn/results/detect/M06_jitter.png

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
# 결측이 없고 움직임이 많은 구간에서 무릎을 보면 떨림이 잘 드러난다
JOINT = 25
START, END = 70, 130

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def main():
    motion, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    frames = np.arange(START, END)
    position = motion[START:END, JOINT, 0]

    # 위치를 두 번 차분하면 가속도가 된다
    # 부드러운 동작은 가속도가 작고 떨림은 프레임마다 방향이 바뀌므로 가속도가 크게 튄다
    acc = np.diff(motion, n=2, axis=0) * FPS * FPS
    acc_norm = np.linalg.norm(acc[:, JOINT], axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9))

    # 1) 위치를 점으로 찍어 확대하면 매끈한 곡선이 아니라 계단과 톱니 모양임을 볼 수 있다
    axes[0].plot(frames, position, color="#2563a6", marker="o", ms=3, lw=1)
    axes[0].set_xlabel("frame")
    axes[0].set_ylabel("x (m)")
    axes[0].set_title(f"{JOINT_NAMES[JOINT]} x position zoom: stair-step and saw-tooth shape = jitter")

    # 2) 같은 구간의 가속도 크기로 떨림의 세기를 숫자로 확인한다
    axes[1].plot(frames[1:-1], acc_norm[START:END - 2], color="#d62728", lw=1)
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("acceleration (m/s^2)")
    axes[1].set_title(f"Acceleration magnitude (whole-video mean over all joints: {np.nanmean(np.linalg.norm(acc, axis=2)):.0f} m/s^2)")

    # 3) 주파수 분석을 하면 사람 동작이 거의 없는 높은 주파수에 에너지가 남아 있는지 볼 수 있다
    # 결측 구간이 없는 가장 긴 구간만 써야 FFT 계산이 NaN 없이 가능하다
    valid = np.isfinite(motion[:, JOINT, 0])
    best_start, best_length, run_start = 0, 0, None
    for t in range(VALID_FRAMES + 1):
        if t < VALID_FRAMES and valid[t]:
            if run_start is None:
                run_start = t
        elif run_start is not None:
            if t - run_start > best_length:
                best_start, best_length = run_start, t - run_start
            run_start = None
    signal = motion[best_start:best_start + best_length, JOINT, 0]
    signal = signal - np.mean(signal)
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(len(signal), 1 / FPS)
    # 0Hz 성분은 평균 위치라서 떨림과 관계가 없으므로 그래프에서 뺀다
    axes[2].semilogy(freqs[1:], spectrum[1:], color="#6b7280", lw=0.8)
    axes[2].axvspan(6, FPS / 2, color="#d62728", alpha=0.12, label="above 6 Hz: mostly noise for human motion")
    axes[2].set_xlabel("frequency (Hz)")
    axes[2].set_ylabel("amplitude")
    axes[2].set_title(f"Frequency spectrum of {JOINT_NAMES[JOINT]} x (frames {best_start}-{best_start + best_length - 1})")
    axes[2].legend(loc="upper right", fontsize=8)

    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "M06_jitter.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    high = spectrum[freqs > 6].sum() / spectrum.sum() * 100
    print(f"share of spectrum above 6 Hz: {high:.1f} %")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
