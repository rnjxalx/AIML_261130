###--------------------M_POST_PROCESSING--------------------###
##수업 제공 후처리와 추가 후처리를 원본 모션 데이터에 적용하는 프로그램##

# 실행 예시: cd scripts/improve 후 python M_post_processing.py
# 결과물: data/processed/final_*.npy 와 Unity용 final_provided_unity.csv 와 final_ours_unity.csv
# 처음 만든 후처리라서 이후 M_improve 스크립트가 여기 함수를 불러 쓰고 결과 표에서는 첫 시도로 비교한다
#
# 만드는 결과는 네 가지이다
#   raw        : MediaPipe 원본 그대로
#   provided   : 원본에 수업 제공 지면 높이 보정만 적용
#   ours_sg    : 좌우 뒤바뀜 수정, 튐 제거, 결측 보간, Savitzky-Golay 스무딩, 뼈 길이 고정 후 수업 제공 보정
#   ours_euro  : 위와 같지만 스무딩만 One Euro 필터로 바꾼 결과

import os
import sys
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

# improve 폴더 안에 있으므로 한 단계 위가 scripts 이고 두 단계 위가 프로젝트 루트다
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SCRIPT_DIR)
# 수업 제공 파일은 scripts 에 있고 공통 도구는 scripts/common 에 있어서 두 폴더를 모두 경로에 넣어야 불러올 수 있다
for path in (ROOT, SCRIPT_DIR, os.path.join(SCRIPT_DIR, "common")):
    if path not in sys.path:
        sys.path.insert(0, path)

from M_motion_tools import PROCESSED_DIR, NPZ_PATH, FPS, VALID_FRAMES, VIDEO_PATH, load_timeline, local_outliers, bone_lengths, LIMB_BONES, LEFT_RIGHT_PAIRS
# 수업에서 제공한 후처리 함수와 Unity 내보내기 함수를 수정 없이 그대로 가져와 사용한다
from p1_2_post_processing import create_height_corrected_target, export_unity_csv

OUT_DIR = PROCESSED_DIR

# 스무딩 창 크기는 30fps에서 9프레임인 0.3초 분량으로 정했다
# 7프레임은 튐이 남고 11프레임은 춤의 빠른 박자까지 뭉개져서 그 사이 값을 골랐다
SG_WINDOW = 9
SG_ORDER = 3

os.makedirs(OUT_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def fix_left_right_swap(motion):
    """직전 프레임과 비교해 좌우가 뒤바뀐 프레임을 다시 맞바꾼다"""
    fixed = motion.copy()
    # 상체와 하체는 따로 뒤바뀌는 경우가 있어서 두 묶음으로 나누어 검사한다
    groups = [LEFT_RIGHT_PAIRS[:11], LEFT_RIGHT_PAIRS[11:]]
    swap_count = 0
    previous = None

    for t in range(len(fixed)):
        if not np.isfinite(fixed[t]).all():
            continue
        if previous is None:
            previous = fixed[t].copy()
            continue

        for pairs in groups:
            left = [a for a, b in pairs]
            right = [b for a, b in pairs]
            # 그대로 두었을 때와 좌우를 바꿨을 때 중 직전 자세와 더 가까운 쪽을 고른다
            keep_error = np.linalg.norm(fixed[t, left] - previous[left]) + np.linalg.norm(fixed[t, right] - previous[right])
            swap_error = np.linalg.norm(fixed[t, right] - previous[left]) + np.linalg.norm(fixed[t, left] - previous[right])
            # 바꾼 쪽이 확실히 더 가까울 때만 바꿔야 정상 프레임을 잘못 건드리지 않는다
            if swap_error < keep_error * 0.6:
                temp = fixed[t, left].copy()
                fixed[t, left] = fixed[t, right]
                fixed[t, right] = temp
                swap_count += 1

        previous = fixed[t].copy()

    return fixed, swap_count


def remove_outliers(motion):
    """주변 프레임과 동떨어진 관절 값을 NaN으로 지워 보간 대상으로 만든다"""
    cleaned = motion.copy()
    outlier, _ = local_outliers(cleaned)
    cleaned[outlier] = np.nan
    return cleaned, int(outlier.sum())


def fill_missing(motion):
    """NaN으로 비어 있는 값을 앞뒤 정상 값으로 부드럽게 채운다"""
    filled = motion.copy()
    times = np.arange(len(motion))
    for joint in range(33):
        for axis in range(3):
            values = filled[:, joint, axis]
            known = np.isfinite(values)
            # PCHIP 보간은 일반 3차 보간과 달리 값이 튀어 오르는 오버슈트가 없어 관절 궤적에 안전하다
            curve = PchipInterpolator(times[known], values[known], extrapolate=True)
            values[~known] = curve(times[~known])
    return filled


def smooth_savgol(motion):
    """Savitzky-Golay 필터로 떨림을 줄인다"""
    # 다항식 근사 방식이라 단순 평균보다 동작의 꼭짓점이 덜 뭉개진다
    return savgol_filter(motion, SG_WINDOW, SG_ORDER, axis=0, mode="interp")


def smooth_one_euro(motion, min_cutoff=1.5, beta=0.3, d_cutoff=1.0):
    """One Euro 필터로 느린 구간은 강하게 빠른 구간은 약하게 스무딩한다"""
    dt = 1.0 / FPS

    def alpha(cutoff):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    result = np.zeros_like(motion)
    result[0] = motion[0]
    speed = np.zeros_like(motion[0])

    for t in range(1, len(motion)):
        # 속도를 먼저 부드럽게 구해야 순간적인 떨림이 차단 주파수를 흔들지 않는다
        raw_speed = (motion[t] - result[t - 1]) / dt
        a_d = alpha(d_cutoff)
        speed = a_d * raw_speed + (1 - a_d) * speed

        # 빠르게 움직일수록 차단 주파수를 올려 지연 없이 따라가게 한다
        cutoff = min_cutoff + beta * np.abs(speed)
        a = alpha(cutoff)
        result[t] = a * motion[t] + (1 - a) * result[t - 1]

    return result


def fix_bone_lengths(motion):
    """모든 프레임에서 팔다리 뼈 길이를 중앙값 길이로 고정한다"""
    fixed = motion.copy()
    # 중앙값은 튐 값에 영향을 덜 받아서 그 사람의 실제 뼈 길이에 가장 가깝다
    target = np.median(bone_lengths(motion), axis=0)

    # LIMB_BONES가 부모에서 자식 순서라서 앞에서 고친 위치를 기준으로 다음 뼈를 고칠 수 있다
    for i, (parent, child) in enumerate(LIMB_BONES):
        direction = fixed[:, child] - fixed[:, parent]
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        length[length < 1e-6] = 1e-6
        # 뼈의 방향은 그대로 두고 길이만 바꾸기 때문에 자세는 유지된다
        new_child = fixed[:, parent] + direction / length * target[i]
        shift = new_child - fixed[:, child]

        # 자식 관절을 옮긴 만큼 그 아래에 달린 관절도 함께 옮겨야 다음 뼈 길이가 바뀌지 않는다
        moved = [child]
        for parent2, child2 in LIMB_BONES[i + 1:]:
            if parent2 in moved:
                moved.append(child2)
        for joint in moved:
            fixed[:, joint] += shift

    return fixed


def run_ours(raw, smoother):
    """추가 후처리를 정해진 순서대로 적용한 뒤 마지막에 수업 제공 보정을 적용한다"""
    # 좌우를 먼저 바로잡아야 이후 튐 검출에서 정상 관절이 오류로 지워지지 않는다
    step, swaps = fix_left_right_swap(raw)
    step, outliers = remove_outliers(step)
    step = fill_missing(step)
    step = smoother(step)
    step = fix_bone_lengths(step)
    # 지면 보정은 발 높이에 맞춰 몸 전체를 옮기므로 발이 안정된 마지막 단계에 적용한다
    final = create_height_corrected_target(step)
    return final, swaps, outliers


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    # 수업 제공 방법은 결측 프레임이 빠진 배열을 그대로 받으므로 검출된 프레임만 넣는다
    provided = np.full_like(raw, np.nan)
    provided[frame_ids] = create_height_corrected_target(raw[frame_ids])

    ours_sg, swaps, outliers = run_ours(raw, smooth_savgol)
    ours_euro, _, _ = run_ours(raw, smooth_one_euro)

    print(f"left/right swaps fixed: {swaps} body-part groups")
    print(f"outlier joint values removed: {outliers}")
    print(f"missing frames filled: {VALID_FRAMES - len(frame_ids)}")

    results = {"raw": raw, "provided": provided, "ours_sg": ours_sg, "ours_euro": ours_euro}
    for name, motion in results.items():
        path = os.path.join(OUT_DIR, f"final_{name}.npy")
        np.save(path, motion)
        print(f"saved {path}")

    # Unity에서 재생할 수 있도록 최종 결과를 수업 제공 CSV 형식으로 내보낸다
    export_unity_csv(provided[frame_ids], os.path.join(OUT_DIR, "final_provided_unity.csv"))
    export_unity_csv(ours_sg, os.path.join(OUT_DIR, "final_ours_unity.csv"))


if __name__ == "__main__":
    main()
