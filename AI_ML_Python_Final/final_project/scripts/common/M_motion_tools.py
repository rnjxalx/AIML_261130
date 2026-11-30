###--------------------UTILS--------------------###
##기말 프로젝트 공통 도구: 모션 불러오기, 뼈대 정의, 품질 지표 계산##

import os
import shutil
import warnings

import numpy as np

# 모든 스크립트가 같은 입력과 프레임 속도를 쓰도록 실행 설정을 여기 한 곳에 모아 둔다
# 원본 60fps 파일은 같은 장면이 두 번씩 들어 있어서 중복을 뺀 30fps 영상을 기본 입력으로 쓴다
# common 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "blackpink_dance_30fps.mp4")
NPZ_PATH = os.path.join(ROOT, "data", "raw_keypoints", "blackpink_dance_kp_30fps.npz")
FPS = 30.0
# 816번 프레임부터는 페이드아웃으로 검은 화면이 되므로 0에서 815번 프레임까지만 분석한다
VALID_FRAMES = 816
# 중복 프레임 문제를 처음 발견한 원본 60fps 파일은 비교 그림을 그릴 때만 사용한다
ORIGINAL_VIDEO_PATH = os.path.join(ROOT, "data", "raw_videos", "blackpink_dance_60fps.mp4")

###--------------------OUTPUT PATHS--------------------###
##결과 그림과 Unity CSV를 저장할 위치와 이름##

# 제출용 결과를 HandIn 폴더에 모아 두기로 해서 그림과 표는 모두 HandIn/results 아래에 저장한다
# 프로젝트 루트에서 두 단계 위가 AIML 폴더이므로 파일 위치 기준으로 계산해야 다른 PC로 옮겨도 그대로 동작한다
AIML_DIR = os.path.dirname(os.path.dirname(ROOT))
RESULTS_DIR = os.path.join(AIML_DIR, "HandIn", "results")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

# Unity 세 캐릭터가 쓰는 CSV는 보정 단계가 이름에 드러나도록 세 가지 이름으로 통일한다
# raw_only 는 보정 없음 ground_only 는 create_height_corrected_target 지면 보정만 best 는 모든 보정을 적용한 결과다
RAW_ONLY_CSV = os.path.join(PROCESSED_DIR, "raw_only_unity.csv")
GROUND_ONLY_CSV = os.path.join(PROCESSED_DIR, "ground_only_unity.csv")
BEST_CSV = os.path.join(PROCESSED_DIR, "best_unity.csv")

# Inspector 에서 파일 이름만 고르면 바로 재생되도록 Unity 프로젝트 CSV 폴더에도 같은 이름으로 복사한다
UNITY_CSV_DIR = os.path.join(AIML_DIR, "AI_ML_Unity_Final", "UnityProject", "Assets", "Data", "CSV")

# BlazePose 33개 관절 중 보고서에서 자주 언급하는 관절 번호를 이름과 함께 모아 둔다
JOINT_NAMES = {
    0: "Nose", 11: "L shoulder", 12: "R shoulder", 13: "L elbow", 14: "R elbow",
    15: "L wrist", 16: "R wrist", 23: "L hip", 24: "R hip", 25: "L knee",
    26: "R knee", 27: "L ankle", 28: "R ankle", 29: "L heel", 30: "R heel",
    31: "L foot", 32: "R foot",
}

# 화면에 그릴 뼈대 연결 정보로 수업 제공 viser_test.py와 같은 구성을 사용한다
POSE_CONNECTIONS = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]

# 길이가 변하면 안 되는 팔다리 뼈를 부모 관절에서 자식 관절 순서로 적어 둔다
# 이 순서대로 길이를 고정해야 부모 위치가 먼저 정해진 뒤 자식 위치를 계산할 수 있다
LIMB_BONES = [
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]

BONE_NAMES = {
    (11, 13): "L upper arm", (13, 15): "L forearm",
    (12, 14): "R upper arm", (14, 16): "R forearm",
    (23, 25): "L thigh", (25, 27): "L shin",
    (24, 26): "R thigh", (26, 28): "R shin",
    (27, 29): "L heel", (29, 31): "L foot",
    (28, 30): "R heel", (30, 32): "R foot",
}

FOOT_JOINTS = [27, 28, 29, 30, 31, 32]

# 왼쪽과 오른쪽이 짝을 이루는 관절 번호로 좌우 뒤바뀜을 바로잡을 때 서로 맞바꾼다
LEFT_RIGHT_PAIRS = [
    (1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
    (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32),
]

# 뼈대를 그릴 때 왼쪽과 오른쪽을 다른 색으로 칠해야 좌우 뒤바뀜이 눈에 보인다
LEFT_JOINTS = [11, 13, 15, 23, 25, 27, 29, 31]


def load_timeline(npz_path, total_frames=None):
    """p1에서 저장한 npz를 원본 영상 프레임 축 위에 다시 펼친다"""
    rows = np.load(npz_path, allow_pickle=True)["data"].astype(float)

    # 포즈가 검출된 프레임 번호만 npz에 들어 있으므로 실제 번호를 그대로 사용한다
    frame_ids = np.unique(rows[:, 0]).astype(int)
    if total_frames is None:
        total_frames = frame_ids[-1] + 1

    # 검출이 실패한 프레임은 NaN으로 남겨 두어야 결측 구간이 그래프와 지표에 드러난다
    motion = np.full((total_frames, 33, 3), np.nan)
    visibility = np.full((total_frames, 33), np.nan)

    for frame in frame_ids:
        group = rows[rows[:, 0] == frame]
        group = group[np.argsort(group[:, 1])]
        motion[frame] = group[:, 2:5]
        visibility[frame] = group[:, 5]

    return motion, visibility, frame_ids


def bone_lengths(motion, bones=LIMB_BONES):
    """프레임마다 각 뼈의 길이를 계산해 (T, 뼈 개수) 배열로 돌려준다"""
    lengths = np.zeros((len(motion), len(bones)))
    for i, (parent, child) in enumerate(bones):
        lengths[:, i] = np.linalg.norm(motion[:, child] - motion[:, parent], axis=1)
    return lengths


def local_outliers(motion, window=5, threshold=0.15):
    """주변 프레임 중앙값에서 크게 벗어난 관절 위치를 튀는 값으로 표시한다"""
    # 춤 동작은 원래 빠르기 때문에 속도 대신 주변 프레임과의 차이로 판단해야 오검출이 적다
    half = window // 2
    padded = np.pad(motion, ((half, half), (0, 0), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    # 결측 프레임만 모인 구간은 NaN 경고가 나지만 결과가 NaN으로 남는 것이 의도이므로 경고를 숨긴다
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        local_median = np.nanmedian(windows, axis=-1)
    deviation = np.linalg.norm(motion - local_median, axis=2)
    return deviation > threshold, deviation


def torso_yaw(motion):
    """어깨선이 바라보는 수평 방향 각도를 구해 몸의 회전을 추적한다"""
    shoulder = motion[:, 12] - motion[:, 11]
    return np.degrees(np.arctan2(shoulder[:, 2], shoulder[:, 0]))


def yaw_jumps(motion, threshold=60.0):
    """한 프레임 만에 몸통 방향이 크게 바뀐 프레임을 찾는다"""
    # 실제 사람이 1/30초 만에 60도 이상 돌 수는 없으므로 좌우 뒤바뀜으로 판단한다
    yaw = torso_yaw(motion)
    change = np.abs((np.diff(yaw) + 180) % 360 - 180)
    return np.where(change > threshold)[0] + 1


def pick_flip_example(motion, flips):
    """몸통 방향이 뒤집혔다가 몇 프레임 뒤 원래대로 돌아오는 대표 구간을 고른다"""
    best = (flips[0], flips[1])
    best_size = -1.0
    yaw = torso_yaw(motion)
    for i in range(len(flips) - 1):
        start, end = flips[i], flips[i + 1]
        # 짧게 뒤집혔다 돌아오는 경우가 좌우 뒤바뀜 오류의 전형적인 모양이다
        if end - start > 6 or end - start < 2 or not np.isfinite(motion[start - 1:end + 1]).all():
            continue
        shoulder_y = (motion[start - 1, 11, 1] + motion[start - 1, 12, 1]) / 2
        hip_y = (motion[start - 1, 23, 1] + motion[start - 1, 24, 1]) / 2
        if shoulder_y - hip_y < 0.4:
            continue
        size = abs((yaw[start] - yaw[start - 1] + 180) % 360 - 180)
        if size > best_size:
            best_size = size
            best = (start, end)
    return best


def longest_missing_run(motion):
    """가장 길게 이어진 결측 구간의 시작과 끝 프레임을 찾는다"""
    missing = ~np.isfinite(motion).all(axis=(1, 2))
    best = (0, 0)
    start = None
    for t in range(len(missing) + 1):
        if t < len(missing) and missing[t]:
            if start is None:
                start = t
        elif start is not None:
            # 지금까지 찾은 구간보다 길면 대표 결측 구간으로 바꾼다
            if t - start > best[1] - best[0] + 1 or best == (0, 0):
                best = (start, t - 1)
            start = None
    return best


def quality_metrics(motion, fps):
    """후처리 전후를 같은 기준으로 비교하기 위한 품질 지표 묶음"""
    result = {}

    valid = np.isfinite(motion).all(axis=(1, 2))
    result["missing_frames"] = int((~valid).sum())

    # 가속도 크기는 떨림이 클수록 커지므로 지터의 대표 지표로 사용한다
    # 결측 프레임을 건너뛰는 차분은 NaN이 되어 평균에서 자동으로 빠진다
    acc = np.diff(motion, n=2, axis=0) * fps * fps
    acc_norm = np.linalg.norm(acc, axis=2)
    result["mean_acc"] = float(np.nanmean(acc_norm))

    # 저크는 가속도의 변화량이라 고주파 떨림에 더 민감하게 반응한다
    jerk = np.diff(motion, n=3, axis=0) * fps ** 3
    result["mean_jerk"] = float(np.nanmean(np.linalg.norm(jerk, axis=2)))

    # 주변 프레임보다 15cm 이상 혼자 벗어난 관절이 있는 프레임을 튐 프레임으로 센다
    outlier, _ = local_outliers(motion)
    result["spike_frames"] = int(outlier.any(axis=1).sum())

    # 뼈 길이의 변동계수가 0에 가까울수록 뼈가 늘었다 줄었다 하지 않는다는 뜻이다
    lengths = bone_lengths(motion)
    cv = np.nanstd(lengths, axis=0) / np.nanmean(lengths, axis=0)
    result["bone_cv_percent"] = float(np.nanmean(cv) * 100)

    # 좌우 관절이 뒤바뀌면 몸통 방향이 순간적으로 뒤집히므로 그 횟수를 센다
    result["lr_flip_jumps"] = int(len(yaw_jumps(motion)))

    # 골반 높이의 가속도는 몸 전체가 위아래로 덜덜 떨리는 정도를 보여준다
    # 지면 보정은 발의 떨림을 몸 전체 높이로 옮길 수 있어서 따로 확인한다
    root_y = (motion[:, 23, 1] + motion[:, 24, 1]) / 2
    result["root_y_acc"] = float(np.nanmean(np.abs(np.diff(root_y, n=2))) * fps * fps)

    # 발이 지면 아래로 내려간 비율은 지면 보정이 제대로 되었는지 확인하는 지표이다
    # 원본은 골반이 원점이라 발이 항상 음수 높이에 있으므로 보정 전 값은 의미가 없다
    # 결측 프레임만 모인 구간은 NaN 경고가 나지만 결과가 NaN으로 남는 것이 의도이므로 경고를 숨긴다
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lowest_foot = np.nanmin(motion[:, FOOT_JOINTS, 1], axis=1)
    valid_foot = np.isfinite(lowest_foot)
    result["below_ground_percent"] = float(np.mean(lowest_foot[valid_foot] < -0.01) * 100)

    return result


def copy_to_unity(path):
    """저장한 CSV를 Unity 프로젝트 CSV 폴더에 같은 이름으로 복사한다"""
    # Unity 폴더가 없는 다른 PC 에서도 CSV 는 만들어지도록 폴더가 있을 때만 복사한다
    if not os.path.isdir(UNITY_CSV_DIR):
        print(f"Unity folder not found: {UNITY_CSV_DIR}")
        return None
    unity_path = os.path.join(UNITY_CSV_DIR, os.path.basename(path))
    shutil.copyfile(path, unity_path)
    print(f"copied {unity_path}")
    return unity_path


###--------------------SHARED CHECKS--------------------###
##여러 스크립트가 같이 쓰는 영상 중복 검사와 지면 보정 자르기 비율 계산##

def video_frame_change(path, count):
    """연속한 두 영상 프레임의 밝기 차이로 같은 장면이 반복되는지 확인한다"""
    # 영상을 다루는 스크립트에서만 필요하므로 opencv 는 이 함수를 부를 때 불러온다
    import cv2

    cap = cv2.VideoCapture(path)
    changes = []
    previous = None
    for i in range(count):
        ok, image = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(float)
        if previous is not None:
            changes.append(np.abs(gray - previous).mean())
        previous = gray
    cap.release()
    return np.array(changes)


def count_clamped(raw, provided):
    """수업 제공 방법의 0 이하 자르기 때문에 위치가 바뀐 관절 값의 비율을 센다"""
    valid = np.isfinite(raw).all(axis=(1, 2))
    foot_y = np.minimum(raw[valid, 31, 1], raw[valid, 32, 1])
    shifted = raw[valid, :, 1] - foot_y[:, None]
    # 자르기 전 높이가 음수였던 관절은 자르면서 실제 위치를 잃어버린 관절이다
    return float(np.mean(shifted < 0) * 100), float(np.mean((shifted < 0).any(axis=1)) * 100)
