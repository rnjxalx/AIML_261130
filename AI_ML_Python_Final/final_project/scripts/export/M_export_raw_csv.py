###--------------------M_EXPORT_RAW--------------------###
##지면 보정도 하지 않은 MediaPipe 추출값 그대로를 Unity CSV로 저장하는 프로그램##

# 실행 예시: cd scripts/export 후 python M_export_raw_csv.py
# 결과물: data/processed/raw_only_unity.csv 와 Unity 프로젝트 Assets/Data/CSV/raw_only_unity.csv
#
# 예전 compare_raw_unity.csv 는 export_unity_csv 로 저장해서 visibility 가 모두 1.0 으로 바뀌어 있어 이 파일로 대신한다
# 아무 처리도 하지 않은 출발점을 보여 주려고 p1_2_post_processing 을 쓰지 않고 npz 를 직접 읽어 저장한다
# Unity 로더는 frame 번호로 사전을 만든 뒤 0부터 개수만큼 차례로 꺼내므로 번호가 하나라도 비면 재생이 멈춘다
# 그래서 결측 프레임을 빼는 선택지는 두지 않고 항상 0에서 815번까지 816프레임을 채운다

import os
import sys

import numpy as np

# 카테고리 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SCRIPTS_DIR)
# 어느 폴더에서 실행해도 utils 와 수업 파일과 공통 도구를 찾도록 세 경로를 모두 넣는다
for path in (ROOT, SCRIPTS_DIR, os.path.join(SCRIPTS_DIR, "common")):
    if path not in sys.path:
        sys.path.insert(0, path)

from M_motion_tools import NPZ_PATH, VALID_FRAMES, RAW_ONLY_CSV, copy_to_unity

# 세 CSV 이름을 공통 도구 한 곳에서 정해 두어야 Unity 쪽 이름과 어긋나지 않는다
OUT_PATH = RAW_ONLY_CSV
N_JOINTS = 33


def load_rows():
    """npz 의 검출 결과를 프레임별 33관절 배열로 펼친다"""
    rows = np.load(NPZ_PATH, allow_pickle=True)["data"].astype(float)

    # 위치와 visibility 를 함께 담아 두어야 저장할 때 추출값을 하나도 바꾸지 않고 그대로 쓸 수 있다
    values = np.full((VALID_FRAMES, N_JOINTS, 4), np.nan)
    frame_ids = np.unique(rows[:, 0]).astype(int)
    # 페이드아웃 이후 프레임은 분석 구간 밖이므로 저장하지 않는다
    frame_ids = frame_ids[frame_ids < VALID_FRAMES]
    for frame in frame_ids:
        group = rows[rows[:, 0] == frame]
        group = group[np.argsort(group[:, 1])]
        values[frame] = group[:, 2:6]
    return values, frame_ids


def hold_missing(values):
    """검출이 실패한 프레임에 직전 검출 자세를 복사하고 visibility 를 0으로 표시한다"""
    # 보간을 하면 그것 자체가 후처리가 되므로 마지막 자세를 그대로 유지만 한다
    held = values.copy()
    valid = np.isfinite(held).all(axis=(1, 2))
    first = int(np.argmax(valid))
    # 맨 앞 프레임이 비어 있으면 앞선 자세가 없으니 첫 검출 자세를 앞으로 당겨 쓴다
    held[:first] = held[first]
    for t in range(first + 1, len(held)):
        if not valid[t]:
            held[t] = held[t - 1]
    # 복사한 자세가 실제 검출값처럼 보이지 않도록 결측 프레임은 visibility 를 0으로 남긴다
    held[~valid, :, 3] = 0.0
    return held, np.flatnonzero(~valid)


def save_csv(values, path):
    """Unity 로더가 읽는 frame,landmark,x,y,z,visibility 형식으로 저장한다"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frames = np.repeat(np.arange(len(values)), N_JOINTS)
    joints = np.tile(np.arange(N_JOINTS), len(values))
    # float32 로 나온 추출값을 반올림 없이 남기려고 repr 수준 자릿수로 적는다
    with open(path, "w", newline="") as f:
        f.write("frame,landmark,x,y,z,visibility\n")
        flat = values.reshape(-1, 4)
        for frame, joint, (x, y, z, vis) in zip(frames, joints, flat):
            f.write(f"{frame},{joint},{float(x)!r},{float(y)!r},{float(z)!r},{float(vis)!r}\n")


def main():
    values, frame_ids = load_rows()
    held, missing = hold_missing(values)
    save_csv(held, OUT_PATH)
    print(f"frames: {len(held)} detected: {len(frame_ids)} missing: {missing.tolist()}")
    print(f"saved {OUT_PATH}")

    # 세 캐릭터 장면의 CSV 폴더에 같이 넣어 두어야 Inspector 에서 파일 이름만 바꿔 바로 쓸 수 있다
    copy_to_unity(OUT_PATH)


if __name__ == "__main__":
    main()
