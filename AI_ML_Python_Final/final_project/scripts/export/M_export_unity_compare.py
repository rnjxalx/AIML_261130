###--------------------M_export_unity_compare--------------------###
##Unity 세 캐릭터 비교 장면에 쓸 지면 보정만 한 CSV를 만드는 프로그램##

# 실행 예시: cd scripts/export 후 python M_export_unity_compare.py
# 결과물: data/processed/ground_only_unity.csv 와 Unity 프로젝트 Assets/Data/CSV/ground_only_unity.csv
#
# 세 캐릭터가 벽 영상과 같은 프레임을 동시에 보여 주려면 개선 결과 best_unity.csv 와 똑같이 816프레임이어야 한다
# 보정 전 CSV 는 실제 visibility 를 남기는 M_export_raw_csv.py 의 raw_only_unity.csv 로 대신해서 여기서는 만들지 않는다
# final_provided_unity.csv 는 검출된 810프레임만 담고 있어 중간부터 영상과 어긋나므로 새로 만든다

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

from M_motion_tools import NPZ_PATH, VALID_FRAMES, GROUND_ONLY_CSV, load_timeline, copy_to_unity
# 개선 결과와 좌표계와 저장 형식이 같아야 하므로 수업 제공 함수를 수정 없이 그대로 쓴다
from p1_2_post_processing import create_height_corrected_target, export_unity_csv



def hold_previous(motion):
    """검출이 실패한 프레임을 직전 검출 자세로 채운다"""
    # 보간을 하면 그것 자체가 후처리가 되므로 실시간 재생기처럼 마지막 자세를 그대로 유지만 한다
    held = motion.copy()
    valid = np.isfinite(held).all(axis=(1, 2))
    first = int(np.argmax(valid))
    # 맨 앞 프레임이 비어 있으면 앞선 자세가 없으니 첫 검출 자세를 앞으로 당겨 쓴다
    held[:first] = held[first]
    for t in range(first + 1, len(held)):
        if not valid[t]:
            held[t] = held[t - 1]
    return held, int((~valid).sum())


def main():
    raw, _, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)

    # f3 와 똑같이 검출된 프레임에만 제공 보정을 적용해야 발표에서 말한 제공 방법 결과와 같아진다
    provided = np.full_like(raw, np.nan)
    provided[frame_ids] = create_height_corrected_target(raw[frame_ids])

    provided_held, missing = hold_previous(provided)
    export_unity_csv(provided_held, GROUND_ONLY_CSV)

    print(f"frames: {len(provided_held)} held frames: {missing}")
    print(f"saved {GROUND_ONLY_CSV}")
    # HACHI 캐릭터가 이 파일을 바로 읽도록 Unity CSV 폴더에도 같은 이름으로 넣어 둔다
    copy_to_unity(GROUND_ONLY_CSV)


if __name__ == "__main__":
    main()
