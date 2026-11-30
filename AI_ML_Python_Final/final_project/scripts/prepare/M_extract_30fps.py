###--------------------M10--------------------###
##중복 프레임을 뺀 30fps 영상에서 수업 제공 추출 함수로 3D 관절 좌표를 다시 뽑는 프로그램##

# 실행 예시: cd scripts/prepare 후 python M_extract_30fps.py
# 입력인 30fps 영상을 만들어야 하므로 같은 폴더의 M_make_30fps_video.py 를 먼저 실행한다
# 결과물: data/raw_keypoints/blackpink_dance_kp_30fps.npz
# 추출 방식이 원본과 같아야 비교가 공정하므로 p1의 함수와 MediaPipe 설정을 수정 없이 그대로 사용한다

import os
import sys

# 카테고리 폴더 안에 있으므로 두 단계 위가 프로젝트 루트다
SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SCRIPTS_DIR)
# 어느 폴더에서 실행해도 utils 와 수업 파일과 공통 도구를 찾도록 세 경로를 모두 넣는다
for path in (ROOT, SCRIPTS_DIR, os.path.join(SCRIPTS_DIR, "common")):
    if path not in sys.path:
        sys.path.insert(0, path)
from p1_create_raw_keypoints import extract_3d_keypoints, RAW_VIDEO_DIR, RAW_KEYPOINT_DIR

VIDEO_PATH = os.path.join(RAW_VIDEO_DIR, "blackpink_dance_30fps.mp4")
# 공통 설정의 NPZ_PATH 와 같은 이름으로 저장해야 다시 추출해도 다른 스크립트가 새 결과를 바로 읽는다
OUT_NAME = "blackpink_dance_kp_30fps"


def main():
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"run M_make_30fps_video.py first: {VIDEO_PATH}")
    # p1과 같은 폴더에 저장해야 수업 제공 p1_2 후처리 스크립트도 이 파일을 그대로 읽을 수 있다
    extract_3d_keypoints(VIDEO_PATH, RAW_KEYPOINT_DIR, OUT_NAME)


if __name__ == "__main__":
    main()
