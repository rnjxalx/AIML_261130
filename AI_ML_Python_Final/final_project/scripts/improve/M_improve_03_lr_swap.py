###--------------------I03--------------------###
##좌우 관절 뒤바뀜을 영상 전체를 한 번에 보고 바로잡는 프로그램##

# 실행 예시: python M_improve_03_lr_swap.py
# 결과물: HandIn/results/improve/M_improve_03_lr_swap.png 와 M_improve_03_lr_swap.txt
#
# f3의 방식은 직전 프레임 하나만 보고 맞바꿀지 정해서 뒤바뀜이 길게 이어지면 뒤바뀐 쪽을 따라가 버린다
# 여기서는 프레임마다 그대로 둠과 맞바꿈 두 가지 선택지를 두고 영상 전체에서 움직임이 가장 매끄러운 선택 순서를 고른다
# 가능한 모든 순서를 다 비교하면 2의 810제곱 가지라 계산할 수 없어서 동적 계획법인 Viterbi 방식으로 구한다

import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from M_improve_common import OUT_DIR, COLORS, draw_skeleton, read_video_frame, save_result
from M_motion_tools import NPZ_PATH, FPS, VALID_FRAMES, load_timeline, torso_yaw, yaw_jumps, LEFT_RIGHT_PAIRS
from M_post_processing import fix_left_right_swap

# 맞바꾼 프레임마다 더하는 작은 비용으로 판단이 애매할 때는 MediaPipe 결과를 그대로 믿게 만든다
# 0.02와 0.05에서 결과가 같고 0.1부터는 실제 뒤바뀜을 놓치기 시작해서 0.05로 정했다
SWAP_PENALTY = 0.05
# 상체와 하체가 90도 넘게 반대로 돌아간 자세에 주는 큰 비용으로 상체만 고치고 하체는 뒤바뀐 채 남는 결과를 막는다
TWIST_PENALTY = 3.0
# 영상을 직접 확인했을 때 무용수가 계속 카메라를 등지고 있는 구간이다
CHECK_START, CHECK_END = 499, 522
EXAMPLE_FRAME = 515

warnings.filterwarnings("ignore", category=RuntimeWarning)


def hip_yaw(motion):
    """골반선이 바라보는 수평 방향 각도를 구해 하체가 어느 쪽을 보는지 확인한다"""
    hip = motion[:, 24] - motion[:, 23]
    return np.degrees(np.arctan2(hip[:, 2], hip[:, 0]))


def twist_angle(motion):
    """어깨선과 골반선의 방향 차이를 구해 상체와 하체가 서로 반대로 돌아갔는지 확인한다"""
    return np.abs((torso_yaw(motion) - hip_yaw(motion) + 180) % 360 - 180)


def fix_swap_viterbi(motion, penalty=SWAP_PENALTY):
    """영상 전체에서 프레임 사이 움직임의 합이 가장 작아지도록 좌우 맞바꿈 여부를 정한다"""
    fixed = motion.copy()
    # 결측 프레임은 비교할 자세가 없으므로 검출된 프레임끼리만 이어서 계산한다
    valid = np.where(np.isfinite(motion).all(axis=(1, 2)))[0]

    # 상체와 하체는 따로 뒤바뀌는 경우가 있어서 각각 그대로 둔 순서와 맞바꾼 순서를 준비한다
    orders = []
    for pairs in (LEFT_RIGHT_PAIRS[:11], LEFT_RIGHT_PAIRS[11:]):
        left = [a for a, b in pairs]
        right = [b for a, b in pairs]
        orders.append((left + right, right + left))
    # options에는 부위마다 프레임별로 그대로 둔 자세와 좌우를 맞바꾼 자세를 나란히 담는다
    options = []
    for keep_order, swap_order in orders:
        options.append(np.stack([motion[valid][:, keep_order], motion[valid][:, swap_order]], axis=1))

    # 한 프레임의 선택지는 상체와 하체 각각의 맞바꿈 여부를 묶은 네 가지이다
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    twist = twist_angle(motion)[valid]

    def own_cost(k, upper, lower):
        """맞바꾼 부위 수만큼의 작은 비용과 상체 하체가 반대로 돌아간 자세의 큰 비용을 더한다"""
        # 한쪽만 맞바꾸면 어깨선이 180도 돌아가므로 그만큼 비틀림 각도가 바뀐다
        angle = twist[k]
        if upper != lower:
            angle = 180 - angle
        cost = penalty * (upper + lower)
        # 사람의 허리는 90도 넘게 비틀 수 없으므로 그런 자세가 되는 선택은 거의 고르지 않게 한다
        if angle > 90:
            cost += TWIST_PENALTY
        return cost

    count = len(valid)
    # total_cost는 각 프레임까지 각 선택으로 왔을 때의 최소 누적 비용이고 came_from은 그때 직전 선택이다
    total_cost = np.zeros((count, 4))
    came_from = np.zeros((count, 4), dtype=int)
    for i, (upper, lower) in enumerate(states):
        total_cost[0, i] = own_cost(0, upper, lower)

    for k in range(1, count):
        for i, (upper, lower) in enumerate(states):
            candidate = np.zeros(4)
            for j, (prev_upper, prev_lower) in enumerate(states):
                # 직전 프레임의 선택에서 지금 선택으로 넘어올 때 관절이 움직인 거리를 비용으로 본다
                # 사람은 1/30초에 몸을 반대로 돌릴 수 없으므로 거리가 작을수록 그럴듯한 연결이다
                move_upper = np.linalg.norm(options[0][k, upper] - options[0][k - 1, prev_upper], axis=1).sum()
                move_lower = np.linalg.norm(options[1][k, lower] - options[1][k - 1, prev_lower], axis=1).sum()
                candidate[j] = total_cost[k - 1, j] + move_upper + move_lower
            came_from[k, i] = int(np.argmin(candidate))
            total_cost[k, i] = candidate.min() + own_cost(k, upper, lower)

    # 마지막 프레임에서 비용이 가장 작은 선택부터 거꾸로 따라가면 전체 최적 순서가 나온다
    choice = np.zeros(count, dtype=int)
    choice[-1] = int(np.argmin(total_cost[-1]))
    for k in range(count - 1, 0, -1):
        choice[k - 1] = came_from[k, choice[k]]

    swap_count = 0
    for k in range(count):
        frame = valid[k]
        for part in range(2):
            if states[choice[k]][part] == 1:
                keep_order, swap_order = orders[part]
                fixed[frame, keep_order] = motion[frame, swap_order]
                swap_count += 1

    return fixed, swap_count


def wrong_facing_frames(motion):
    """무용수가 카메라를 등지고 있는 확인 구간에서 몸통이 반대로 돌아간 프레임 수를 센다"""
    yaw = torso_yaw(motion)[CHECK_START:CHECK_END + 1]
    # 등진 자세의 몸통 방향은 0도 근처이므로 90도 넘게 벗어나면 앞뒤가 뒤집힌 것이다
    return int(np.sum(np.abs(yaw) > 90))


def main():
    raw, visibility, frame_ids = load_timeline(NPZ_PATH, VALID_FRAMES)
    greedy, greedy_count = fix_left_right_swap(raw)
    viterbi, viterbi_count = fix_swap_viterbi(raw)

    results = {"RAW": raw, "f3 previous-frame fix": greedy, "Viterbi whole-video fix": viterbi}
    colors = {"RAW": COLORS["before"], "f3 previous-frame fix": COLORS["f3"], "Viterbi whole-video fix": COLORS["after"]}

    fig = plt.figure(figsize=(14, 8.5))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.15])

    # 1) 몸통 방향을 점으로 찍으면 뒤바뀜은 위아래 끝으로 순간 이동하는 점으로 보인다
    ax = fig.add_subplot(grid[0, :])
    frames = np.arange(VALID_FRAMES)
    for i, (name, motion) in enumerate(results.items()):
        yaw = torso_yaw(motion)
        # 세 결과가 겹치지 않도록 위아래로 조금씩 띄워서 찍는다
        ax.scatter(frames / FPS, yaw + i * 6, s=4, color=colors[name], label=f"{name}: {len(yaw_jumps(motion))} jumps")
    ax.axvspan(CHECK_START / FPS, CHECK_END / FPS, color="#fde68a", alpha=0.5, label="video check: back to camera")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("torso yaw (deg)")
    ax.set_title("Torso direction: whole-video fix removes long flipped runs that the previous-frame fix keeps")
    ax.legend(loc="lower left", fontsize=8, markerscale=3)
    ax.grid(alpha=0.25)

    # 2) 확인 구간의 한 장면을 영상과 세 결과로 나란히 놓아 어느 쪽이 맞는지 눈으로 확인한다
    ax = fig.add_subplot(grid[1, 0])
    ax.imshow(read_video_frame(EXAMPLE_FRAME))
    ax.set_title(f"video frame {EXAMPLE_FRAME}: back to camera", fontsize=10)
    ax.axis("off")
    for i, (name, motion) in enumerate(results.items()):
        ax = fig.add_subplot(grid[1, i + 1])
        twisted = int(np.nansum(twist_angle(motion) > 90))
        draw_skeleton(ax, motion[EXAMPLE_FRAME], f"{name}\nwrong facing in check range: {wrong_facing_frames(motion)}\nupper/lower twisted > 90 deg: {twisted} frames")
    fig.text(0.5, 0.015, "blue = left limbs, orange = right limbs. With the back to the camera the left side must appear on the left",
             ha="center", fontsize=9, color="#4b5563")

    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out_path = f"{OUT_DIR}/M_improve_03_lr_swap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    save_result("M_improve_03_lr_swap", [
        f"swapped body-part groups: f3 {greedy_count}, viterbi {viterbi_count}",
        f"torso yaw jumps over 60 deg: raw {len(yaw_jumps(raw))}, f3 {len(yaw_jumps(greedy))}, viterbi {len(yaw_jumps(viterbi))}",
        f"wrong facing frames in {CHECK_START}-{CHECK_END}: raw {wrong_facing_frames(raw)}, f3 {wrong_facing_frames(greedy)}, viterbi {wrong_facing_frames(viterbi)}",
        f"frames with upper and lower body twisted over 90 deg: raw {int(np.nansum(twist_angle(raw) > 90))}, f3 {int(np.nansum(twist_angle(greedy) > 90))}, viterbi {int(np.nansum(twist_angle(viterbi) > 90))}",
        f"saved {out_path}",
    ])


if __name__ == "__main__":
    main()
