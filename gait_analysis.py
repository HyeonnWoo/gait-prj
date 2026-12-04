"""B 담당: 무릎각과 보행주기 계산 (왕복 영상 대응 버전)

이 파일이 하는 일
    A가 만든 관절 좌표 표(landmarks_raw_filtered_for_BC.csv + metadata.json)를 받아서
    좌/우 무릎 굴곡각과 보행주기를 계산하고, 결과를 믿어도 되는지도 함께 돌려준다.

왕복 영상 처리 방법
    영상을 '한 방향으로 걷는 구간'으로 나누고, 구간마다 카메라 쪽 다리만 계산한다.
        왼 -> 오 로 걸을 때: 오른쪽 다리가 카메라 쪽 -> 오른쪽 다리 측정
        오 -> 왼 로 걸을 때: 왼쪽 다리가 카메라 쪽   -> 왼쪽 다리 측정
    돌아서는 구간(걷는 속도가 느려지는 곳)은 측면 영상이 아니므로 뺀다.
    한 방향 영상을 넣으면 구간이 1개라서 예전과 같은 결과가 나온다.

D(app.py)가 부르는 함수
    analyze_gait(df) -> dict

돌려주는 결과 (dict)
    "near_side": "right"                           측정한 다리. 왕복으로 양쪽 다 측정하면 "both", 판단이 안 되면 None
    "walk_direction": "right"                      화면의 어느 쪽으로 걸었는지. 왕복이면 "round_trip"
    "segments": [{"start_frame": 19, "end_frame": 327, "direction": "right", "side": "right"}, ...]
                                                   [추가] 한 방향으로 걸은 구간 목록
    "events":   {"left": [], "right": [53, 94, ...]}  발뒤꿈치 착지 프레임 번호 (C도 보폭 계산에 사용)
    "clean":    표 [frame, time_s, right_heel_x_px, ...] 튀는 값을 지우고 부드럽게 만든 좌표
                                                   (측정한 쪽 다리만 들어 있음. C도 보폭 계산에 사용)
    "angles":   표 [time_s, left_knee, right_knee]    프레임별 무릎 굴곡각(도)
                                                   각 다리가 카메라 쪽인 구간에서만 값이 있고 나머지는 빈칸
    "cycle":    {"left_s": nan, "right_s": 1.29}    평균 보행주기(초). 측정 안 한 쪽은 nan
    "cycle_intervals": {"left": [], "right": [1.37, ...]}  보행주기 하나하나(초). 편차 확인용
    "cadence":  93.0                               분당 걸음 수 (참고용, 좌우 구분 없음)
    "comparison": 표 [지표, 좌, 우, 좌_편차, 우_편차, 대칭각(%), 비대칭지수(%), 판단]
                                                   무릎 가동범위, 최대 굴곡각, 보행주기의 좌우 비교
                                                   한쪽만 측정했으면 비대칭지수는 nan, 판단은 "비교 불가"
    "outliers_removed": {"right": 14}               3단계에서 지운 튀는 값 개수
    "warnings": ["...", ...]                        화면에 띄울 경고 문구

대칭 각(SA) = (45도 - arctan(좌 / 우)) / 90도 x 100   (0%면 완전 대칭, +면 오른쪽이 큼, -면 왼쪽이 큼)
    Zifchock 외(2008)의 방법. 값이 작은 지표에서도 부풀려지지 않고 -100~+100% 안에 머문다.
비대칭지수(SI) = |좌 - 우| / ((좌 + 우) / 2) x 100   (비교용으로 함께 보여준다)

측면 영상에서는 카메라 반대쪽 다리가 몸에 가려져 좌표를 믿을 수 없다.
그래서 좌우 다리의 visibility(보이는 정도)를 비교해 잘 보이는 쪽만 계산한다.
"""

# ============================================================
# 1. 필요한 도구(라이브러리) 가져오기
# ============================================================
import numpy as np      # 숫자 계산 (각도, 제곱근 등)
import pandas as pd     # 표 다루기 (엑셀 같은 DataFrame)
from a_input import load_a_csv, segments_from_labels   # [추가] A의 CSV 읽기 + A가 나눈 구간 쓰기


# ============================================================
# 2. 설정값 (상수)
#    여러 곳에서 쓰는 숫자는 맨 위에 이름을 붙여 모아 둔다.
#    나중에 기준을 바꾸고 싶으면 여기 한 곳만 고치면 된다.
#    이름을 대문자로 쓰는 건 "바뀌지 않는 설정값"이라는 관례다.
# ============================================================
SIDES = ["left", "right"]           # 좌, 우
SIDE_KR = {"left": "왼쪽", "right": "오른쪽"}   # 경고 문구에 쓸 한글 이름
MIN_USABLE_RATE = 0.5               # 믿을 만한 프레임이 이 비율보다 적으면 경고

# 카메라 쪽 판단에 쓰는 다리 관절 (엉덩이는 좌우 모두 잘 보여서 판단에 도움이 안 됨)
LEG_JOINTS = ["knee", "ankle", "heel", "foot_index"]
# 좌우 평균 visibility 차이가 이보다 작으면 어느 쪽이 카메라 쪽인지 판단하지 않는다
# (정면·후면 영상처럼 양쪽이 비슷하게 보이는 경우)
MIN_VISIBILITY_GAP = 0.1

# --- [추가] 구간 나누기 (왕복 영상) ---
SEGMENT_SPEED = 0.25      # 엉덩이가 1초에 '다리 길이의 25%' 이상 움직여야 걷는 중으로 본다
                          # (이보다 느리면 멈췄거나 돌아서는 중)
MIN_SEGMENT_S = 1.5       # 한 방향 구간이 이 시간(초)보다 짧으면 버린다 (착지 2번을 찾기 어려움)
SPEED_SMOOTH_S = 0.5      # 속도를 구하기 전에 엉덩이 위치를 이 시간(초)만큼 묶어 평균 낸다

# --- 3단계: 튀는 값 걸러내기와 부드럽게 만들기 ---
MEDIAN_WINDOW = 5         # 튀는 값을 찾을 때 비교할 주변 프레임 수 (앞뒤 2개씩 + 자기 자신)
OUTLIER_RATIO = 0.15      # 주변 값과 '다리 길이의 15%' 넘게 다르면 튀는 값으로 본다
MAX_GAP_FRAMES = 2        # [수정] 이 프레임 수 이하의 짧은 빈칸만 앞뒤 값으로 메운다 (A의 V2.2 규칙과 같게 5 -> 2)
SMOOTH_WINDOW = 3         # 이동평균으로 부드럽게 만들 때 묶을 프레임 수 (크면 무릎각 봉우리가 깎인다)
CLEAN_JOINTS = ["hip", "knee", "ankle", "heel", "foot_index"]   # 정리할 관절

# --- 4단계: 착지 시점 찾기 ---
# 같은 발이 이 시간(초)보다 짧은 간격으로 두 번 착지할 수는 없다고 본다.
# 0.8초 = 분당 150걸음. 이보다 빠르면 걷기보다 달리기에 가깝다.
MIN_STRIDE_S = 0.8

# --- 5단계: 보행주기 ---
# 착지 간격이 '보통 간격(중앙값)'의 이 배수보다 크면, 중간에 착지 하나를 놓친 것으로 보고 뺀다.
# 예: 보통 1.3초인데 2.6초 간격이 있으면 착지 하나를 못 찾은 것이다.
MAX_INTERVAL_RATIO = 1.5

# --- 6단계: 좌우 비교 ---
# 보행주기 하나 안에서 무릎각이 이 비율보다 많이 비어 있으면 그 주기는 무릎각 계산에서 뺀다
MAX_MISSING_IN_CYCLE = 0.3
# [추가] 평지를 걸을 때 무릎 굴곡각이 이보다 크면 좌표 오류로 보고 그 주기를 뺀다
#        (건강한 성인은 발을 들 때 약 60~70도. 여유를 크게 두어 100도로 정함)
MAX_PLAUSIBLE_KNEE = 100
# [추가] 좌우 판단 기준 (compare_view.py의 무릎 곡선 이미지와 같은 규칙)
#   차이가 '오차 범위의 2배'보다 크고, 각도 지표는 10도 이상일 때만 "좌우 차이 경향 있음"으로 본다
#   10도: 연구에서 보고된 MediaPipe 무릎각 측정 오차(약 4~5도)를 두 배쯤 넉넉히 잡은 값
DIFF_SE_TIMES = 2
MIN_DIFF = {"무릎 가동범위 (도)": 10, "무릎 최대 굴곡각 (도)": 10, "보행주기 (초)": 0}


# ============================================================
# 3. 도우미 함수들 (이 파일 안에서만 사용, 이름 앞에 _ 를 붙임)
# ============================================================
def _angle_at_b(ax, ay, bx, by, cx, cy):
    """세 점 a-b-c 가 점 b에서 이루는 각도(도)를 구한다.

        a(엉덩이)
         \\
          b(무릎)   <- 여기서의 각도
         /
        c(발목)
    """
    # 무릎 -> 엉덩이 화살표, 무릎 -> 발목 화살표
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by

    # 내적 공식: cos(각도) = (v1 · v2) / (|v1| x |v2|)
    dot = v1x * v2x + v1y * v2y
    len1 = np.sqrt(v1x ** 2 + v1y ** 2)
    len2 = np.sqrt(v2x ** 2 + v2y ** 2)
    cos_theta = dot / (len1 * len2)

    # 계산 오차로 1을 아주 살짝 넘으면 arccos가 에러를 내므로 -1~1 사이로 자른다
    cos_theta = np.clip(cos_theta, -1, 1)

    return np.degrees(np.arccos(cos_theta))     # 라디안 -> 도


def _leg_length(df, side):
    """엉덩이~발목 거리(픽셀)의 중앙값. 사람이 화면에 얼마나 크게 찍혔는지의 기준으로 쓴다."""
    dx = df[f"{side}_hip_x_px"] - df[f"{side}_ankle_x_px"]
    dy = df[f"{side}_hip_y_px"] - df[f"{side}_ankle_y_px"]
    return float(np.sqrt(dx ** 2 + dy ** 2).median())


def _clean_joint(df, side, joint, leg_len):
    """한 관절의 x, y 좌표를 정리한다. (3단계)

    1) usable이 0인 프레임은 지운다
    2) 주변 프레임과 갑자기 크게 다른 값(튀는 값)을 지운다
    3) 짧은 빈칸은 앞뒤 값으로 메운다
    4) 이동평균으로 잔떨림을 줄인다
    돌려주는 값: (정리된 x, 정리된 y, 지운 튀는 값 개수)
    """
    usable = df[f"{side}_{joint}_usable"] == 1
    x = df[f"{side}_{joint}_x_px"].where(usable)
    y = df[f"{side}_{joint}_y_px"].where(usable)

    # 2) 튀는 값 찾기: 앞뒤 2프레임까지 포함한 '중앙값'과 비교한다.
    #    중앙값은 값 하나가 튀어도 거의 안 변하므로, 튄 값만 크게 차이 난다.
    x_med = x.rolling(MEDIAN_WINDOW, center=True, min_periods=3).median()
    y_med = y.rolling(MEDIAN_WINDOW, center=True, min_periods=3).median()
    limit = OUTLIER_RATIO * leg_len
    outlier = ((x - x_med).abs() > limit) | ((y - y_med).abs() > limit)
    x, y = x.where(~outlier), y.where(~outlier)      # ~ 는 '반대로' (튀지 않은 곳만 남김)

    # 3) 짧은 빈칸 메우기 (양쪽에 값이 있는 안쪽 빈칸만, 길면 그대로 둔다)
    x = x.interpolate(limit=MAX_GAP_FRAMES, limit_area="inside")
    y = y.interpolate(limit=MAX_GAP_FRAMES, limit_area="inside")

    # 4) 부드럽게: 자기 자신과 앞뒤 프레임의 평균으로 바꾼다
    x = x.rolling(SMOOTH_WINDOW, center=True, min_periods=2).mean()
    y = y.rolling(SMOOTH_WINDOW, center=True, min_periods=2).mean()

    return x, y, int(outlier.sum())


def _clean_side(df, side):
    """한쪽 다리의 관절 좌표를 모두 정리해 새 표로 돌려준다. 열 이름은 A의 CSV와 같다."""
    leg_len = _leg_length(df, side)
    clean = pd.DataFrame({"frame": df["frame"], "time_s": df["time_s"]})
    removed = 0
    for joint in CLEAN_JOINTS:
        x, y, n = _clean_joint(df, side, joint, leg_len)
        clean[f"{side}_{joint}_x_px"] = x
        clean[f"{side}_{joint}_y_px"] = y
        removed += n
    return clean, removed


def _knee_flexion(clean, side):
    """정리된 좌표(clean)로 한쪽 무릎의 굴곡각을 프레임마다 계산한다.
    좌표가 빈칸인 프레임은 각도도 빈칸(NaN)이 된다.
    """
    interior = _angle_at_b(
        clean[f"{side}_hip_x_px"], clean[f"{side}_hip_y_px"],
        clean[f"{side}_knee_x_px"], clean[f"{side}_knee_y_px"],
        clean[f"{side}_ankle_x_px"], clean[f"{side}_ankle_y_px"],
    )
    # 다리를 쭉 펴면 내각이 180도 -> 굴곡각 0도가 되도록 바꾼다 (임상 표기 방식)
    return 180 - interior


def _find_segments(df, fps):
    """[추가] 한 방향으로 걷는 구간들을 찾는다. (0단계)

    방법: 좌우 엉덩이 가운데의 x좌표가 1초에 얼마나 움직이는지(속도)를 구해서
        + 로 빠르면 '화면 오른쪽으로 걷는 중', - 로 빠르면 '왼쪽으로 걷는 중',
        그 사이(느림)면 '멈췄거나 돌아서는 중'으로 나눈다.
        같은 방향이 이어지는 부분을 하나의 구간으로 묶는다.
    속도는 '다리 길이 몇 배/초'로 바꿔서 본다. 사람이 크게 찍히든 작게 찍히든 같은 기준이 된다.
    돌려주는 값: [(시작 줄 번호, 끝 줄 번호+1, 방향 +1/-1), ...]
    """
    hip_x = (df["left_hip_x_px"] + df["right_hip_x_px"]) / 2
    seen = hip_x.notna().to_numpy()                             # 사람이 잡힌 프레임
    hip_x = hip_x.interpolate(limit_direction="both")           # 빈칸은 앞뒤 값으로
    window = max(3, int(SPEED_SMOOTH_S * fps))
    hip_x = hip_x.rolling(window, center=True, min_periods=1).mean()

    leg_len = np.nanmean([_leg_length(df, side) for side in SIDES])
    speed = hip_x.diff() * fps / leg_len                         # 다리 길이/초
    speed = speed.bfill().to_numpy()

    state = np.where(speed > SEGMENT_SPEED, 1, np.where(speed < -SEGMENT_SPEED, -1, 0))
    state[~seen] = 0                                            # 사람이 안 잡힌 프레임은 구간에서 뺀다

    segments = []
    start = 0
    for i in range(1, len(state) + 1):
        # 상태가 바뀌는 곳(또는 표의 끝)에서 구간을 끊는다
        if i == len(state) or state[i] != state[start]:
            long_enough = (i - start) >= MIN_SEGMENT_S * fps
            if state[start] != 0 and long_enough:
                segments.append((start, i, int(state[start])))
            start = i
    return segments


def _near_side(df):
    """카메라 쪽(잘 보이는 쪽) 다리를 판단한다.

    좌우 다리 관절의 visibility 평균을 비교해 높은 쪽("left"/"right")을 돌려준다.
    차이가 너무 작으면(정면·후면 영상처럼) 판단할 수 없으므로 None을 돌려준다.
    """
    mean_vis = {side: df[[f"{side}_{j}_visibility" for j in LEG_JOINTS]].stack().mean()
                for side in SIDES}
    gap = mean_vis["right"] - mean_vis["left"]
    if abs(gap) < MIN_VISIBILITY_GAP:
        return None
    return "right" if gap > 0 else "left"


def _heel_strikes(clean, side, fps, direction):
    """발뒤꿈치 착지(heel strike) 프레임 번호 목록을 찾는다. (4단계)

    방법: 발뒤꿈치가 엉덩이보다 '가장 앞으로' 나간 순간을 착지로 본다.
        사람은 발을 앞으로 쭉 내민 뒤 뒤꿈치부터 땅에 디딘다.
        그래서 '엉덩이 기준 뒤꿈치 위치' 그래프의 봉우리가 착지 순간이 된다.
        (보행 연구에서 쓰는 Zeni 방법. 바닥 높이를 몰라도 되고, 카메라가 기울어도 괜찮다)
    """
    # 엉덩이 기준 뒤꿈치의 앞쪽 거리. direction을 곱해서 '앞'이 항상 + 가 되게 한다
    ahead = (clean[f"{side}_heel_x_px"] - clean[f"{side}_hip_x_px"]) * direction
    values = ahead.to_numpy()

    # 1) 후보: 바로 앞뒤 프레임보다 큰 점(작은 봉우리)이면서, 뒤꿈치가 엉덩이보다 앞에 있는 점
    candidates = []
    for i in range(1, len(values) - 1):
        prev, now, nxt = values[i - 1], values[i], values[i + 1]
        if np.isnan(prev) or np.isnan(now) or np.isnan(nxt):
            continue                    # 빈칸이 끼어 있으면 판단하지 않음
        if now > prev and now >= nxt and now > 0:
            candidates.append(i)

    # 2) 큰 봉우리부터 차례로 고르고, 이미 고른 착지와 너무 가까운 후보는 버린다.
    #    좌우 다리가 엇갈릴 때 이름표가 잠깐 바뀌면 가짜 봉우리가 생기는데,
    #    진짜 착지보다 작고 가까이 붙어 있어서 여기서 걸러진다.
    min_gap = int(MIN_STRIDE_S * fps)
    candidates.sort(key=lambda i: values[i], reverse=True)     # 큰 값부터
    chosen = []
    for i in candidates:
        if all(abs(i - j) >= min_gap for j in chosen):
            chosen.append(i)

    chosen.sort()                                              # 시간 순서로 다시 정렬
    return [int(clean["frame"].iloc[i]) for i in chosen]       # 표의 줄 번호 -> 프레임 번호


def _cycle_intervals(strikes, fps):
    """착지 프레임 목록으로 보행주기 하나하나(초)를 구한다. (5단계)

    보행주기 = 같은 발이 땅에 닿고 다시 닿을 때까지 걸린 시간
    예: 착지 [53, 94, 134] -> 간격 [41, 40]프레임 -> [1.37, 1.33]초
    돌려주는 값: (쓸 수 있는 간격 목록, 착지를 놓친 것으로 보고 뺀 간격 개수)
    """
    if len(strikes) < 2:
        return [], 0

    intervals = np.diff(strikes) / fps          # 이웃한 착지끼리의 차이 -> 초 단위로
    typical = np.median(intervals)              # 보통 간격 (중앙값은 이상한 값 하나에 덜 흔들림)
    ok = intervals <= MAX_INTERVAL_RATIO * typical
    return [round(float(v), 3) for v in intervals[ok]], int((~ok).sum())


def _knee_per_cycle(df, knee, strikes):
    """보행주기마다 무릎 최대 굴곡각과 가동범위를 구한다. (6단계)

    영상 전체의 최댓값 하나만 쓰면, 잡음이 한 번만 튀어도 결과가 바뀐다.
    그래서 착지~다음 착지(보행주기 하나)마다 따로 구하고 평균을 낸다.
    돌려주는 값: (주기별 최대 굴곡각 목록, 주기별 가동범위 목록, 비현실적인 값이라 뺀 주기 수)
    """
    peaks, roms, implausible = [], [], 0
    typical = np.median(np.diff(strikes)) if len(strikes) >= 2 else 0
    for start, end in zip(strikes, strikes[1:]):
        if end - start > MAX_INTERVAL_RATIO * typical:
            continue                                    # 착지를 놓친 긴 구간은 뺀다 (5단계와 같은 기준)
        in_cycle = (df["frame"] >= start) & (df["frame"] < end)
        values = knee[in_cycle]
        if values.isna().mean() > MAX_MISSING_IN_CYCLE:
            continue                                    # 빈칸이 너무 많은 주기는 뺀다
        if values.max() > MAX_PLAUSIBLE_KNEE or values.min() < -20:
            implausible += 1                            # [추가] 사람이 낼 수 없는 각도 -> 좌표 오류로 보고 뺀다
            continue
        peaks.append(float(values.max()))
        roms.append(float(values.max() - values.min()))
    return peaks, roms, implausible


def _symmetry_index(left, right):
    """비대칭지수(%) = |좌 - 우| / 좌우 평균 x 100. 한쪽이라도 값이 없으면 nan."""
    if np.isnan(left) or np.isnan(right):
        return float("nan")
    mean = (left + right) / 2
    return abs(left - right) / mean * 100 if mean else float("nan")


def _symmetry_angle(left, right):
    """[추가] 대칭 각(%) (Zifchock 외, 2008). 한쪽이라도 값이 없으면 nan.

    좌우 값을 (오른쪽, 왼쪽) 점으로 찍었을 때 45도 선(완전 대칭)에서 얼마나 벗어났는지를 % 로 나타낸다.
    0% = 완전 대칭, + = 오른쪽 값이 큼, - = 왼쪽 값이 큼. 범위는 -100 ~ +100%.
    """
    if np.isnan(left) or np.isnan(right) or right == 0:
        return float("nan")
    angle = 45 - np.degrees(np.arctan(left / right))
    if angle > 90:                       # 두 값의 부호가 다를 때(음수 값)의 보정 (원 논문의 규칙)
        angle -= 180
    return float(angle / 90 * 100)


def _mean_sd(values):
    """목록의 평균과 표준편차. 비어 있으면 (nan, nan)."""
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def _compare(per_side):
    """좌우 값을 한 표로 모으고 비대칭지수를 계산한다. (6단계)

    per_side: {"무릎 최대 굴곡각 (도)": {"left": [...], "right": [...]}, ...}
              지표마다 좌/우의 주기별 값 목록
    """
    rows = []
    for name, values in per_side.items():
        l_mean, l_sd = _mean_sd(values["left"])
        r_mean, r_sd = _mean_sd(values["right"])
        si = _symmetry_index(l_mean, r_mean)
        sa = _symmetry_angle(l_mean, r_mean)

        # [수정] 판단: 무릎 곡선 이미지(compare_view.py)와 같은 규칙으로 맞춤
        #   오차 범위 = 걸음마다 흔들리는 정도와 걸음 수로 계산한 '평균 차이의 흔들림'
        #   참고용 표시이며 통계 검정이 아니다.
        n_l, n_r = len(values["left"]), len(values["right"])
        if np.isnan(si):
            verdict = "비교 불가 (한쪽만 측정)"
        elif n_l < 2 or n_r < 2:
            verdict = "판단 안 함 (다리당 2주기 미만)"
        else:
            diff = abs(l_mean - r_mean)
            se = np.sqrt(np.var(values["left"], ddof=1) / n_l + np.var(values["right"], ddof=1) / n_r)
            if diff >= MIN_DIFF[name] and diff > DIFF_SE_TIMES * se:
                verdict = "좌우 차이 경향 있음"
            else:
                verdict = "측정 오차 범위 안 (뚜렷한 차이 아님)"

        rows.append({
            "지표": name,
            "좌": l_mean, "우": r_mean,
            "좌_편차": l_sd, "우_편차": r_sd,
            "대칭각(%)": sa,
            "비대칭지수(%)": si,
            "판단": verdict,
        })
    return pd.DataFrame(rows)


# ============================================================
# 4. 메인 함수 (D의 app.py가 부르는 함수는 이것 하나)
# ============================================================
def _analyze_segment(seg, fps, direction):
    """[추가] 한 방향 구간 하나를 분석한다. (예전 analyze_gait의 계산 부분을 구간 단위로 옮김)

    seg: 한 방향으로 걷는 동안의 표, direction: 걷는 방향 (+1 오른쪽 / -1 왼쪽)
    돌려주는 값: (카메라 쪽 다리, 다리별 결과 dict, 정리된 좌표 표, 경고 목록)
    """
    warnings = []
    near = _near_side(seg)
    if near is None:
        warnings.append(
            "한 구간에서 좌우 다리가 비슷하게 보여 측면 영상인지 확인할 수 없습니다. "
            "무릎각은 옆에서 찍은 영상에서만 정확하니 측면에서 촬영해 주세요."
        )
    sides_to_measure = SIDES if near is None else [near]

    clean = pd.DataFrame({"frame": seg["frame"], "time_s": seg["time_s"]})
    per_side = {}
    for side in sides_to_measure:
        side_clean, removed = _clean_side(seg, side)
        clean = clean.merge(side_clean, on=["frame", "time_s"])
        clean.index = seg.index          # merge가 줄 번호를 0부터 다시 매기므로 원래 줄 번호로 되돌린다

        knee = _knee_flexion(clean, side)
        events = _heel_strikes(clean, side, fps, direction)
        intervals, skipped = _cycle_intervals(events, fps)
        peaks, roms, implausible = _knee_per_cycle(seg, knee, events)

        if len(events) < 2:
            warnings.append(
                f"{SIDE_KR[side]} 발의 착지를 한 구간에서 {len(events)}번만 찾아 그 구간은 보행주기를 계산할 수 없습니다. "
                "한 방향으로 더 오래(최소 4~5걸음) 걷도록 촬영해 주세요."
            )
        if implausible:
            warnings.append(
                f"{SIDE_KR[side]} 무릎각이 사람이 낼 수 없는 값({MAX_PLAUSIBLE_KNEE}도 초과 등)으로 나온 보행주기 "
                f"{implausible}개를 좌표 오류로 보고 뺐습니다."
            )
        if len(intervals) == 1:
            warnings.append(
                f"{SIDE_KR[side]} 발의 보행주기를 한 구간에서 1개만 측정해, 중간에 착지를 놓쳤는지 확인할 수 없습니다. "
                "이 값은 참고용으로만 보세요."
            )
        if skipped:
            warnings.append(
                f"{SIDE_KR[side]} 발의 착지를 중간에 {skipped}번 놓친 것 같아 그 구간은 보행주기 계산에서 뺐습니다."
            )
        rate = knee.notna().mean()
        if rate < MIN_USABLE_RATE:
            warnings.append(
                f"{SIDE_KR[side]} 무릎이 한 구간의 {rate:.0%}에서만 잘 보여 무릎각 결과를 믿기 어렵습니다. "
                "통이 넓은 바지는 피하고, 사람이 화면에 크게 나오도록 촬영해 주세요."
            )

        per_side[side] = {"knee": knee, "events": events, "intervals": intervals,
                          "peaks": peaks, "roms": roms, "outliers": removed}
    return near, per_side, clean, warnings


def analyze_gait(df):
    """A의 좌표 표를 받아 무릎각 등을 계산해 돌려준다. (왕복 영상 대응)

    df는 a_input.load_a_csv()로 읽은 표를 넣는다. (픽셀 좌표 + *_usable 정리가 끝난 표)
    """
    fps = float(df["fps"].iloc[0])
    warnings = []

    # --- 0단계: 한 방향 구간 나누기 ---
    # [수정] A가 붙인 구간 라벨(LR/RL)이 있으면 그대로 쓰고, 없는 예전 파일이면 직접 찾는다
    segments = segments_from_labels(df)
    if segments is None:
        segments = _find_segments(df, fps)
    if not segments:
        warnings.append("한 방향으로 걷는 구간을 찾지 못했습니다. 옆에서 3걸음 이상 걷는 영상을 올려 주세요.")

    # 결과를 모을 그릇 (다리별로 여러 구간의 값을 이어 붙인다)
    angles = pd.DataFrame({"time_s": df["time_s"], "left_knee": np.nan, "right_knee": np.nan})
    keys = ["events", "intervals", "peaks", "roms"]
    total = {key: {"left": [], "right": []} for key in keys}
    outliers = {"left": 0, "right": 0}
    clean_parts, segment_info = [], []

    # --- 구간마다 따로 계산 (1~6단계) ---
    for start, end, direction in segments:
        seg = df.iloc[start:end]
        near, per_side, seg_clean, seg_warnings = _analyze_segment(seg, fps, direction)
        warnings += seg_warnings
        clean_parts.append(seg_clean)

        for side, res in per_side.items():
            angles.loc[res["knee"].index, f"{side}_knee"] = res["knee"]   # 이 구간의 줄에만 값을 넣는다
            for key in keys:
                total[key][side] += res[key]           # 구간끼리 이어서 주기를 재지 않고, 결과만 이어 붙인다
            outliers[side] += res["outliers"]

        segment_info.append({
            "start_frame": int(seg["frame"].iloc[0]),
            "end_frame": int(seg["frame"].iloc[-1]),
            "direction": "right" if direction == 1 else "left",
            "side": near,
        })

    events, intervals = total["events"], total["intervals"]
    clean = (pd.concat(clean_parts, ignore_index=True) if clean_parts
             else pd.DataFrame(columns=["frame", "time_s"]))

    # --- 보행주기 평균 (5단계) ---
    cycle = {f"{s}_s": (float(np.mean(intervals[s])) if intervals[s] else float("nan")) for s in SIDES}

    # --- 케이던스: 분당 걸음 수 ---
    cycles = [cycle[f"{s}_s"] for s in SIDES if not np.isnan(cycle[f"{s}_s"])]
    cadence = 2 * 60 / float(np.mean(cycles)) if cycles else float("nan")

    # --- 좌우 비교 (6단계) ---
    comparison = _compare({
        "무릎 가동범위 (도)": total["roms"],
        "무릎 최대 굴곡각 (도)": total["peaks"],
        "보행주기 (초)": intervals,
    })

    # --- [수정] 측정한 다리 / 걷는 방향 요약 ---
    measured = [s for s in SIDES if events[s] or angles[f"{s}_knee"].notna().any()]
    if len(measured) == 2:
        near_side = "both"
    elif len(measured) == 1:
        near_side = measured[0]
        far = "left" if near_side == "right" else "right"
        warnings.append(
            f"이 영상에서는 카메라 쪽인 {SIDE_KR[near_side]} 다리만 측정했습니다. "
            f"{SIDE_KR[far]} 다리도 측정하려면 왕복으로 걸어서 촬영해 주세요."
        )
    else:
        near_side = None

    directions = {info["direction"] for info in segment_info}
    walk_direction = ("round_trip" if len(directions) == 2
                      else directions.pop() if directions else None)

    return {
        "near_side": near_side,
        "walk_direction": walk_direction,
        "segments": segment_info,
        "events": events,
        "clean": clean,
        "angles": angles,
        "cycle": cycle,
        "cycle_intervals": intervals,
        "cadence": cadence,
        "comparison": comparison,
        "outliers_removed": outliers,
        "warnings": warnings,
    }


# ============================================================
# 5. 테스트용 코드
#    이 파일을 직접 실행할 때만 돌아간다:  python gait_analysis.py
#    웹앱(app.py)이 이 파일을 불러올 때는 실행되지 않는다.
# ============================================================
if __name__ == "__main__":
    # A의 분석용 CSV와 같은 영상의 metadata.json을 함께 넣는다
    result = analyze_gait(load_a_csv("data/7/landmarks_raw_filtered_for_BC.csv", "data/7/metadata.json"))

    print(f"측정한 다리: {result['near_side']} / 걷는 방향: {result['walk_direction']}")
    for i, info in enumerate(result["segments"], start=1):
        print(f"  구간 {i}: 프레임 {info['start_frame']}~{info['end_frame']}, "
              f"{info['direction']} 방향 -> {info['side']} 다리 측정")

    for side in SIDES:
        if not result["events"][side]:
            print(f"\n[{side}] 측정 안 함")
            continue
        knee = result["angles"][f"{side}_knee"]
        print(f"\n[{side}] 무릎각 {knee.notna().sum()}프레임, 최대 굴곡 {knee.max():.1f}도")
        print(f"  착지 프레임: {result['events'][side]}")
        print(f"  보행주기(초): {result['cycle_intervals'][side]}  평균 {result['cycle'][f'{side}_s']:.2f}초")

    print(f"\n케이던스: 분당 {result['cadence']:.1f}걸음")
    print("\n=== 좌우 비교 ===")
    print(result["comparison"].round(2).to_string(index=False))
    print(f"\n지운 튀는 값: {result['outliers_removed']}")
    for w in result["warnings"]:
        print("-", w)
