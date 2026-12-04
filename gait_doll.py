import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter
from a_input import load_a_csv, JOINTS     # 관절 목록은 a_input과 같은 것을 쓴다

MAX_GAP = 2      # 이 프레임 수 이하의 짧은 빈칸만 메운다 (A의 V2.2 규칙, B 코드와 같은 값)


# ── 1. CSV 읽기 ─────────────────────────────────────
def load_landmarks(path, metadata_path=None):
    """A의 CSV를 읽는다. 사람이 안 잡힌 프레임도 지우지 않는다 (시간 간격이 무너지지 않게)."""
    d = load_a_csv(path, metadata_path)
    fps = float(d["fps"].iloc[0])
    return d, fps


def long_gaps(values, max_gap=MAX_GAP):
    """빈칸 중 '메우면 안 되는' 곳(max_gap보다 긴 빈칸, 맨 앞·맨 뒤 빈칸)을 True로 표시한다."""
    s = pd.Series(np.asarray(values, dtype=float))
    missing = s.isna()
    run_id = (missing != missing.shift()).cumsum()                 # 연속된 빈칸마다 번호 붙이기
    run_len = missing.groupby(run_id).transform("size")            # 그 빈칸이 몇 프레임 이어지는지
    edge = missing & ~(s.ffill().notna() & s.bfill().notna())      # 앞이나 뒤에 값이 없는 빈칸
    return ((missing & (run_len > max_gap)) | edge).to_numpy()


def xy(d, side, joint):
    return d[[f"{side}_{joint}_x_px", f"{side}_{joint}_y_px"]].values


def hip_center_x(d):
    """두 골반의 가운데 x 좌표 (몸이 화면에서 어디쯤 있는지)"""
    return (d["left_hip_x_px"] + d["right_hip_x_px"]) / 2


def rough_leg_px(d):
    """대략적인 다리 길이(픽셀): 골반~발목 거리의 중앙값"""
    return np.nanmedian(np.linalg.norm(xy(d, "right", "hip") - xy(d, "right", "ankle"), axis=1))


# ── 2. 카메라 쪽 다리 ───────────────────────────────
def camera_side(d):
    r = d["right_knee_visibility"].median()
    l = d["left_knee_visibility"].median()
    return "right" if r >= l else "left"


# ── 3. 다리 길이 ────────────────────────────────────
def body_size(d, side):
    def length(j1, j2):
        return np.nanmedian(np.linalg.norm(xy(d, side, j1) - xy(d, side, j2), axis=1))

    thigh = length("hip", "knee")
    shank = length("knee", "ankle")
    foot = length("heel", "foot_index")
    leg_px = thigh + shank
    return {
        "leg_px": leg_px,
        "L_th": thigh / leg_px,
        "L_sh": shank / leg_px,
        "foot": foot / leg_px,
    }


# ── 4. heel strike ──────────────────────────────────
def heel_strikes(d, side, leg_px, fps, direction):
    dist = ((d[f"{side}_heel_x_px"] - hip_center_x(d)) * direction).to_numpy()
    gap = long_gaps(dist)                                   # 메우면 안 되는 긴 빈칸
    filled = pd.Series(dist).interpolate(limit_direction="both").to_numpy()
    smooth = savgol_filter(filled, 11, 2)
    smooth[gap] = np.nanmin(smooth)                         # 긴 빈칸에서는 봉우리(착지)를 찾지 않게 가장 낮은 값으로
    hs, _ = find_peaks(smooth, distance=int(0.8 * fps), prominence=0.2 * leg_px)
    # 긴 빈칸 바로 옆의 봉우리는 진짜 착지인지 확인할 수 없으므로 뺀다
    near_gap = [p for p in hs if gap[max(0, p - 3):p + 4].any()]
    return np.array([p for p in hs if p not in near_gap], dtype=int)


# ── 5. 정상 인형 ────────────────────────────────────
class NormalDoll:
    def __init__(self, curves, size):
        self.c = curves
        self.phase_pts = curves["phase"].values
        self.L_th = size["L_th"]
        self.L_sh = size["L_sh"]
        s = size["foot"] / 0.28
        self.foot_down = 0.08 * s
        self.heel_back = 0.06 * s
        self.toe_fwd = 0.16 * s

    def angle(self, name, p):
        return np.radians(np.interp(p % 1, self.phase_pts, self.c[name].values))

    def leg(self, p):
        th_h, th_k, th_a = self.angle("hip", p), self.angle("knee", p), self.angle("ankle", p)
        hip = np.array([0.0, 0.0])
        knee = hip + self.L_th * np.array([np.sin(th_h), -np.cos(th_h)])
        a = th_h - th_k
        ankle = knee + self.L_sh * np.array([np.sin(a), -np.cos(a)])
        phi = a + th_a
        fwd = np.array([np.cos(phi), np.sin(phi)])
        down = np.array([np.sin(phi), -np.cos(phi)])
        heel = ankle - self.heel_back * fwd + self.foot_down * down
        ball = ankle + self.toe_fwd * fwd + self.foot_down * down
        return np.array([hip, knee, ankle, heel, ball, ankle])

    def pose(self, p, ground=-1.0):
        near = self.leg(p)
        far = self.leg(p + 0.5)
        dy = ground - min(near[:, 1].min(), far[:, 1].min())
        return near + [0, dy], far + [0, dy], dy


# ── 6. 좌표 정리: 좌우 뒤바뀜 고치기 + 흔들림 다듬기 ──
LEG_JOINTS = ["knee", "ankle", "heel", "foot_index"]


def fix_swaps(d):
    d = d.copy()
    cols = [f"{j}_{a}_px" for j in LEG_JOINTS for a in ["x", "y"]]
    rc = [f"right_{c}" for c in cols]
    lc = [f"left_{c}" for c in cols]
    R = d[rc].interpolate(limit_direction="both").to_numpy()
    L = d[lc].interpolate(limit_direction="both").to_numpy()

    def legs(i, s):
        return (R[i], L[i]) if s == 0 else (L[i], R[i])

    def surprise(i, z, a, b):
        r2, l2 = legs(i - 2, z)
        r1, l1 = legs(i - 1, a)
        r0, l0 = legs(i, b)
        return np.abs(r0 - (2 * r1 - r2)).sum() + np.abs(l0 - (2 * l1 - l2)).sum()

    stay_bonus = 0.01 * rough_leg_px(d)      # 바꿔 붙이는 데 드는 작은 벌점

    cost = {(a, b): stay_bonus * (a + b) for a in (0, 1) for b in (0, 1)}
    history = []
    for i in range(2, len(d)):
        new_cost, choice = {}, {}
        for a in (0, 1):
            for b in (0, 1):
                options = [(cost[(z, a)] + surprise(i, z, a, b) + stay_bonus * b, z)
                           for z in (0, 1)]
                new_cost[(a, b)], choice[(a, b)] = min(options)
        cost = new_cost
        history.append(choice)

    a, b = min(cost, key=cost.get)
    states = [b, a]
    for choice in reversed(history):
        z = choice[(a, b)]
        states.append(z)
        a, b = z, a
    states = np.array(states[::-1])

    swap = (states == 1)[:, None]
    R_raw, L_raw = d[rc].to_numpy(), d[lc].to_numpy()       # 빈칸이 그대로 있는 원래 값
    d[rc] = np.where(swap, L_raw, R_raw)                    # 이름표만 바꾸고, 빈칸은 빈칸으로 둔다
    d[lc] = np.where(swap, R_raw, L_raw)
    return d


def smooth_landmarks(d, window=9):
    d = d.copy()
    for col in [c for c in d.columns if c.endswith("_x_px") or c.endswith("_y_px")]:
        if d[col].isna().all():
            continue
        gap = long_gaps(d[col])                             # 긴 빈칸 위치를 기억해 두고
        s = d[col].interpolate(limit_direction="both")      # 부드럽게 만들 때만 잠깐 메운 뒤
        smooth = savgol_filter(s.values, window, 2)
        smooth[gap] = np.nan                                # 긴 빈칸은 다시 빈칸으로 되돌린다
        d[col] = smooth
    return d


# ── 7. 사용자 무릎 굴곡각 (180 - 세 점 각도) ─────────
def knee_flexion(d, side):
    hip, knee, ankle = xy(d, side, "hip"), xy(d, side, "knee"), xy(d, side, "ankle")
    v1 = hip - knee
    v2 = ankle - knee
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return 180 - np.degrees(np.arccos(np.clip(cos, -1, 1)))


# ── 8. 왕복 영상: 한 방향으로 걷는 구간 나누기 ──────
def find_segments(d, fps, min_speed=0.25, min_seconds=1.5):
    hip_x = hip_center_x(d).interpolate(limit_direction="both").values
    window = int(fps) // 2 * 2 + 1
    smooth = savgol_filter(hip_x, window, 2)
    speed = np.gradient(smooth) * fps / rough_leg_px(d)

    direction = np.where(speed > min_speed, 1, np.where(speed < -min_speed, -1, 0))

    segments = []
    start = 0
    for i in range(1, len(d) + 1):
        if i == len(d) or direction[i] != direction[start]:
            if direction[start] != 0 and (i - start) >= min_seconds * fps:
                segments.append((start, i, int(direction[start])))
            start = i
    return segments


# ── 9. 걷는 속도에 맞춘 정상 곡선 ───────────────────
def walking_speed(d, fps, leg_px):
    hip_x = hip_center_x(d).to_numpy()
    t = np.arange(len(hip_x)) / fps
    ok = ~np.isnan(hip_x)
    slope = np.polyfit(t[ok], hip_x[ok], 1)[0]
    return abs(slope) / leg_px


def load_normal_set(speeds_csv="normal_speeds.csv", pattern="normal_curves_{}.csv"):
    table = pd.read_csv(speeds_csv)
    codes = table["code"].tolist()
    ref_speeds = table["mean"].to_numpy()
    ref_curves = [pd.read_csv(pattern.format(code)) for code in codes]
    return codes, ref_speeds, ref_curves


def blend_curves(user_speed, codes, ref_speeds, ref_curves):
    v = float(np.clip(user_speed, ref_speeds[0], ref_speeds[-1]))
    hi = int(np.clip(np.searchsorted(ref_speeds, v), 1, len(ref_speeds) - 1))
    lo = hi - 1
    w = (v - ref_speeds[lo]) / (ref_speeds[hi] - ref_speeds[lo])
    blended = (1 - w) * ref_curves[lo] + w * ref_curves[hi]
    if user_speed < ref_speeds[0]:
        note = f"정상 데이터보다 느려서 가장 느린 기준({codes[0]})을 사용"
    elif user_speed > ref_speeds[-1]:
        note = f"정상 데이터보다 빨라서 가장 빠른 기준({codes[-1]})을 사용"
    else:
        note = f"{codes[lo]} {1 - w:.0%} + {codes[hi]} {w:.0%}"
    return blended, note
