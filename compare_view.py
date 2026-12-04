import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # 창을 띄우지 않고 그림만 그림 (웹 서버에서도 동작)
import matplotlib.pyplot as plt
import imageio.v2 as imageio
from matplotlib import font_manager
from a_input import segments_from_labels
from gait_doll import (JOINTS, xy, load_landmarks, fix_swaps, smooth_landmarks, camera_side,
                       body_size, heel_strikes, NormalDoll, knee_flexion, find_segments,
                       walking_speed, load_normal_set, blend_curves)

GROUND = -1.0
LEG = [1, 2, 3, 4, 5, 3]              # 골반-무릎-발목-뒤꿈치-발끝-발목

SECONDS_PER_STEP = 3.5               # 영상에서 한 걸음을 보여줄 시간(초) — 걷는 속도와 상관없이 고정
VIDEO_FPS = 15                        # 저장할 영상의 초당 장면 수 (끊겨 보이면 20~30으로 올리기)

STANCE_WIN = (0.00, 0.20)              # 디딜 때 최대 굽힘을 찾는 구간 (보행주기 비율)
SWING_WIN = (0.60, 0.90)               # 발 들 때 최대 굽힘을 찾는 구간
MAX_MISSING_IN_STEP = 0.3              # 한 걸음 안에서 무릎각이 이 비율보다 많이 비면 그 걸음은 뺀다 (B 코드와 같은 기준)
MAX_PLAUSIBLE_KNEE = 100               # 무릎 굽힘이 이보다 크면(또는 -20°보다 작으면) 좌표 오류로 보고 그 걸음을 뺀다

GHOST = "#9aa5a5"                                          # 정상 보행(회색)
SIDE_COLOR = {"right": "#3b6fd8", "left": "#e07b2b"}     # 오른쪽 다리 = 파랑, 왼쪽 다리 = 주황 (영상·요약 이미지 공통)

# ── 0. 한글 글꼴 설정 ────────────────────────────────
# fonts 폴더의 글꼴을 먼저 등록 (웹 서버에도 한글 글꼴이 생기도록)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))     # 이 파일이 있는 폴더
FONT_DIR = os.path.join(BASE_DIR, "fonts")
bundled = []
for path in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
    font_manager.fontManager.addfont(path)
    bundled.append(font_manager.FontProperties(fname=path).get_name())

installed = {f.name for f in font_manager.fontManager.ttflist}
for name in bundled + ["Apple SD Gothic Neo", "AppleGothic", "Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]:
    if name in installed:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

GUIDE = ("회색 = 나와 같은 키·속도로 걷는 정상 보행   ·   "
         f"한 걸음(같은 발이 닿고 다시 닿을 때까지)을 {SECONDS_PER_STEP:.1f}초로 늘려 보여줘요   ·   참고용이며 진단이 아니에요")

# ── 1. 데이터 준비: 한 방향 구간마다 따로 ───────────
SIDE_KR = {"right": "오른쪽", "left": "왼쪽"}
WALK_KR = {1: "왼 → 오", -1: "오 → 왼"}


def window_max(phase, values, win):
    mask = (phase >= win[0]) & (phase <= win[1])
    part = values[mask]
    return float(np.nanmax(part)) if np.isfinite(part).any() else float("nan")


def step_summaries(knee, hs, fps):
    """걸음(착지~다음 착지)마다 요약값을 구하고, 믿을 수 있는 걸음인지 표시한다."""
    steps = []
    for k in range(len(hs) - 1):
        start, end = hs[k], hs[k + 1]
        idx = np.arange(start, end + 1)
        ph = (idx - start) / (end - start)
        values = knee[idx]
        missing = float(np.isnan(values).mean())
        # 믿을 수 없는 걸음 거르기 (B 코드의 _knee_per_cycle과 같은 규칙)
        if missing > MAX_MISSING_IN_STEP:
            problem = f"무릎 좌표 {missing:.0%} 빈칸"
        elif np.nanmax(values) > MAX_PLAUSIBLE_KNEE or np.nanmin(values) < -20:
            problem = f"비현실적인 무릎각 ({np.nanmax(values):.0f}°)"
        else:
            problem = ""
        steps.append({
            "stance_peak": window_max(ph, values, STANCE_WIN),
            "swing_peak": window_max(ph, values, SWING_WIN),
            "step_time": (end - start) / fps,
            "valid": problem == "",
            "problem": problem,
        })
    return steps


def skeleton_all(d, leg_px, direction):
    """모든 프레임의 사용자 스켈레톤을 한 번에 계산한다 (골반 = 원점, 다리 길이 = 1).

    돌려주는 값: {"right": (프레임 수, 관절 6개, x·y) 배열, "left": ...}
    프레임마다 따로 계산하면 영상이 길수록 매우 느려져서, 처음에 한꺼번에 계산해 둔다.
    """
    hip = JOINTS.index("hip")
    out = {}
    for side in ["right", "left"]:
        pts = np.stack([xy(d, side, j) for j in JOINTS], axis=1)     # (프레임, 관절, 2)
        # 다리마다 '자기 골반'을 원점에 맞춘다 (정상 보행도 두 다리가 한 골반 점에서 시작하므로)
        #   옆에서 찍으면 좌우 골반 점이 화면에서 조금 떨어져 보여서, 가운데에 맞추면 다리 시작점이 어긋나 보인다
        pts = (pts - pts[:, hip:hip + 1, :]) / leg_px
        pts[..., 0] *= direction                                    # 앞으로 걷는 방향이 + 가 되게
        pts[..., 1] *= -1                                           # 화면 좌표는 아래가 + 라서 뒤집기
        out[side] = pts
    return out


def prepare(sub, fps, direction, normal_set):
    sub = fix_swaps(sub)
    sub = smooth_landmarks(sub)
    side = camera_side(sub)
    size = body_size(sub, side)
    hs = heel_strikes(sub, side, size["leg_px"], fps, direction)
    if len(hs) < 2:
        return None

    skel = skeleton_all(sub, size["leg_px"], direction)
    # 프레임마다 가장 낮은 관절 높이 -> 그 중앙값을 바닥선에 맞춘다
    ys = np.concatenate([skel["right"][..., 1], skel["left"][..., 1]], axis=1)
    lows = np.nanmin(np.where(np.isfinite(ys), ys, np.inf), axis=1)
    lows[np.isinf(lows)] = np.nan                                   # 관절이 하나도 없는 프레임

    knee = knee_flexion(sub, side)
    speed = walking_speed(sub, fps, size["leg_px"])                    # 이 구간의 걷는 속도
    curves, speed_note = blend_curves(speed, *normal_set)              # 속도에 맞춘 정상 곡선
    return {
        "skel": skel,
        "side": side,
        "other": "left" if side == "right" else "right",
        "direction": direction,
        "hs": hs,
        "doll": NormalDoll(curves, size),
        "curves": curves,
        "speed": speed,
        "speed_note": speed_note,
        "normal": {"stance_peak": window_max(curves["phase"].values, curves["knee"].values, STANCE_WIN),
                   "swing_peak": window_max(curves["phase"].values, curves["knee"].values, SWING_WIN)},
        "knee": knee,
        "steps": step_summaries(knee, hs, fps),
        "dy_user": GROUND - np.nanmedian(lows),
    }


# ── 나이대별 정상 기준 ─────────────────────────────
# make_normal_csv.py가 만든 normal_speeds_{Young|Older}.csv, normal_curves_{Young|Older}_{S|C|F}.csv 를 쓴다.
# WBDS 데이터: 젊은 성인 21~37세(24명), 고령자 50~84세(18명)
OLDER_FROM_AGE = 50                                  # 이 나이 이상이면 고령자 기준
GROUP_KR = {"Young": "젊은 성인", "Older": "고령자"}
_normal_cache = {}                                   # 한 번 읽은 기준은 기억해 두고 다시 쓴다


def normal_set_for(age):
    """나이에 맞는 정상 기준(S·C·F 곡선 + 평균 속도)을 돌려준다.

    돌려주는 값: (그룹 이름 "Young"/"Older", 정상 기준 묶음)
    나이를 안 넣으면 젊은 성인 기준. 나이대별 파일이 없으면 예전 파일(젊은 성인)을 쓴다.
    """
    group = "Older" if age is not None and age >= OLDER_FROM_AGE else "Young"
    speeds_csv = os.path.join(BASE_DIR, f"normal_speeds_{group}.csv")
    pattern = os.path.join(BASE_DIR, f"normal_curves_{group}_{{}}.csv")
    if not os.path.exists(speeds_csv):
        if group == "Older":
            print("⚠ 고령자 기준 파일이 없어 젊은 성인 기준을 사용해요. make_normal_csv.py를 먼저 실행하세요.")
        group = "Young"
        speeds_csv = os.path.join(BASE_DIR, "normal_speeds.csv")          # 예전 파일 = 젊은 성인 기준
        pattern = os.path.join(BASE_DIR, "normal_curves_{}.csv")
    if group not in _normal_cache:
        _normal_cache[group] = load_normal_set(speeds_csv, pattern)
    return group, _normal_cache[group]


def analyze(csv_path, metadata_path=None, age=None):
    """CSV를 읽어 한 방향 구간마다 분석 결과(S)를 만든다. age를 넣으면 그 나이대의 정상 기준을 쓴다."""
    d_all, fps = load_landmarks(csv_path, metadata_path)
    group, normal_set = normal_set_for(age)
    print(f"정상 기준: {GROUP_KR[group]}" + (f" (입력 나이 {age}세)" if age is not None else ""))
    found = segments_from_labels(d_all)            # A가 나눈 구간(LR/RL)이 있으면 그대로 쓰고
    if found is None:
        found = find_segments(d_all, fps)          # 없는 예전 파일이면 직접 찾는다
    segments = []
    for start, end, direction in found:
        sub = d_all.iloc[start:end].reset_index(drop=True)
        S = prepare(sub, fps, direction, normal_set)
        if S is None:
            # 착지를 2번 이상 못 찾은 구간: 걸음은 없지만 '이 방향으로 걸었다'는 기록은 남긴다
            print(f"구간 {len(segments) + 1}: {'→' if direction == 1 else '←'} 방향, 믿을 수 있는 착지가 2개 미만이라 걸음 없음")
            segments.append({"direction": direction, "side": None, "hs": [], "steps": []})
            continue
        S["group"] = group
        segments.append(S)
        print(f"구간 {len(segments)}: 프레임 {sub['frame'].iloc[0]}~{sub['frame'].iloc[-1]}, "
              f"{'→' if direction == 1 else '←'} 방향, 카메라 쪽 다리 = {S['side']}, "
              f"heel strike {len(S['hs'])}개, 속도 {S['speed']:.2f} 다리 길이/초 ({S['speed_note']})")
        for k, step in enumerate(S["steps"], start=1):
            if not step["valid"]:
                print(f"   걸음 {k}: 제외 ({step['problem']})")
    if not any(S["steps"] for S in segments):
        raise ValueError("분석할 수 있는 걸음이 없어요. 한 방향으로 3걸음 이상 걷는 영상이 필요해요.")
    return segments


# ── 프레임 사이 값 계산 (소수점 프레임 t) ────────────
def user_at(S, t):
    """소수점 프레임 t의 사용자 스켈레톤 (앞뒤 두 프레임을 섞어서 부드럽게)"""
    i0 = int(np.floor(t))
    i1 = min(i0 + 1, len(S["skel"]["right"]) - 1)
    w = t - i0
    return {side: (1 - w) * pts[i0] + w * pts[i1] for side, pts in S["skel"].items()}


# ── 2. 그리는 함수들 ─────────────────────────────────
def draw_ghost(ax, near, far):
    ax.plot(far[:, 0], far[:, 1], "-", color=GHOST, linewidth=6, alpha=0.2)      # 비교하지 않는 쪽 (연하게)
    ax.plot(near[:, 0], near[:, 1], "-", color=GHOST, linewidth=7, alpha=0.55,
            label="정상 보행")


def draw_user(ax, S, u):
    dy_user = S["dy_user"]
    far_pts = u[S["other"]][LEG] + [0, dy_user]
    near_pts = u[S["side"]][LEG] + [0, dy_user]
    ax.plot(far_pts[:, 0], far_pts[:, 1], "o-", color=SIDE_COLOR[S["other"]], alpha=0.2,
            linewidth=2, markersize=4, label=f"{SIDE_KR[S['other']]} 다리 (반대쪽)")      # 비교하지 않는 쪽 (연하게)
    ax.plot(near_pts[:, 0], near_pts[:, 1], "o-", color=SIDE_COLOR[S["side"]], linewidth=3,
            label=f"{SIDE_KR[S['side']]} 다리 (카메라 쪽)")
    shoulder = (u["right"][0] + u["left"][0]) / 2
    ax.plot([0, shoulder[0]], [dy_user, shoulder[1] + dy_user], "k-", linewidth=4)


def clean_axis(ax, title, subtitle=""):
    ax.axhline(GROUND, color="gray")
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1.2, 0.9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=24)
    if subtitle:                                        # 제목 바로 아래 작은 회색 글씨
        ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=10.5, color="#777777")


def step_time(S, k, p):
    """k번째 걸음의 진행도 p(0~1)가 영상 속 몇 번째(소수점) 프레임인지"""
    return S["hs"][k] + p * (S["hs"][k + 1] - S["hs"][k])


def draw_panel(ax, S, k, p, subtitle):
    """한 방향의 내 걸음 + 정상 걸음(회색)을 실제로 걷는 방향으로 그린다"""
    near, far, _ = S["doll"].pose(p, GROUND)
    u = user_at(S, step_time(S, k, p))
    face = np.array([S["direction"], 1])               # ← 보행이면 좌우를 뒤집어 왼쪽을 보게
    draw_ghost(ax, near * face, far * face)
    draw_user(ax, S, {side: pts * face for side, pts in u.items()})
    ax.legend(loc="upper right" if S["direction"] == 1 else "upper left", fontsize=8)
    clean_axis(ax, f"{WALK_KR[S['direction']]} 보행 · {SIDE_KR[S['side']]} 다리", subtitle)


def draw_empty_panel(ax, direction, message):
    clean_axis(ax, f"{WALK_KR[direction]} 보행")
    ax.text(0, 0, message, ha="center", va="center", fontsize=12, color="#777777")


def make_video_figure():
    """영상 한 장면의 화면 배치: 왼→오 · 오→왼 스켈레톤 / 한 줄 안내"""
    fig = plt.figure(figsize=(12, 7), dpi=100)            # 1200 x 700 픽셀
    grid = fig.add_gridspec(2, 2, height_ratios=[2.2, 0.12])
    axes = {
        1: fig.add_subplot(grid[0, 0]),                  # 왼 → 오 보행
        -1: fig.add_subplot(grid[0, 1]),                 # 오 → 왼 보행
        "text": fig.add_subplot(grid[1, :]),
    }
    return fig, axes


def draw_frame(axes, steps_by_dir, i, p, empty_msg):
    """i번째 장면 묶음(걸음)에서 진행도 p인 순간을 그린다 (아래 안내 문구 칸은 save_video에서 한 번만 그림)"""
    for direction in (1, -1):
        axes[direction].cla()
        steps = steps_by_dir[direction]
        if not steps:
            draw_empty_panel(axes[direction], direction, empty_msg[direction])
            continue
        if i < len(steps):
            S, k = steps[i]
            subtitle = f"측정한 {len(steps)}번 중 {i + 1}번째"
            draw_panel(axes[direction], S, k, p, subtitle)
        else:
            # 걸음 수가 적은 쪽은 마지막 걸음이 끝난 자세에서 멈춰 둔다
            S, k = steps[-1]
            subtitle = f"측정한 {len(steps)}번을 모두 보여줬어요 · 멈춤"
            draw_panel(axes[direction], S, k, 0.999, subtitle)


# ── 3. 스켈레톤 비교 영상 저장 (mp4) ──────────────
def save_video(segments, path="comparison.mp4"):
    # 방향별로 (구간, 걸음 번호) 목록 만들기 — 같은 방향 구간이 여러 개면 이어 붙임
    #   믿을 수 있는 걸음(valid)만 영상에 넣는다
    steps_by_dir = {1: [], -1: []}
    for S in segments:
        steps_by_dir[S["direction"]] += [(S, k) for k, step in enumerate(S["steps"]) if step["valid"]]
    n_steps = max(len(v) for v in steps_by_dir.values())     # 걸음이 더 많은 쪽에 맞춤
    if n_steps == 0:
        raise ValueError("믿을 수 있는 걸음이 하나도 없어 비교 영상을 만들 수 없어요.")
    found = {S["direction"] for S in segments}
    empty_msg = {d: (f"{WALK_KR[d]} 구간에서\n믿을 수 있는 걸음을 찾지 못했어요" if d in found
                     else f"{WALK_KR[d]} 방향으로 걸은 구간을\n찾지 못했어요") for d in (1, -1)}

    fig, axes = make_video_figure()
    axes["text"].axis("off")                 # 아래 안내 문구는 모든 장면에서 같으므로 한 번만 그린다
    axes["text"].text(0.5, 0.5, GUIDE, fontsize=10, ha="center", va="center", linespacing=1.7,
                      color="#444444")
    frames_per_step = int(SECONDS_PER_STEP * VIDEO_FPS)
    total = n_steps * frames_per_step

    draw_frame(axes, steps_by_dir, 0, 0, empty_msg)     # 첫 장면을 한 번 그려서
    fig.tight_layout()                       # 칸 배치를 한 번만 계산 (매 장면 하면 느려짐)

    writer = imageio.get_writer(path, fps=VIDEO_FPS, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=1)
    done = 0
    for i in range(n_steps):                                 # 걸음 하나씩 (두 방향 동시에)
        for j in range(frames_per_step):
            draw_frame(axes, steps_by_dir, i, j / frames_per_step, empty_msg)
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]   # 그림 → 픽셀 배열
            writer.append_data(frame)
            done += 1
        print(f"  영상 만드는 중... {done}/{total} 장면")
    writer.close()
    plt.close(fig)
    print(f"스켈레톤 비교 영상을 {path}로 저장했어요.")


# ── 4. 좌우 무릎 곡선 이미지 저장 (png) ───────────
GRID = np.linspace(0, 100, 101)        # 한 걸음을 0~100%로 101칸 나눔
TOE_OFF = 60                           # 정상 보행에서 발끝이 땅에서 떨어지는 시점 (한 걸음의 약 60%)
MIN_DIFF_DEG = 10                      # 좌우 차이가 이 각도 이상이고
DIFF_SE_TIMES = 2                      # 걸음 간 흔들림으로 계산한 오차 범위의 이 배수보다 클 때만 '경향' 문구를 띄운다


def step_curve(S, k):
    """k번째 걸음의 무릎 각도를 0~100% 진행도 101칸으로 다시 맞춘다 (걸음마다 길이가 달라도 겹칠 수 있게)"""
    start, end = S["hs"][k], S["hs"][k + 1]
    idx = np.arange(start, end + 1)
    ph = (idx - start) / (end - start) * 100
    values = S["knee"][idx]
    ok = np.isfinite(values)
    return np.interp(GRID, ph[ok], values[ok])


def mark_phases(ax, curves, top):
    """그래프 배경에 '발이 땅에 닿아 있는 구간 / 발이 공중에 있는 구간'과 주요 순간을 표시"""
    ax.axvspan(0, TOE_OFF, color="#f3efe6", zorder=0)
    ax.axvspan(TOE_OFF, 100, color="#e8f0f7", zorder=0)
    ax.text(TOE_OFF / 2, top - 3, "발이 땅에 닿아 있는 구간 (디딤기)", ha="center", va="top",
            fontsize=11, color="#7a6a4f", fontweight="bold")
    ax.text((TOE_OFF + 100) / 2, top - 3, "발이 공중에 있는 구간 (흔듦기)", ha="center", va="top",
            fontsize=11, color="#4f6a7a", fontweight="bold")

    # 정상 곡선에서 '디딜 때 살짝 굽히는 곳'과 '가장 많이 굽히는 곳'의 위치를 찾아 표시
    x, y = curves["phase"].values * 100, curves["knee"].values
    stance = (x >= STANCE_WIN[0] * 100) & (x <= STANCE_WIN[1] * 100)
    load_x = x[stance][np.argmax(y[stance])]
    peak_x = x[np.argmax(y)]
    events = [
        (0, "① 발뒤꿈치가\n땅에 닿음"),
        (load_x, "② 체중을 받으며\n살짝 굽힘"),
        (TOE_OFF, "③ 발끝이 떨어짐\n(정상 약 60%)"),
        (peak_x, "④ 발을 들며\n가장 많이 굽힘"),
    ]
    for ex, label in events:
        ax.axvline(ex, color="#999999", linestyle=":", linewidth=1, zorder=1)
        ax.text(ex + 0.8, top - 13, label, fontsize=9, color="#555555", va="top", linespacing=1.3)


def side_values(segments, key):
    """다리별로 믿을 수 있는 걸음들의 값(예: 발 들 때 최대 굽힘) 목록과 정상값을 모은다"""
    values, normal = {}, {}
    for S in segments:
        for step in S["steps"]:
            if step["valid"]:
                values.setdefault(S["side"], []).append(step[key])
        if S["steps"] and key in S["normal"]:
            normal.setdefault(S["side"], []).append(S["normal"][key])
    return values, {side: float(np.mean(v)) for side, v in normal.items()}


def lr_result(values, min_diff):
    """좌우 차이를 판단한다 (무릎 곡선 이미지·좌우 비교 이미지·B 코드가 모두 같은 규칙).

    차이가 min_diff 이상이고, 걸음 간 흔들림으로 계산한 오차 범위의 2배보다 클 때만 "big".
    돌려주는 값: (상태, 오른쪽 평균 - 왼쪽 평균)
        상태: "one" 한쪽만 측정 / "few" 다리당 2걸음 미만 / "big" 차이 경향 / "small" 오차 범위 안
    """
    if "right" not in values or "left" not in values:
        return "one", float("nan")
    r, l = np.array(values["right"]), np.array(values["left"])
    diff = r.mean() - l.mean()
    if len(r) < 2 or len(l) < 2:
        return "few", diff
    se = np.sqrt(r.var(ddof=1) / len(r) + l.var(ddof=1) / len(l))     # 평균 차이의 오차 범위
    big = abs(diff) >= min_diff and abs(diff) > DIFF_SE_TIMES * se
    return ("big" if big else "small"), diff


def lr_sentence(values):
    """무릎 곡선 이미지 아래에 붙일 좌우 판단 문구 (짧게)"""
    state, diff = lr_result(values, MIN_DIFF_DEG)
    if state == "one":
        return "한쪽만 측정돼 비교 불가"
    if state == "few":
        return "걸음 수가 적어 판단 안 함"
    if state == "big":
        less = "오른쪽" if diff < 0 else "왼쪽"
        return f"좌우 차이 {abs(diff):.0f}° · {less}이 덜 굽히는 경향"
    return f"좌우 차이 {abs(diff):.0f}° · 오차 범위 안 (뚜렷한 차이 아님)"


def knee_notes(segments):
    """무릎 곡선 이미지 아래에 붙일 구간별 숫자 + 좌우 판단 문구"""
    lines = []
    for key, label in [("stance_peak", "② 체중 받을 때"), ("swing_peak", "④ 발 들 때 최대")]:
        values, normal = side_values(segments, key)
        parts = [f"{SIDE_KR[side]} {np.mean(values[side]):.0f}°" for side in ["right", "left"] if side in values]
        normal_avg = np.mean(list(normal.values()))
        lines.append(f"{label}   " + " · ".join(parts) + f" · 정상 약 {normal_avg:.0f}°    →  "
                     + lr_sentence(values))
    return lines


def save_knee_curves(segments, path="knee_curves.png"):
    """다리별로 믿을 수 있는 걸음들의 무릎 곡선(얇은 선)과 평균(굵은 선)을 정상 범위와 함께 그린다"""
    by_side = {}
    for S in segments:
        for k, step in enumerate(S["steps"]):
            if step["valid"]:
                by_side.setdefault(S["side"], []).append(step_curve(S, k))
    used = [S for S in segments if S["steps"]]
    curves = sum(S["curves"] for S in used) / len(used)       # 측정한 구간들의 속도 맞춤 기준 평균

    fig, ax = plt.subplots(figsize=(12, 7.4), dpi=100)
    top = 90
    mark_phases(ax, curves, top)
    x = curves["phase"] * 100
    ax.fill_between(x, curves["knee"] - curves["knee_sd"], curves["knee"] + curves["knee_sd"],
                    color=GHOST, alpha=0.45, zorder=2,
                    label=f"정상 범위 (같은 속도로 걷는 건강한 {GROUP_KR[used[0]['group']]})")
    ax.plot(x, curves["knee"], color="#6f7777", linewidth=1.5, label="정상 평균", zorder=3)

    for side in ["right", "left"]:
        if side not in by_side:
            continue
        lines = np.array(by_side[side])
        for line in lines:                                     # 걸음 하나하나 (얇은 선)
            ax.plot(GRID, line, color=SIDE_COLOR[side], linewidth=1, alpha=0.3, zorder=4)
        ax.plot(GRID, lines.mean(axis=0), color=SIDE_COLOR[side], linewidth=3, zorder=5,
                label=f"{SIDE_KR[side]} 무릎 ({len(lines)}걸음 평균, 얇은 선 = 각 걸음)")

    ax.set_xlim(0, 100)
    ax.set_ylim(-10, top)
    ax.set_xlabel("한 걸음 진행도 (%)    0% = 발뒤꿈치가 땅에 닿는 순간  →  100% = 같은 발이 다시 닿는 순간",
                  fontsize=10.5)
    ax.set_ylabel("무릎 굽힘 (°)   0° = 쭉 편 상태", fontsize=10.5)
    ax.set_title("좌우 무릎 굽힘 곡선 비교", fontsize=15, fontweight="bold", pad=12)
    ax.legend(loc="center left", bbox_to_anchor=(0.005, 0.47), fontsize=9.5, framealpha=0.95)
    ax.spines[["top", "right"]].set_visible(False)
    notes = knee_notes(segments)
    fig.text(0.01, 0.105, "\n".join(notes), fontsize=10.5, color="#222222", va="top", linespacing=1.7)
    fig.text(0.01, 0.012, "※ 오른쪽 = 왼 → 오 보행, 왼쪽 = 오 → 왼 보행에서 측정  ·  참고용이며 진단이 아니에요",
             fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    print(f"좌우 무릎 곡선을 {path}로 저장했어요.")


# ── 5. 좌우 비교 요약 이미지 저장 (png) ───────────
def save_summary(segments, path="summary.png", table_path="step_summary.csv"):
    rows = []
    for n, S in enumerate(segments, start=1):
        for k, step in enumerate(S["steps"], start=1):
            rows.append({"segment": n, "direction": S["direction"], "side": S["side"],
                         "step": k, **step})
    table = pd.DataFrame(rows)
    table.to_csv(table_path, index=False)              # 뺀 걸음도 이유(problem)와 함께 기록해 둔다

    good = table[table["valid"]]
    if good.empty:
        raise ValueError("믿을 수 있는 걸음이 하나도 없어 요약 이미지를 만들 수 없어요.")
    per_side = good.groupby("side")[["stance_peak", "swing_peak", "step_time"]].mean()
    counts = good.groupby("side").size()
    dropped = table[~table["valid"]].groupby("side").size()
    print(per_side.round(2))

    # (열 이름, 그래프 제목, 정상 점선 표시 여부, 단위, 좌우 판단의 최소 차이)
    items = [
        ("stance_peak", "디딜 때 무릎 최대 굽힘 (°)", True, "°", MIN_DIFF_DEG),
        ("swing_peak", "발 들 때 무릎 최대 굽힘 (°)", True, "°", MIN_DIFF_DEG),
        ("step_time", "한 걸음 걸린 시간 (초)", False, "초", 0),    # 시간은 오차 범위 조건만 본다
    ]
    judge_kr = {"big": ("좌우 차이 경향 있음", "#c0392b"),
                "small": ("오차 범위 안 (뚜렷한 차이 아님)", "#555555"),
                "few": ("걸음 수가 적어 판단 안 함", "#555555")}
    # 지표별 (다리별 걸음 값 목록, 다리별 정상 기준) — 무릎 곡선 이미지와 같은 함수 사용
    by_key = {key: side_values(segments, key) for key, *_ in items}
    sides = [s for s in ["right", "left"] if s in per_side.index]
    group_kr = GROUP_KR[next(S["group"] for S in segments if S["steps"])]

    fig = plt.figure(figsize=(12, 7), dpi=100)
    grid = fig.add_gridspec(2, 3, height_ratios=[3, 0.3])
    fig.suptitle("좌우 비교 요약 (걸음 평균)", fontsize=16, fontweight="bold")

    lines = []                                          # 맨 아래 안내 문구
    for col, (key, label, has_normal, unit, min_diff) in enumerate(items):
        ax = fig.add_subplot(grid[0, col])
        values = [per_side.loc[s, key] for s in sides]
        bars = ax.bar([f"{SIDE_KR[s]}\n({counts[s]}걸음)" for s in sides], values,
                      color=[SIDE_COLOR[s] for s in sides], width=0.5)
        ax.set_xlim(-0.75, 1.75)
        ax.bar_label(bars, fmt="%.1f", fontsize=12, label_type="center", color="white",
                     fontweight="bold")                # 막대 안쪽 가운데에 표시 (정상 점선과 겹치지 않게)
        if has_normal:
            for x, side in enumerate(sides):
                ax.hlines(by_key[key][1][side], x - 0.35, x + 0.35, colors="#555555",
                          linestyles="--", label=f"정상 (같은 속도, {group_kr})" if x == 0 else None)
            ax.legend(fontsize=9, loc="lower right")
        ax.set_title(label, fontsize=12)
        tops = values + ([by_key[key][1][s] for s in sides] if has_normal else [])
        ax.set_ylim(0, max(tops) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)

        if len(sides) == 2:                                     # 그래프 바로 아래에 차이와 판단을 짧게
            r, l = per_side.loc["right", key], per_side.loc["left", key]
            bigger = "오른쪽이 큼" if r > l else "왼쪽이 큼" if r < l else "같음"
            state, _ = lr_result(by_key[key][0], min_diff)
            text, color = judge_kr[state]
            ax.text(0.5, -0.17, f"차이 {abs(r - l):.1f}{unit} ({bigger})", transform=ax.transAxes,
                    ha="center", va="top", fontsize=11)
            ax.text(0.5, -0.245, text, transform=ax.transAxes, ha="center", va="top",
                    fontsize=11, color=color, fontweight="bold")

    ax_note = fig.add_subplot(grid[1, :])
    ax_note.axis("off")
    if len(sides) < 2:
        lines.append(f"이번 영상에서는 {SIDE_KR[sides[0]]} 다리만 측정됐어요. "
                     "왕복으로 한 방향에 3걸음 이상 걸으면 좌우를 비교할 수 있어요.")
    if len(dropped):
        lines.append("좌표 오류로 뺀 걸음: " + ", ".join(f"{SIDE_KR[s]} {n}개" for s, n in dropped.items())
                     + " (이유는 step_summary.csv)")
    lines.append("※ 좌우 차이가 측정 오차보다 확실히 클 때만 '차이 경향 있음'으로 표시  ·  참고용이며 진단이 아니에요"
                 if len(sides) == 2 else "※ 참고용이며 진단이 아니에요")
    ax_note.text(0.5, 0, "\n".join(lines), fontsize=10, va="bottom", ha="center", color="#555555",
                 linespacing=1.7)

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"좌우 비교 요약을 {path}로 저장했어요.")
    return table


# ── 6. 웹사이트(D)가 부를 함수: CSV 하나 → 영상 + 이미지 2장 ──
def make_comparison(csv_path, metadata_path=None, age=None, video_path="comparison.mp4",
                    curve_path="knee_curves.png", summary_path="summary.png"):
    """csv_path: A의 landmarks_raw_filtered_for_BC.csv,  metadata_path: 같은 영상의 metadata.json
    age: 사용자 나이 (50세 이상이면 고령자 기준, 안 넣으면 젊은 성인 기준)

    돌려주는 값: (영상 파일, 무릎 곡선 이미지, 좌우 비교 이미지, 걸음별 표)
    """
    segments = analyze(csv_path, metadata_path, age)
    save_video(segments, video_path)
    save_knee_curves(segments, curve_path)
    table = save_summary(segments, summary_path)
    return video_path, curve_path, summary_path, table


if __name__ == "__main__":
    # ← 다른 영상으로 바꾸려면 두 파일 경로만, 나이를 바꾸려면 age만 수정
    make_comparison("data/7/landmarks_raw_filtered_for_BC.csv", "data/7/metadata.json", age=25)
