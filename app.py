"""담당 D: Streamlit 메인 화면. 실행: streamlit run app.py

파이프라인
    A  process_video(video, out_dir)    -> landmarks.csv, skeleton.mp4 (+ landmarks_pixels.csv, metadata.json)
       a_input.load_a_csv(...)          -> 픽셀 좌표 + 쓰면 안 되는 좌표 빈칸 처리 (B, C, E가 같은 방식으로 읽음)
       geometry_guard_v22.apply_guard   -> 구조상 불가능한 자세 프레임 제외
    B  analyze_gait(pixels_df)          -> 무릎각, 착지, 보행주기 (왕복 구간별로 카메라 쪽 다리 계산)
    C  analyze_asymmetry(pixels_df, 위 B 결과 + 보조 정보) -> metrics, summary, steps, quality, warnings
    E  compare_view (analyze / save_video / save_knee_curves / save_summary)
       -> comparison.mp4, knee_curves.png, summary.png, 걸음 표
       (gait_doll.NormalDoll: 나이대·속도에 맞춘 정상 보행 인형과 내 걸음을 비교.
        정상 기준 파일은 make_normal_csv.py가 만든 normal_*_{Young|Older}*.csv)
"""
import json
import os
import tempfile

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from a_input import load_a_csv
from asymmetry import analyze_asymmetry
from gait_analysis import analyze_gait
from geometry_guard_v22 import apply_guard
from pose_processing import process_video
from PIL import Image

# 정상 보행 비교(compare_view)는 normal_speeds_{Young|Older}.csv, normal_curves_{Young|Older}_{S|C|F}.csv, fonts 폴더가 필요하다.
# 파일이 없거나 imageio/matplotlib이 없어도 앱 전체가 죽지 않게 가져오기 실패를 따로 받아 둔다.
try:
    import compare_view
    COMPARE_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001
    compare_view = None
    COMPARE_IMPORT_ERROR = exc

st.set_page_config(page_title="보행 비대칭 분석", page_icon="🚶", layout="wide")

SIDES = ("left", "right")
SIDE_KR = {"left": "좌", "right": "우"}

# 비대칭지수 단계 기준(%). 임시값이므로 C 담당과 상의해서 바꿀 것
LEVELS = [(10, "정상", "#2EB67D"), (20, "주의", "#F5B031"), (float("inf"), "확인 필요", "#E5484D")]

# config.toml 없이 코드만으로 쓰는 테마 색 (사이드바에서 선택)
THEMES = {
    "다크": {"bg": "#0E1117", "panel": "#1A1F2B", "text": "#E8EAED", "plotly": "plotly_dark"},
    "라이트": {"bg": "#FFFFFF", "panel": "#F3F5F9", "text": "#1F2430", "plotly": "plotly_white"},
}

CAMERA_VIEW = "side"   # 이 앱은 측면 영상만 지원한다 (C에 넘기는 metadata용)
KNEE_COVERAGE_MIN = 0.7   # 무릎각 유효 프레임 비율이 이보다 낮으면 "신뢰도 낮음"으로 표시한다 (값은 숨기지 않고 계산해서 보여준다)


def stretch(fn, *args, **kwargs):
    """Streamlit 버전에 따라 width / use_container_width 중 맞는 쪽을 쓴다."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def fmt(v, spec=".1f", unit="", empty="-"):
    """None/NaN은 empty로, 아니면 숫자를 문자열로. (가려진 다리는 NaN이 흔하다)"""
    if v is None or pd.isna(v):
        return empty
    return f"{format(v, spec)}{unit}"


def level_of(si):
    if pd.isna(si):
        return "계산 불가", "#8A8F98"
    for limit, label, color in LEVELS:
        if si < limit:
            return label, color
    return LEVELS[-1][1], LEVELS[-1][2]


def measured_sides(gait):
    """B가 실제로 계산한 쪽. 거의 다 가려진 다리는 B가 계산하지 않아 clean 표에 좌표가 없다."""
    return [s for s in SIDES if f"{s}_hip_x_px" in gait["clean"].columns]


# ---------- 영상 품질 · 분석 신뢰도 ----------
RELIABILITY_LEVELS = [(80, "높음", "#2EB67D"), (60, "보통", "#F5B031"), (0, "낮음", "#E5484D")]
# 객관적으로 잴 수 있는 핵심 항목. 선명도는 배경 무늬에 따라 달라지므로 상한 규칙에서 제외한다
CRITICAL_ITEMS = {"사람 인식 성공률", "밝기·대비", "걸음 수·영상 길이"}


def ramp(v, lo, hi):
    """v가 lo 이하면 0, hi 이상이면 1, 그 사이는 직선으로 증가."""
    return float(min(1.0, max(0.0, (v - lo) / (hi - lo))))


def video_quality(video_path, n_samples=40):
    """영상에서 일정 간격으로 프레임을 뽑아 선명도, 밝기, 대비를 잰다."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
    }
    step = max(1, total // n_samples) if total > 0 else 5
    blur, bright, contrast = [], [], []
    i = 0
    while len(blur) < n_samples:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.shape[1] > 640:  # 해상도에 따라 값이 달라지지 않게 폭 640으로 맞춘다
                scale = 640 / gray.shape[1]
                gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            blur.append(cv2.Laplacian(gray, cv2.CV_64F).var())
            bright.append(float(gray.mean()))
            contrast.append(float(gray.std()))
        i += 1
    cap.release()
    if not blur:
        return None
    info.update(blur=float(np.median(blur)), brightness=float(np.median(bright)), contrast=float(np.median(contrast)))
    return info


def reliability(df, gait, vq):
    """분석 신뢰도 점수(0~100)와 항목별 점수를 계산한다. 기준과 가중치는 모두 임시값.

    항목: (이름, 측정값 문구, 점수 0~1, 가중치). 측정할 수 없는 항목은 빼고 가중치를 다시 맞춘다.
        """
    items = []
    if "detected" in df.columns:
        det = float(df["detected"].mean())
        items.append(("사람 인식 성공률", f"{det:.0%}", ramp(det, 0.5, 0.95), 0.35))
    if vq:
        items.append(("영상 선명도", f"{vq['blur']:.0f}", ramp(vq["blur"], 20, 100), 0.15))
        bright = min(ramp(vq["brightness"], 20, 60), 1 - ramp(vq["brightness"], 190, 235))
        items.append(("밝기·대비", f"밝기 {vq['brightness']:.0f} / 대비 {vq['contrast']:.0f}", min(bright, ramp(vq["contrast"], 15, 40)), 0.15))
        res = min(ramp(min(vq["width"], vq["height"]), 240, 480), ramp(vq["fps"], 15, 24))
        items.append(("해상도·프레임률", f"{vq['width']}×{vq['height']}, {vq['fps']:.0f}fps", res, 0.10))
    sides = measured_sides(gait)
    counts = {s: len(gait["events"][s]) for s in sides}
    n_min = min(counts.values()) if counts else 0
    duration = float(df["time_s"].iloc[-1])
    steps = min(ramp(n_min, 2, 5), ramp(duration, 3, 8))
    count_text = " / ".join(f"{SIDE_KR[s]} {n}" for s, n in counts.items()) or "-"
    items.append(("걸음 수·영상 길이", f"접지 {count_text}, {duration:.1f}초", steps, 0.25))
    total_w = sum(w for *_, w in items)
    score = 100 * sum(s * w for _, _, s, w in items) / total_w
    # 핵심 항목이 나쁘면 다른 항목이 좋아도 평균에 묻히지 않게 등급 상한을 둔다
    worst = min(s for name, _, s, _ in items if name in CRITICAL_ITEMS)
    if worst < 0.25:
        score = min(score, 59)  # '낮음'
    elif worst < 0.5:
        score = min(score, 79)  # '높음'은 불가
    if any(name == "영상 선명도" and s < 0.25 for name, _, s, _ in items):
        score = min(score, 79)  # 많이 흐린 영상은 '높음' 불가 (배경에 따른 오판 가능성 때문에 '낮음'까지는 안 내림)
    return items, float(round(score))


def reliability_level(score):
    for limit, label, color in RELIABILITY_LEVELS:
        if score >= limit:
            return label, color
    return RELIABILITY_LEVELS[-1][1], RELIABILITY_LEVELS[-1][2]


# ---------- 사이드바 (테마 값이 CSS보다 먼저 필요해서 위에 둔다) ----------
with st.sidebar:
    st.header("1. 영상 업로드")
    uploaded = st.file_uploader("보행 영상 (mp4, mov, avi)", type=["mp4", "mov", "avi"])
    st.caption("측면(옆모습) 영상만 지원합니다. 무릎각 계산은 측면에서 촬영한 영상에서만 의미가 있습니다.")
    age_input = st.number_input("나이 (선택)", min_value=0, max_value=120, value=0, step=1,
                                help="정상 보행 비교 기준을 고르는 데 씁니다. 50세 이상이면 고령자 기준, 0(입력 안 함)이거나 50세 미만이면 젊은 성인 기준을 씁니다.")
    age_value = int(age_input) if age_input > 0 else None
    run = st.button("분석 시작", type="primary", disabled=uploaded is None)
    st.caption("처음 실행할 때는 MediaPipe 모델 파일을 내려받느라 시간이 조금 걸립니다. 전신이 보이는 옆모습 영상이 가장 정확합니다. 다리가 잘 안 보이는 구간이 많으면 '결과 분석' 탭에 경고가 표시됩니다.")

    with st.expander("🎨 화면 설정", expanded=True):
        theme_name = st.radio("테마", list(THEMES), horizontal=True)
        left_color = st.color_picker("좌 색상", "#4F8BF9")
        right_color = st.color_picker("우 색상", "#FF8A3D")
        chart_height = st.slider("그래프 높이", 280, 560, 380, step=20)
        show_warnings = st.checkbox("신뢰도 경고 표시", value=False,
                                    help="끄면 지표별 '⚠ 낮음' 표시와 경고 문구, 분석 신뢰도 '낮음' 경고를 숨깁니다. 값은 그대로 계산되며, '결과 분석' 탭의 분석 신뢰도 점수 표는 계속 보입니다.")

T = THEMES[theme_name]

# ---------- 스타일 ----------
st.markdown(
    f"""
<style>
.stApp {{ background: {T['bg']}; }}
[data-testid="stHeader"] {{ background: {T['bg']}; }}
[data-testid="stSidebar"] {{ background: {T['panel']}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
.stApp summary, .stApp small, .stApp span,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"],
[data-testid="stCaptionContainer"] {{ color: {T['text']} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: {T['bg']}; }}
.block-container {{ padding-top: 2rem; max-width: 1280px; }}
[data-testid="stMetric"] {{
    background: rgba(128,128,128,.12); border: 1px solid rgba(128,128,128,.25);
    border-radius: 14px; padding: .9rem 1.1rem;
}}
.section-title {{ font-size: 1.15rem; font-weight: 700; margin: 1.6rem 0 .4rem; color: {T['text']}; }}
button[data-baseweb="tab"] {{ font-size: 1.05rem; }}
/* 아래 두 규칙은 위쪽 글자색 규칙보다 뒤에 있어야 배너와 배지가 흰 글씨를 유지한다 */
.hero {{
    padding: 1.4rem 1.8rem; border-radius: 16px; margin-bottom: 1.2rem;
    background: linear-gradient(135deg, #4F8BF9 0%, #7C5CFC 100%);
}}
.hero h1, .hero p {{ color: #fff !important; margin: 0; }}
.hero h1 {{ font-size: 1.9rem; }}
.hero p {{ margin-top: .3rem; opacity: .9; }}
.pill {{ display: inline-block; padding: .15rem .7rem; border-radius: 999px;
        font-size: .85rem; font-weight: 600; margin-top: .4rem; color: #fff !important; }}
</style>
<div class="hero">
  <h1>🚶 보행 영상 기반 좌우 비대칭 분석</h1>
  <p>영상 업로드 → 관절 추적 → 보행주기 · 무릎각 · 좌우 비대칭 지표</p>
</div>
""",
    unsafe_allow_html=True,
)


# 무릎각 정리 기준. MediaPipe가 관절을 겹쳐 잡거나 화면 밖으로 나가는 프레임에서는 각도가 수학적으로 의미 없는 값(170도대)이 나온다.
KNEE_MAX_FLEXION = 100     # 걷는 중 무릎 굴곡은 보통 60~80도. 이보다 크면 좌표 오류로 본다
MIN_SEGMENT_RATIO = 0.5    # 허벅지·정강이 길이가 평소(중앙값)의 절반 미만이면 관절이 겹친 것으로 본다


def sanitize_knee_angles(df, gait):
    """신뢰할 수 없는 프레임의 무릎각을 비운다. 비우는 조건(하나라도 해당하면):
    1) 허벅지 또는 정강이가 평소 길이의 절반 미만 (발목이 무릎 위에 겹침 -> 각도 방향이 불안정)
    2) 굴곡각이 KNEE_MAX_FLEXION 초과
    3) 엉덩이·무릎·발목 중 화면 밖(좌표 < 0)에 있는 것이 있음
    4) 그 다리의 첫 착지 이전, 마지막 착지 이후 프레임 (완전한 보행주기 밖: 걷기 시작/끝, 화면 밖으로 나가는 구간)
    반환: (정리된 각도 표, {side: 비운 프레임 수})
    """
    angles = gait["angles"].copy()
    removed = {}
    for side in SIDES:
        col = f"{side}_knee"
        if col not in angles:
            continue

        def length(a, b):
            return np.hypot(df[f"{side}_{a}_x_px"] - df[f"{side}_{b}_x_px"],
                            df[f"{side}_{a}_y_px"] - df[f"{side}_{b}_y_px"]).reindex(angles.index)

        thigh, shank = length("hip", "knee"), length("knee", "ankle")
        bad = (thigh < MIN_SEGMENT_RATIO * thigh.median()) | (shank < MIN_SEGMENT_RATIO * shank.median())
        bad |= angles[col] > KNEE_MAX_FLEXION
        for joint in ("hip", "knee", "ankle"):
            for axis in "xy":
                bad |= (df[f"{side}_{joint}_{axis}_px"] < 0).reindex(angles.index)
        events = gait["events"].get(side, [])
        if len(events) >= 2:
            frames = df["frame"].reindex(angles.index)
            bad |= (frames < events[0]) | (frames > events[-1])
        removed[side] = int((bad & angles[col].notna()).sum())
        angles.loc[bad.fillna(False), col] = np.nan
    return angles, removed


def analyze_all(df, meta):
    """B -> C 순서로 분석한다.

    B가 돌려준 결과 중 C가 필요로 하는 것을 C가 읽는 형태로 맞춰 넘긴다.
      - events: B는 '프레임 번호'를 주므로 events_index_basis를 frame으로 지정한다 (C 기본값은 행 위치)
      - angle_convention: B의 무릎각은 굴곡각(0도 = 완전히 편 상태)
      - config.direction: B가 판단한 걷는 방향 (오른쪽 +1, 왼쪽 -1)
      - metadata: 영상 크기·fps와 촬영 방향 (C가 측면 영상인지 확인할 때 사용)
    """
    gait = analyze_gait(df)
    gait["angles"], gait["angles_removed"] = sanitize_knee_angles(df, gait)
    # C는 기준에 못 미치면 값을 비워 버린다(무릎 유효율 70%, 좌우 착지 각 3개). 이 앱은 값을 숨기지 않고
    # 계산해서 보여주고 신뢰도 낮음으로 표시하는 방침이므로, C의 기준은 최소로 낮추고 신뢰도 판정은 앱이 직접 한다.
    # (C 코드는 수정하지 않는다. 무릎각 유효 프레임 10개 미만은 C가 계속 제외한다.)
    config = {"events_index_basis": "frame", "min_knee_coverage": 0.01, "min_steps_per_side": 1}
    direction = {"right": 1, "left": -1}.get(gait["walk_direction"])
    if direction is not None:
        config["direction"] = direction
    gait_for_c = {
        "events": gait["events"],
        "angles": gait["angles"],
        "angle_convention": "flexion_deg",
        "cycle": gait["cycle"],
        "metadata": {**meta, "camera_view": CAMERA_VIEW},
        "config": config,
    }
    asym = analyze_asymmetry(df, gait_for_c)
    # 보폭 근사는 이 앱에서 쓰지 않는다: 행을 빼고, 평균 비대칭지수도 남은 지표(무릎·보행주기)로 다시 계산한다.
    kept = asym["metrics"][~asym["metrics"]["지표"].str.startswith("보폭")].reset_index(drop=True)
    si = kept["비대칭지수(%)"].dropna()
    asym["metrics"] = kept
    asym["summary"] = float(si.mean()) if len(si) else float("nan")
    return gait, asym


def apply_geometry_guard(pixels, normalized):
    """구조상 불가능한 자세(엉덩이가 무릎 아래, 발목이 무릎 위 등 2곳 이상)로 인식된 프레임을 분석에서 뺀다.

    - 가드(geometry_guard_v22)는 정규화 좌표 landmarks.csv를 읽으므로 그 표로 판정하고,
      B와 C가 쓰는 픽셀 표(landmarks_pixels.csv)에는 판정 결과만 옮긴다 (해당 프레임의 좌표를 비우고 usable=0).
    - 보간은 하지 않는다 (max_gap=0). A의 '원본 좌표는 자동 보간하지 않음' 원칙과 B의 자체 보간을 지키기 위해서다.
    - 가드가 실패해도 분석은 계속한다 (원본 표를 그대로 돌려주고 사유를 알린다).
    반환: (표, {"n_bad": 제외한 프레임 수, "frames": 프레임 번호 목록, "error": 실패 사유 또는 None})
    """
    try:
        guarded, _ = apply_guard(normalized, max_gap=0)
    except Exception as exc:
        return pixels, {"n_bad": 0, "frames": [], "error": str(exc)}
    bad_frames = guarded.loc[guarded["whole_pose_geometry_bad"] == 1, "frame"].astype(int).tolist()
    out = pixels.copy()
    mask = out["frame"].isin(bad_frames)
    out["whole_pose_geometry_bad"] = mask.astype(int)
    if mask.any():
        for col in out.columns:
            if col.endswith("_x_px") or col.endswith("_y_px"):
                out.loc[mask, col] = np.nan
            elif col.endswith("_usable"):
                out.loc[mask, col] = 0
    return out, {"n_bad": int(mask.sum()), "frames": sorted(bad_frames), "error": None}


def run_pipeline(file, age=None):
    """A 단계만 실행하고(오래 걸림) 결과를 dict로 돌려준다. B, C는 아래에서 설정이 바뀔 때마다 다시 계산한다."""
    work_dir = tempfile.mkdtemp(prefix="gait_")
    video_path = os.path.join(work_dir, file.name)
    with open(video_path, "wb") as f:
        f.write(file.getbuffer())

    bar = st.progress(0.0, text="영상 처리 중 (MediaPipe)...")
    try:
        csv_path, skeleton_path = process_video(video_path, work_dir, progress_callback=lambda p: bar.progress(p, text="영상 처리 중 (MediaPipe)..."))
    except (ImportError, ValueError, RuntimeError) as e:
        bar.empty()
        st.error(f"영상 처리에 실패했어요.\n\n{e}")
        return None
    out_dir = os.path.dirname(csv_path)
    pixels_path = os.path.join(out_dir, "landmarks_pixels.csv")
    metadata_path = os.path.join(out_dir, "metadata.json")
    # B, C, E는 정규화 좌표(landmarks.csv)가 아니라 픽셀 좌표(landmarks_pixels.csv)를 쓴다.
    # a_input.load_a_csv: usable=0인 관절 좌표를 빈칸으로 바꿔서 모든 모듈이 같은 기준으로 읽게 한다.
    df = load_a_csv(pixels_path, metadata_path)
    df, guard = apply_geometry_guard(df, pd.read_csv(csv_path))
    with open(metadata_path, encoding="utf-8") as f:
        meta = json.load(f)
    bar.progress(1.0, text="영상 처리 완료")
    bar.empty()

    bar = st.progress(0.0, text="정상 보행 비교 영상 생성 중...")
    comparison = build_comparison(df, out_dir, metadata_path, age,
                                  lambda p, msg="정상 보행 비교 영상 생성 중...": bar.progress(min(float(p), 1.0), text=msg))
    bar.empty()

    try:
        vq = video_quality(video_path)
    except Exception:  # 품질 측정이 실패해도 분석 결과는 보여준다
        vq = None
    return {"df": df, "meta": meta, "name": file.name, "video_quality": vq, "guard": guard,
            "comparison": comparison, "skeleton_path": skeleton_path, "age": age}


# ---------- 정상 보행 비교: compare_view + gait_doll ----------
# 분석 영상의 좌표(CSV)로 '내 걸음 vs 같은 속도로 걷는 정상 보행 인형' 비교 영상(mp4)과 좌우 요약(png)을 만든다.
# 정상 곡선은 걷는 속도에 맞춰 normal_curves_*.csv 사이를 보간해 쓴다 (gait_doll.blend_curves).


def build_comparison(df, out_dir, metadata_path=None, age=None, progress_callback=None):
    """비교 영상, 무릎 곡선, 요약 이미지, 걸음 표를 만든다. 실패해도 나머지 분석은 계속하도록 예외를 사유 문자열로 돌려준다.

    compare_view.make_comparison과 같은 순서(analyze -> save_video -> save_knee_curves -> save_summary)로 부르되,
    걸음 표(step_summary.csv)가 작업 폴더가 아니라 out_dir에 저장되도록 파일 경로를 직접 정한다.
    age: 50세 이상이면 고령자 기준, 없으면 젊은 성인 기준 (compare_view.normal_set_for)

    반환: {"video": bytes, "curve_png": bytes, "summary_png": bytes, "table": DataFrame, "group": str, "error": None}
          또는 {"error": 사유}
    """
    if compare_view is None:
        return {"error": f"정상 보행 비교 모듈을 불러오지 못했습니다: {COMPARE_IMPORT_ERROR}"}

    def report(p, msg):
        if progress_callback is not None:
            progress_callback(p, msg)

    try:
        table_in = df.copy()
        if "detected" not in table_in.columns:   # gait_doll.load_landmarks가 detected 열을 쓴다
            table_in["detected"] = 1
        csv_path = os.path.join(out_dir, "landmarks_for_compare.csv")
        table_in.to_csv(csv_path, index=False)
        video_path = os.path.join(out_dir, "comparison.mp4")
        curve_path = os.path.join(out_dir, "knee_curves.png")
        image_path = os.path.join(out_dir, "summary.png")
        table_path = os.path.join(out_dir, "step_summary.csv")

        report(0.05, "걸음 구간 분석 중...")
        segments = compare_view.analyze(csv_path, metadata_path, age)
        group = next((S["group"] for S in segments if S.get("steps")), compare_view.normal_set_for(age)[0])
        report(0.2, "정상 보행 비교 영상 생성 중... (시간이 걸립니다)")
        compare_view.save_video(segments, video_path)
        report(0.85, "무릎 곡선 그리는 중...")
        compare_view.save_knee_curves(segments, curve_path)
        report(0.95, "좌우 요약 그리는 중...")
        table = compare_view.save_summary(segments, image_path, table_path)
        report(1.0, "완료")
        with open(video_path, "rb") as f:
            video = f.read()
        with open(curve_path, "rb") as f:
            curve_png = f.read()
        with open(image_path, "rb") as f:
            png = f.read()
        return {"video": video, "curve_png": curve_png, "summary_png": png, "table": table,
                "group": group, "error": None}
    except Exception as exc:  # noqa: BLE001  (영상이 짧아 걷는 구간이 없는 경우 등)
        return {"error": str(exc)}


@st.cache_data(show_spinner=False)
def make_normal_doll_gif(age=None, n_frames=36):
    """정상 보행 인형만 보여 주는 예시 GIF (영상 업로드 전, '정상 보행 예시'용). 나이대 기준을 따른다. 실패하면 None."""
    if compare_view is None:
        return None
    try:
        import io

        _, normal_set = compare_view.normal_set_for(age)
        codes, ref_speeds, ref_curves = normal_set
        curves, _ = compare_view.blend_curves(float(np.median(ref_speeds)), codes, ref_speeds, ref_curves)
        doll = compare_view.NormalDoll(curves, {"L_th": 0.5, "L_sh": 0.5, "foot": 0.28})   # 평균적인 체형
        fig, ax = compare_view.plt.subplots(figsize=(3.6, 3.6), dpi=90)
        frames = []
        for i in range(n_frames):
            ax.cla()
            near, far, _dy = doll.pose(i / n_frames, compare_view.GROUND)
            compare_view.draw_ghost(ax, near, far)
            compare_view.clean_axis(ax, "정상 보행 모델 · 측면")
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        compare_view.plt.close(fig)
        out = io.BytesIO()
        frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:], duration=40, loop=0, disposal=2)
        return out.getvalue()
    except Exception:  # noqa: BLE001
        return None


# 결과는 session_state에 저장해서 화면이 다시 그려져도 재분석하지 않는다
if run and uploaded is not None:
    new_result = run_pipeline(uploaded, age_value)
    if new_result is not None:
        st.session_state["result"] = new_result

result = st.session_state.get("result")

if result is None:
    st.info("왼쪽 사이드바에서 영상을 올리고 '분석 시작'을 눌러 주세요.")
    st.markdown('<div class="section-title">정상 보행 모델 예시 · 측면</div>', unsafe_allow_html=True)
    st.caption("업로드한 영상이 없어도 정상 보행 모델이 어떻게 움직이는지 확인할 수 있습니다.")
    example_bytes = make_normal_doll_gif(age_value)
    if example_bytes:
        st.image(example_bytes, caption="정상 보행 모델 · 측면 (반복 재생)", width=320)
        st.caption("정상 보행 기준 곡선(normal_curves_*.csv)으로 움직이는 모델입니다. 영상을 분석하면 내 걸음과 같은 키·속도로 맞춰 비교합니다. "
                   "사이드바에 나이를 입력하면 나이대(젊은 성인/고령자)에 맞는 기준을 씁니다.")
    elif compare_view is None:
        st.error(f"정상 보행 모델을 불러오지 못했습니다: {COMPARE_IMPORT_ERROR}")
    else:
        st.error("정상 보행 예시를 생성하지 못했습니다.")
    st.stop()

df, meta = result["df"], result["meta"]
guard = result.get("guard", {"n_bad": 0, "frames": [], "error": None})
with st.spinner("보행 분석 중..."):
    gait, asym = analyze_all(df, meta)

metrics = asym["metrics"].copy()
# C가 표의 attrs에 품질 정보(numpy 정수 포함)를 넣어 두는데, Streamlit이 표를 화면용으로 바꿀 때
# 이 값을 JSON으로 만들다가 "int64 is not JSON serializable" 오류가 난다. 같은 정보는 asym["quality"]에 있으므로 비운다.
metrics.attrs = {}
angles = gait["angles"]
sides_m = measured_sides(gait)
n_valid_si = int(metrics["비대칭지수(%)"].notna().sum())


def low_reliability_flags(asym_result, gait_result, df):
    """지표 이름 -> '왜 신뢰도가 낮은지' 문구. 값은 숨기지 않고, 낮은 지표에 이 문구를 붙여 보여준다."""
    knee_names = ("무릎 가동범위 (도)", "무릎 최대 굴곡각 (도)")
    flags, knee_low = {}, {}

    def add(name, reason):
        flags[name] = f"{flags[name]}; {reason}" if name in flags else reason

    # 무릎각: 이 다리의 엉덩이가 보이는 구간(사람이 화면에 있는 구간) 중 B 무릎각이 유효한 프레임 비율
    angles = gait_result.get("angles")
    for side in SIDES:
        if angles is None or f"{side}_knee" not in angles or f"{side}_hip_x_px" not in df.columns:
            continue
        seen = np.flatnonzero(df[f"{side}_hip_x_px"].notna().to_numpy())
        if len(seen) == 0:
            continue
        ang = angles[f"{side}_knee"].to_numpy(float)[seen[0]:seen[-1] + 1]
        cov = float(np.isfinite(ang).mean())
        if cov < KNEE_COVERAGE_MIN:
            knee_low[side] = cov
    if knee_low:
        text = ", ".join(f"{SIDE_KR[side]} 무릎 유효 {v:.0%}" for side, v in knee_low.items())
        for name in knee_names:
            add(name, text)
    return flags


low_flags = low_reliability_flags(asym, gait, df) if show_warnings else {}
quality_items, quality_score = reliability(df, gait, result.get("video_quality"))
rel_label, rel_color = reliability_level(quality_score)


def style_fig(fig, ytitle, xtitle="시간 (s)"):
    fig.update_layout(
        template=T["plotly"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=T["text"]),
        height=chart_height,
        xaxis_title=xtitle,
        yaxis_title=ytitle,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    return fig


def show_chart(fig):
    # theme=None: Streamlit 기본 테마가 그래프 색을 덮어쓰지 않도록 함
    stretch(st.plotly_chart, fig, theme=None)


SIDE_COLOR = {"left": left_color, "right": right_color}

# 값이 작은 쪽이 "움직임이 제한된 쪽"으로 해석되는 지표 (보행주기는 방향 해석을 하지 않음)
LIMIT_KEYWORDS = ("가동범위", "굴곡각")


def smaller_side(row):
    """(작은 쪽 이름, 큰 값 대비 작은 값이 몇 % 작은지). 해석 대상이 아니면 None."""
    if not any(k in row["지표"] for k in LIMIT_KEYWORDS):
        return None
    l, r = row["좌"], row["우"]
    if pd.isna(l) or pd.isna(r) or max(l, r) <= 0 or l == r:
        return None
    return ("좌" if l < r else "우"), (abs(l - r) / max(l, r) * 100)


def weaker_side_summary(metrics_df):
    """비대칭이 뚜렷한(정상 기준 이상) 지표에서 어느 쪽 값이 더 작은지 세어 한 문장으로 만든다."""
    if metrics_df["비대칭지수(%)"].notna().sum() == 0:
        return None, "좌우를 모두 계산한 지표가 없어 비교할 수 없습니다. 가려진 다리가 많이 보이도록 반대 방향으로 걷는 영상도 분석해 주세요."
    threshold = LEVELS[0][0]
    votes = {"좌": 0, "우": 0}
    for _, row in metrics_df.iterrows():
        res = smaller_side(row)
        if res and row["비대칭지수(%)"] >= threshold:
            votes[res[0]] += 1
    if votes["좌"] == votes["우"]:
        return None, "뚜렷하게 한쪽으로 치우친 경향은 보이지 않습니다." if votes["좌"] == 0 else "좌우 어느 한쪽으로 일관되게 치우치지 않았습니다."
    side = "좌" if votes["좌"] > votes["우"] else "우"
    return side, f"{side}측 다리의 움직임이 상대적으로 작게 나타났습니다 ({votes[side]}개 지표)."


GENERAL_TIPS = [
    "시선은 정면 먼 곳을 보고, 턱을 가볍게 당기고 어깨를 편안하게 펴 주세요.",
    "팔을 자연스럽게 앞뒤로 흔들고, 발은 뒤꿈치 → 발바닥 → 앞꿈치 순서로 닿는다는 느낌으로 걸어 보세요.",
    "양쪽 발에 체중이 고르게 실리는지 의식해 보세요. 한쪽 어깨로만 가방을 메거나 다리를 한쪽으로만 꼬고 앉는 습관이 있다면 번갈아 쓰는 것이 좋습니다.",
    "같은 조건(옆모습, 전신, 밝은 곳)으로 일정 기간 뒤 다시 촬영해서 결과를 비교해 보세요.",
]


def posture_guidance(metrics_df, level_label, rel_label):
    """결과에 맞춘 걸음 습관 안내를 만든다.

    진단이나 치료 지시가 아니라 일상에서 의식해 볼 만한 습관 위주로 쓴다.
    반환: {"headline": str, "specific": [str], "general": [str], "caution": [str]}
    """
    threshold = LEVELS[0][0]
    headlines = {
        "정상": "좌우 균형이 비교적 잘 맞는 걸음입니다. 지금의 자세를 유지해 보세요.",
        "주의": "일부 지표에서 좌우 차이가 보입니다. 아래 습관을 의식하면서 걸어 보세요.",
        "확인 필요": "좌우 차이가 큰 편입니다. 아래 습관을 점검해 보고, 불편감이 있다면 전문가 상담을 권합니다.",
        "계산 불가": "좌우를 모두 계산하지 못해 비교는 아직 할 수 없습니다. 반대 방향으로 걷는 영상도 촬영해 보세요.",
    }

    specific, seen = [], set()
    for _, row in metrics_df.iterrows():
        si, name = row["비대칭지수(%)"], row["지표"]
        if pd.isna(si) or si < threshold:
            continue
        res = smaller_side(row)
        if res and ("가동범위" in name or "굴곡각" in name) and "knee" not in seen:
            seen.add("knee")
            specific.append(
                f"{res[0]}측 무릎의 움직임이 반대쪽보다 작게 측정되었습니다. 걸을 때 {res[0]}측 무릎도 반대쪽만큼 부드럽게 굽혔다 펴는 느낌으로 걸어 보고, 무릎이 발끝과 같은 방향을 향하는지 확인해 보세요."
            )
        elif "보행주기" in name and "cycle" not in seen:
            seen.add("cycle")
            specific.append("좌우 걸음 주기에 차이가 보입니다. 한쪽 발에 오래 머물지 않고 양발에 같은 시간 동안 체중을 싣는다는 느낌으로 리듬을 맞춰 보세요.")

    caution = ["걷거나 서 있을 때 통증, 저림, 한쪽 다리에 힘이 빠지는 느낌이 있다면 이 분석과 관계없이 의료진이나 물리치료사와 상담하세요."]
    if level_label == "확인 필요":
        caution.append("같은 조건으로 다시 촬영해도 비슷한 차이가 반복된다면 전문가 상담을 고려해 보세요.")
    if rel_label == "낮음":
        caution.append("분석 신뢰도가 낮아 결과가 부정확할 수 있습니다. 촬영 조건을 맞춰 다시 확인해 보세요.")

    return {"headline": headlines.get(level_label, ""), "specific": specific, "general": GENERAL_TIPS, "caution": caution}


def build_summary_text(name, avg, label, side_sentence, top, notes, guide=None):
    lines = [f"[보행 비대칭 분석 결과] {name}", f"평균 비대칭지수: {avg:.1f}% ({label})" if not pd.isna(avg) else "평균 비대칭지수: 계산 불가", side_sentence, "", "비대칭이 큰 지표 순위"]
    if top.empty:
        lines.append("(좌우를 모두 측정한 지표가 없습니다)")
    for i, (_, row) in enumerate(top.iterrows(), 1):
        lines.append(f"{i}. {row['지표']}: 좌 {row['좌']:.3f} / 우 {row['우']:.3f} → {row['비대칭지수(%)']:.1f}%")
    if guide:
        lines += ["", "걸음 습관 가이드"]
        if guide["headline"]:
            lines.append(guide["headline"])
        lines += [f"- {t}" for t in guide["specific"] + guide["general"]]
        lines += [f"* {t}" for t in guide["caution"]]
    lines += ["", "참고", *[f"- {n}" for n in notes], "- 2차원 영상 기반 참고용 지표이며 진단이 아닙니다. 판정 기준(10%, 20%)은 임시값입니다."]
    return "\n".join(lines)




tab_video, tab_result, tab_final = st.tabs(["🎬 스켈레톤 영상", "📊 결과 분석", "🏁 최종 결과"])

# ---------- 탭 1: 영상 (내 걸음 + 정상 보행 인형 비교 영상, 좌우 요약) ----------
with tab_video:
    st.caption(f"분석 파일: {result['name']}")

    skeleton_path = result.get("skeleton_path")
    if skeleton_path and os.path.exists(skeleton_path):
        st.markdown('<div class="section-title">관절 추적 영상 (스켈레톤)</div>', unsafe_allow_html=True)
        st.video(skeleton_path)
        st.caption("원본 영상 위에 추적한 관절(왼쪽 주황 / 오른쪽 파랑)을 그린 영상입니다.")

    comp = result.get("comparison") or {"error": "비교 영상이 만들어지지 않았습니다."}
    if comp.get("error"):
        st.warning(f"정상 보행 비교 영상을 만들지 못했습니다: {comp['error']}")
        st.caption("한 방향으로 3걸음 이상 걷는 측면 영상이 필요합니다.")
    else:
        st.markdown('<div class="section-title">정상 보행 비교 영상</div>', unsafe_allow_html=True)
        group_kr = compare_view.GROUP_KR.get(comp.get("group"), "") if compare_view else ""
        age_used = result.get("age")
        st.caption(f"비교 기준: 건강한 {group_kr}" + (f" (입력 나이 {age_used}세)" if age_used else " (나이 미입력 → 젊은 성인 기준)"))
        st.video(comp["video"])
        st.caption("왼쪽은 왼 → 오 보행, 오른쪽은 오 → 왼 보행입니다. 내 걸음(주황·파랑) 위에 나와 같은 키·박자·속도로 걷는 정상 걸음(회색)을 겹쳐 보여줍니다. "
                   "한 걸음을 약 3.5초로 늘려 천천히 보여줍니다.")
        st.markdown('<div class="section-title">좌우 무릎 굽힘 곡선</div>', unsafe_allow_html=True)
        st.image(comp["curve_png"])
        st.markdown('<div class="section-title">좌우 비교 요약</div>', unsafe_allow_html=True)
        st.image(comp["summary_png"])
        with st.expander("걸음별 표 (제외한 걸음과 이유 포함)"):
            stretch(st.dataframe, comp["table"], hide_index=True)
        dv1, dv2, dv3, dv4 = st.columns(4)
        dv1.download_button("비교 영상(mp4)", comp["video"], "comparison.mp4", "video/mp4")
        dv2.download_button("무릎 곡선(png)", comp["curve_png"], "knee_curves.png", "image/png")
        dv3.download_button("요약 이미지(png)", comp["summary_png"], "summary.png", "image/png")
        dv4.download_button("걸음별 표(csv)", comp["table"].to_csv(index=False).encode("utf-8-sig"), "step_summary.csv", "text/csv")

    i1, i2, i3, i4 = st.columns(4)
    i1.metric("영상 길이", f"{df['time_s'].iloc[-1]:.1f} s")
    i2.metric("프레임 수", f"{len(df):,}")
    i3.metric("사람 검출 비율", f"{meta['detection_rate']:.0%}")
    with i4:
        st.download_button("좌표 CSV (픽셀) 다운로드", df.to_csv(index=False).encode("utf-8-sig"), "landmarks_pixels.csv", "text/csv")
    if guard.get("error"):
        st.warning(f"자세 구조 검사를 적용하지 못했습니다 (원본 좌표로 분석함): {guard['error']}")
    elif guard["n_bad"]:
        st.caption(f"⚠ 구조상 불가능한 자세로 인식된 프레임 {guard['n_bad']}개를 분석에서 제외했습니다 "
                   f"(프레임 {', '.join(map(str, guard['frames'][:15]))}{' …' if guard['n_bad'] > 15 else ''}).")

# ---------- 탭 2: 결과 분석 (관절각 + 보행주기 + 비대칭을 한 화면에) ----------
with tab_result:
    label, color = level_of(asym["summary"])
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("평균 비대칭지수", fmt(asym["summary"], ".1f", " %", "계산 불가"))
        st.markdown(f'<span class="pill" style="background:{color}">{label}</span>', unsafe_allow_html=True)
    c2.metric("좌 보행주기", fmt(gait["cycle"]["left_s"], ".2f", " s", "측정 안 함"))
    c3.metric("우 보행주기", fmt(gait["cycle"]["right_s"], ".2f", " s", "측정 안 함"))
    c4.metric("분당 걸음 수", fmt(gait["cadence"], ".0f"))

    # B가 화면에 띄우라고 만든 경고 (측정한 다리 안내, 착지 부족 등)
    for w in gait["warnings"]:
        st.warning(w)
    if guard["n_bad"]:
        st.info(f"자세 구조 검사: 엉덩이·무릎·발목의 위아래가 뒤집힌 것처럼 잘못 인식된 프레임 {guard['n_bad']}개({guard['n_bad'] / len(df):.0%})를 계산에서 제외했습니다. "
                "그 프레임들의 값은 비어 있고, 다른 프레임으로 메우지 않았습니다.")
    if n_valid_si == 0:
        st.info("좌우를 모두 계산한 지표가 없어 비대칭지수를 계산하지 못했습니다. 한쪽 다리가 거의 가려졌거나 착지를 충분히 찾지 못한 경우입니다. 반대 방향으로 걸은 영상도 분석해 보세요.")

    # 관절각 / 보행주기: 좌우로 나란히
    st.markdown('<div class="section-title">관절각과 보행주기</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)

    with g1:
        st.caption("무릎 굴곡각 (시간에 따른 변화, 0도 = 완전히 편 상태)")
        fig = go.Figure()
        for side in sides_m:
            fig.add_scatter(x=angles["time_s"], y=angles[f"{side}_knee"], name=f"{SIDE_KR[side]} 무릎", line=dict(color=SIDE_COLOR[side], width=2.5))
        show_chart(style_fig(fig, "굴곡각 (도)"))

    with g2:
        st.caption("엉덩이 기준 발뒤꿈치의 앞쪽 거리와 착지 시점 (봉우리 = 착지)")
        clean = gait["clean"].set_index("frame")
        # 왕복 영상은 구간마다 걷는 방향이 다르므로, 프레임마다 방향(+1 오른쪽 / -1 왼쪽)을 구간 정보로 정한다
        direction = pd.Series(1.0, index=clean.index)
        for seg_info in gait["segments"]:
            in_seg = (clean.index >= seg_info["start_frame"]) & (clean.index <= seg_info["end_frame"])
            direction[in_seg] = 1.0 if seg_info["direction"] == "right" else -1.0
        fig = go.Figure()
        for side in sides_m:
            ahead = (clean[f"{side}_heel_x_px"] - clean[f"{side}_hip_x_px"]) * direction
            fig.add_scatter(x=clean["time_s"], y=ahead, name=f"{SIDE_KR[side]} 발뒤꿈치", line=dict(color=SIDE_COLOR[side], width=1.5), opacity=0.7)
            frames = gait["events"][side]
            if frames:
                # 이벤트는 '프레임 번호'이므로 표의 줄 번호가 아니라 frame 열로 찾는다
                fig.add_scatter(x=clean["time_s"].reindex(frames), y=ahead.reindex(frames), mode="markers", name=f"{SIDE_KR[side]} 접지", marker=dict(color=SIDE_COLOR[side], size=9, line=dict(color="white", width=1)))
        show_chart(style_fig(fig, "앞쪽 거리 (px)"))

    # 비대칭 지표: 표 + 막대 그래프
    st.markdown('<div class="section-title">좌우 비대칭 지표</div>', unsafe_allow_html=True)
    t1, t2 = st.columns([1, 1])

    if low_flags:
        st.warning("⚠ 일부 지표는 믿을 수 있는 데이터가 부족합니다. 값은 계산해서 보여드리지만 **참고용**으로만 보세요.\n\n"
                   + "\n".join(f"- **{name}**: {reason}" for name, reason in low_flags.items()))

    with t1:
        shown = metrics.copy()
        shown["신뢰도"] = ["⚠ 낮음" if name in low_flags else "" for name in shown["지표"]]
        styled = shown.style.format({"좌": "{:.3f}", "우": "{:.3f}", "비대칭지수(%)": "{:.1f}"}, na_rep="-")
        # matplotlib 없이 단계 색(반투명)을 칠한다. pandas 버전에 따라 map / applymap
        paint = getattr(styled, "map", None) or styled.applymap
        styled = paint(lambda v: f"background-color: {level_of(v)[1]}66; font-weight: 600", subset=["비대칭지수(%)"])
        stretch(st.dataframe, styled, hide_index=True)
        st.caption("비대칭지수 = |L − R| / (0.5 × (L + R)) × 100. 단계 기준(정상 <10%, 주의 <20%)은 임시값입니다. '-'는 계산하지 못했거나 비교할 수 없는 값입니다. '⚠ 낮음'은 값은 계산했지만 믿을 수 있는 데이터가 적다는 뜻입니다.")

    with t2:
        fig = go.Figure()
        si_vals = metrics["비대칭지수(%)"]
        fig.add_bar(x=metrics["지표"], y=si_vals, marker_color=[level_of(v)[1] for v in si_vals], text=["" if pd.isna(v) else f"{v:.1f}%" for v in si_vals], textposition="outside")
        fig.update_layout(showlegend=False)
        show_chart(style_fig(fig, "비대칭지수 (%)", xtitle=""))

    # B가 계산한 좌우 비교 (대칭각 + 오차 범위를 고려한 판단)
    with st.expander("좌우 비교 상세 (보행 분석 모듈 B: 대칭각 · 판단)"):
        comparison_b = gait["comparison"].copy()
        stretch(st.dataframe, comparison_b.style.format(
            {c: "{:.2f}" for c in ("좌", "우", "좌_편차", "우_편차", "대칭각(%)", "비대칭지수(%)")}, na_rep="-"), hide_index=True)
        st.caption("대칭각(%) = (45° − arctan(좌/우)) / 90° × 100 (Zifchock 외, 2008). 0%면 완전 대칭, +면 오른쪽 값이 큼, −면 왼쪽 값이 큼. "
                   "'판단'은 좌우 차이가 걸음 간 흔들림(오차 범위)의 2배보다 크고 최소 차이(각도 지표 10°)를 넘을 때만 '경향 있음'으로 표시합니다. 참고용이며 통계 검정이 아닙니다.")
        if gait["segments"]:
            seg_df = pd.DataFrame(gait["segments"]).rename(columns={
                "start_frame": "시작 프레임", "end_frame": "끝 프레임", "direction": "걷는 방향(화면)", "side": "측정한 다리"})
            stretch(st.dataframe, seg_df, hide_index=True)

    # 분석 신뢰도: 항목별 점수
    st.markdown('<div class="section-title">분석 신뢰도</div>', unsafe_allow_html=True)
    r1, r2 = st.columns([1, 3])
    with r1:
        st.metric("신뢰도 점수", f"{quality_score:.0f} / 100")
        st.markdown(f'<span class="pill" style="background:{rel_color}">{rel_label}</span>', unsafe_allow_html=True)
    with r2:
        rel_table = pd.DataFrame(
            [(name, text, round(s * 100), "양호" if s >= 0.8 else ("보통" if s >= 0.5 else "미흡")) for name, text, s, _ in quality_items],
            columns=["항목", "측정값", "점수(0~100)", "판정"],
        )
        stretch(st.dataframe, rel_table, hide_index=True)
    st.caption("각 항목 점수를 가중 평균한 값입니다 (인식률 35%, 걸음 수 25%, 선명도 15%, 밝기·대비 15%, 해상도·프레임률 10%). 단, 인식률·밝기·대비·걸음 수 중 하나가 매우 나쁘면 평균이 높아도 '낮음'(또는 '보통' 이하)으로 제한합니다. 기준과 가중치는 모두 임시값이며, 배경이 단조로운 영상은 선명도가 낮게 나올 수 있습니다.")

# ---------- 탭 3: 최종 결과 (결론만. 근거 그래프는 '결과 분석' 탭) ----------
with tab_final:
    avg = asym["summary"]
    label, color = level_of(avg)
    _, side_sentence = weaker_side_summary(metrics)
    ranked = metrics.dropna(subset=["비대칭지수(%)"]).sort_values("비대칭지수(%)", ascending=False)
    top = ranked.head(3)

    # 1) 한 줄 판정
    avg_text = f"{avg:.1f}%" if not pd.isna(avg) else "계산 불가"
    st.markdown(
        f"""<div style="border-left:8px solid {color}; background:rgba(128,128,128,.12);
        padding:1.2rem 1.5rem; border-radius:14px; color:{T['text']};">
        <div style="font-size:.95rem; opacity:.75;">평균 비대칭지수</div>
        <div style="font-size:2.2rem; font-weight:800; line-height:1.2;">{avg_text}
        <span class="pill" style="background:{color}; font-size:1rem; vertical-align:middle;">{label}</span></div>
        <div style="font-size:1.05rem; margin-top:.5rem;">{side_sentence}</div>
        <div style="font-size:.95rem; margin-top:.7rem; opacity:.9;">분석 신뢰도
        <span class="pill" style="background:{rel_color}; margin-top:0;">{rel_label} · {quality_score:.0f}점</span></div></div>""",
        unsafe_allow_html=True,
    )

    # 2) 신뢰도 안내 (항목별 상세는 '결과 분석' 탭)
    duration = float(df["time_s"].iloc[-1])
    count_text = ", ".join(f"{SIDE_KR[s]} {len(gait['events'][s])}회" for s in sides_m) or "-"
    notes = [
        f"분석 영상 {duration:.1f}초, 계산한 다리 {'/'.join(SIDE_KR[s] for s in sides_m)}, 접지 횟수 {count_text}",
        f"분석 신뢰도 {quality_score:.0f}점 ({rel_label})",
    ]
    if guard["n_bad"]:
        notes.append(f"구조상 불가능한 자세로 인식된 {guard['n_bad']}개 프레임을 계산에서 제외함")
    if low_flags:
        st.warning("⚠ 아래 지표는 믿을 수 있는 데이터가 부족해 **신뢰도가 낮습니다**. 값은 계산해서 보여드리지만 참고용으로만 보세요.\n\n"
                   + "\n".join(f"- **{name}**: {reason}" for name, reason in low_flags.items()))
        notes += [f"신뢰도 낮음 - {name}: {reason}" for name, reason in low_flags.items()]
    if show_warnings and rel_label == "낮음":
        weak = [name for name, _, s, _ in quality_items if s < 0.5]
        st.warning("분석 신뢰도가 낮습니다" + (f" (미흡한 항목: {', '.join(weak)})" if weak else "") + ". 결과는 참고용으로만 보고, 영상을 다시 촬영해 확인해 보세요.")
        notes.append("신뢰도가 낮아 결과 해석에 주의가 필요함")

    # 3) 비대칭이 큰 지표 상위 3개
    st.markdown('<div class="section-title">비대칭이 큰 지표 TOP 3</div>', unsafe_allow_html=True)
    if top.empty:
        st.info("좌우를 모두 계산한 지표가 없어 순위를 만들 수 없습니다. 반대 방향으로 걸은 영상도 분석해 보세요.")
    cols = st.columns(max(len(top), 1))
    for col, (_, row) in zip(cols, top.iterrows()):
        lv_label, lv_color = level_of(row["비대칭지수(%)"])
        with col:
            st.metric(row["지표"], f"{row['비대칭지수(%)']:.1f} %")
            st.caption(f"좌 {row['좌']:.3f}  /  우 {row['우']:.3f}")
            st.markdown(f'<span class="pill" style="background:{lv_color}">{lv_label}</span>', unsafe_allow_html=True)

    # 4) 지표별 방향 해석
    st.markdown('<div class="section-title">지표별 해석</div>', unsafe_allow_html=True)
    for _, row in metrics.iterrows():
        res = smaller_side(row)
        si = row["비대칭지수(%)"]
        lv_label, _ = level_of(si)
        tag = " · ⚠ 신뢰도 낮음(참고용)" if row["지표"] in low_flags else ""
        if res:
            st.markdown(f"- **{row['지표']}**: {res[0]}측이 반대쪽보다 약 {res[1]:.0f}% 작음 · {lv_label}{tag}")
        elif pd.isna(si):
            st.markdown(f"- **{row['지표']}**: 좌 {fmt(row['좌'], '.2f')} / 우 {fmt(row['우'], '.2f')} · 한쪽만 계산되어 비교 불가{tag}")
        else:
            st.markdown(f"- **{row['지표']}**: 좌 {row['좌']:.2f} / 우 {row['우']:.2f} (차이 {si:.1f}%) · {lv_label}{tag}")

    # 4-2) 걸음 습관 가이드: 결과에 맞춰 좋은 자세를 유도하는 안내
    guide = posture_guidance(metrics, label, rel_label if show_warnings else "")
    st.markdown('<div class="section-title">걸음 습관 가이드</div>', unsafe_allow_html=True)
    if guide["headline"]:
        st.markdown(f"**{guide['headline']}**")
    if guide["specific"]:
        st.markdown("**이번 결과에서 눈에 띄는 점**")
        for tip in guide["specific"]:
            st.markdown(f"- {tip}")
    st.markdown("**걸을 때 이렇게 해 보세요**")
    for tip in guide["general"]:
        st.markdown(f"- {tip}")
    st.info("\n\n".join(guide["caution"]))

    # 5) 해석상의 한계
    with st.expander("해석할 때 유의할 점", expanded=True):
        st.markdown(
            "- 카메라 한 대로 찍은 2차원 영상 분석이라 각도가 실제 값과 다를 수 있습니다.\n"
            "- 측면 영상에서는 카메라 반대쪽 다리가 몸에 가려질 수 있습니다. 잘 보이는 프레임이 적은 다리는 경고가 표시되니, 그 경우 좌우 비교는 참고용으로만 보세요.\n"
            "- 촬영 각도, 영상 길이, 관절 인식 상태에 따라 결과가 달라질 수 있습니다.\n"
            "- 해부학적 좌우와 영상 반전 여부는 좌표만으로는 확정할 수 없습니다.\n"
            "- 평균 비대칭지수는 서로 다른 지표의 평균이며 임상 판정 점수가 아닙니다. 판정 기준(정상 <10%, 주의 <20%)은 임시값입니다.\n"
            "- 참고용 지표이며 진단이 아닙니다."
        )

    # 6) 다운로드
    summary_text = build_summary_text(result["name"], avg, label, side_sentence, top, notes, guide)
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("요약 텍스트 다운로드", summary_text.encode("utf-8"), "gait_summary.txt", "text/plain")
    d2.download_button("지표 표 CSV 다운로드", metrics.to_csv(index=False).encode("utf-8-sig"), "gait_metrics.csv", "text/csv")
