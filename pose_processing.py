"""A 담당: 보행 MP4 -> 12개 관절 CSV + 스켈레톤 MP4.

기존 D Streamlit 호출 인터페이스 유지:
    process_video(video_path, out_dir, progress_callback=None)
        -> (landmarks.csv 경로, skeleton.mp4 경로)

landmarks.csv: 기존 28개 열(frame,time_s,fps, 좌우 12관절 x/y, detected) 유지.
추가로 관절별 visibility/presence/usable 열을 제공한다.
landmarks_pixels.csv: B/C용 픽셀 좌표와 usable/visibility.
원본 좌표는 절대로 자동 보간하지 않는다.
"""
import json
import os
import shutil
import subprocess
import urllib.request
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SIDES = ("left", "right")
JOINT_INDEX = {
    "shoulder": (11, 12),
    "hip": (23, 24),
    "knee": (25, 26),
    "ankle": (27, 28),
    "heel": (29, 30),
    "foot_index": (31, 32),
}
JOINTS = tuple(JOINT_INDEX)
# 선택한 12개 관절만 연결하여 스켈레톤 표시
CONNECTIONS = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
]
LEFT_IDS = {11, 23, 25, 27, 29, 31}
RIGHT_IDS = {12, 24, 26, 28, 30, 32}
COLOR_LEFT = (249, 139, 79)     # OpenCV BGR
COLOR_RIGHT = (61, 138, 255)
COLOR_TORSO = (230, 230, 230)

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_NAMES = {0: "lite", 1: "full", 2: "heavy"}
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{n}/float16/latest/pose_landmarker_{n}.task"
)
VISIBILITY_THRESHOLD = 0.5   # 초기 사용 가능 표시 기준 (검증된 오차 기준은 아님)
PRESENCE_THRESHOLD = 0.5


def _ensure_model(model_complexity):
    if model_complexity not in MODEL_NAMES:
        raise ValueError("model_complexity는 0(lite), 1(full), 2(heavy)만 허용합니다.")
    name = MODEL_NAMES[model_complexity]
    path = MODEL_DIR / f"pose_landmarker_{name}.task"
    if path.exists() and path.stat().st_size > 1_000_000:
        return str(path)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    url = MODEL_URL.format(n=name)
    part = Path(str(path) + ".part")
    try:
        urllib.request.urlretrieve(url, str(part))
        if part.stat().st_size <= 1_000_000:
            raise RuntimeError("다운로드한 모델 파일이 너무 작습니다.")
        part.replace(path)
    except Exception as exc:
        if part.exists():
            part.unlink()
        raise RuntimeError(
            f"모델 다운로드 실패: {exc}\n직접 다운로드하여 저장: {path}\n주소: {url}"
        ) from exc
    return str(path)


def _open_landmarker(model_complexity):
    from mediapipe.tasks.python import BaseOptions, vision
    with open(_ensure_model(model_complexity), "rb") as f:
        model_bytes = f.read()
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _ffmpeg_exe():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def _to_h264(raw_path, out_path):
    exe = _ffmpeg_exe()
    if exe is None:
        return False
    cmd = [
        exe, "-y", "-i", str(raw_path), "-vcodec", "libx264",
        "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
        "-movflags", "+faststart", "-an", str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    return (result.returncode == 0 and os.path.exists(out_path)
            and os.path.getsize(out_path) > 0)


def _score(landmark, attr):
    value = getattr(landmark, attr, None)
    if value is None:
        return None
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _draw_skeleton(frame, landmarks, w, h):
    def point(i):
        lm = landmarks[i]
        x, y = _score(lm, "x"), _score(lm, "y")
        v, p = _score(lm, "visibility"), _score(lm, "presence")
        if (x is None or y is None or not (0 <= x <= 1 and 0 <= y <= 1)
                or (v is not None and v < 0.4)
                or (p is not None and p < 0.4)):
            return None
        return round(x * w), round(y * h)

    thick = max(2, min(w, h) // 250)
    for a, b in CONNECTIONS:
        pa, pb = point(a), point(b)
        if pa is None or pb is None:
            continue
        color = (COLOR_LEFT if a in LEFT_IDS and b in LEFT_IDS else
                 COLOR_RIGHT if a in RIGHT_IDS and b in RIGHT_IDS else COLOR_TORSO)
        cv2.line(frame, pa, pb, color, thick, cv2.LINE_AA)
    for i in sorted(LEFT_IDS | RIGHT_IDS):
        p = point(i)
        if p is not None:
            color = COLOR_LEFT if i in LEFT_IDS else COLOR_RIGHT
            cv2.circle(frame, p, thick + 2, color, -1, cv2.LINE_AA)


def _columns():
    joints = [(side, joint) for side in SIDES for joint in JOINTS]
    base = ["frame", "time_s", "fps"]
    # 팀원이 작성한 기존 landmarks.csv 컬럼 순서와 이름 그대로 유지
    coords = [f"{side}_{joint}_{axis}"
              for side, joint in joints for axis in ("x", "y")]
    quality = [f"{side}_{joint}_{field}"
               for side, joint in joints
               for field in ("visibility", "presence", "usable")]
    return base + coords + ["detected"] + quality


def process_video(video_path, out_dir, progress_callback=None, model_complexity=1):
    """MP4 -> (정규화된 좌표 landmarks.csv, skeleton.mp4) 경로를 반환.

    추가 생성물:
      landmarks_pixels.csv (B/C용 픽셀 좌표 및 관절별 usable 표시)
      metadata.json (영상 정보, 처리 조건, 검출 비율)

    영상 시간은 CFR(일정한 FPS)을 전제로 frame / fps로 계산한다.
    VFR 영상은 사전에 고정 FPS로 변환하는 것이 안전하다.
    """
    import mediapipe as mp

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not (np.isfinite(fps) and 5 <= fps <= 240):
        cap.release()
        raise ValueError("FPS를 확인할 수 없습니다. 영상 파일 또는 프레임 속도를 확인하세요.")
    if w <= 0 or h <= 0:
        cap.release()
        raise ValueError("영상 너비/높이를 확인할 수 없습니다.")

    raw_path = out_dir / "skeleton_raw.mp4"
    skeleton_path = out_dir / "skeleton.mp4"
    video_writer = cv2.VideoWriter(
        str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not video_writer.isOpened():
        cap.release()
        raise RuntimeError("스켈레톤 영상 저장기를 열 수 없습니다.")

    rows = []
    idx, last_ts = 0, -1
    try:
        with _open_landmarker(model_complexity) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                time_s = idx / fps
                ts = max(last_ts + 1, round(time_s * 1000))
                last_ts = ts
                result = landmarker.detect_for_video(image, ts)
                found = bool(result.pose_landmarks)
                row = {"frame": idx, "time_s": time_s, "fps": fps,
                       "detected": int(found)}

                for joint, (li, ri) in JOINT_INDEX.items():
                    for side, i in (("left", li), ("right", ri)):
                        prefix = f"{side}_{joint}"
                        if found:
                            lm = result.pose_landmarks[0][i]
                            x, y = _score(lm, "x"), _score(lm, "y")
                            visibility = _score(lm, "visibility")
                            presence = _score(lm, "presence")
                            usable = (x is not None and y is not None
                                      and 0 <= x <= 1 and 0 <= y <= 1
                                      and visibility is not None
                                      and visibility >= VISIBILITY_THRESHOLD
                                      and (presence is None
                                           or presence >= PRESENCE_THRESHOLD))
                            row[f"{prefix}_x"] = x
                            row[f"{prefix}_y"] = y
                            row[f"{prefix}_visibility"] = visibility
                            row[f"{prefix}_presence"] = presence
                            row[f"{prefix}_usable"] = int(usable)
                        else:
                            row[f"{prefix}_x"] = None
                            row[f"{prefix}_y"] = None
                            row[f"{prefix}_visibility"] = None
                            row[f"{prefix}_presence"] = None
                            row[f"{prefix}_usable"] = 0

                if found:
                    _draw_skeleton(frame, result.pose_landmarks[0], w, h)
                video_writer.write(frame)
                rows.append(row)
                idx += 1
                if progress_callback is not None and total > 0 and idx % 5 == 0:
                    progress_callback(min(idx / total, 0.99))
    finally:
        cap.release()
        video_writer.release()

    if not rows:
        raise ValueError("영상에서 프레임을 읽지 못했습니다.")

    df = pd.DataFrame(rows).reindex(columns=_columns())
    detected_rate = float(df["detected"].mean())
    if detected_rate == 0:
        raise ValueError("사람을 찾지 못했습니다. 전신이 화면에 보이는지 확인하세요.")
    if detected_rate < 0.8:
        warnings.warn(f"사람 검출 비율 {detected_rate:.1%}: 촬영 조건을 점검하세요.")

    # 원본 좌표 그대로 보존: 검출 실패 시 NaN -> CSV 빈칸
    csv_path = out_dir / "landmarks.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # B/C 담당이 각도/거리 계산에 사용하기 쉬운 픽셀 좌표 별도 저장
    pixels = df[["frame", "time_s", "fps", "detected"]].copy()
    for side in SIDES:
        for joint in JOINTS:
            prefix = f"{side}_{joint}"
            pixels[f"{prefix}_x_px"] = df[f"{prefix}_x"] * w
            pixels[f"{prefix}_y_px"] = df[f"{prefix}_y"] * h
            pixels[f"{prefix}_visibility"] = df[f"{prefix}_visibility"]
            pixels[f"{prefix}_usable"] = df[f"{prefix}_usable"]
    pixels_path = out_dir / "landmarks_pixels.csv"
    pixels.to_csv(pixels_path, index=False, encoding="utf-8-sig")

    metadata = {
        "input_video": str(video_path),
        "fps": fps, "width_px": w, "height_px": h,
        "frame_count_processed": idx, "duration_s_approx": idx / fps,
        "detection_rate": detected_rate,
        "model": MODEL_NAMES[model_complexity],
        "coordinate_system": "normalized x,y in landmarks.csv; pixels in landmarks_pixels.csv",
        "time_basis": "frame / fps (assumes constant frame rate)",
        "interpolation": "none; missing pose coordinates are blank",
        "visibility_threshold_for_usable": VISIBILITY_THRESHOLD,
        "presence_threshold_for_usable": PRESENCE_THRESHOLD,
        "camera_view": "MUST be filled by A after filming (side/front/back)",
        "mirror_applied": "MUST be checked by A",
        "calibration_cm_per_pixel": None,
        "joint_usable_fraction": {
            f"{side}_{joint}": round(float(df[f"{side}_{joint}_usable"].mean()), 4)
            for side in SIDES for joint in JOINTS
        },
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    if _to_h264(raw_path, skeleton_path):
        raw_path.unlink()
    else:
        warnings.warn("H.264 변환 불가: MP4V 사용. Streamlit 재생 문제 시 imageio-ffmpeg 설치.")
        raw_path.replace(skeleton_path)

    if progress_callback is not None:
        progress_callback(1.0)
    return str(csv_path), str(skeleton_path)


# D의 시연용 가짜 데이터 기능을 유지. 절대로 실제 분석 결과로 쓰면 안 됨.
def _dummy_landmarks(duration_s=10.0, fps=30):
    """UI 화면 점검 전용 가상 좌표(실제 측정 아님)."""
    n = int(duration_s * fps)
    t = np.arange(n) / fps
    omega = 2 * np.pi * 1.0
    data = {"frame": np.arange(n), "time_s": t,
            "fps": np.full(n, fps), "detected": np.ones(n, dtype=int)}
    for side, phase, amp in (("left", 0.0, 1.0), ("right", np.pi, 0.85)):
        hip_x, hip_y = 0.5, 0.45
        thigh = amp * 0.4 * np.sin(omega * t + phase)
        flex = amp * 0.6 * (1 + np.sin(omega * t + phase - 0.8)) / 2
        knee_x = hip_x + 0.22 * np.sin(thigh)
        knee_y = hip_y + 0.22 * np.cos(thigh)
        shank = thigh - flex
        ankle_x = knee_x + 0.22 * np.sin(shank)
        ankle_y = knee_y + 0.22 * np.cos(shank)
        points = {
            "shoulder": (np.full(n, hip_x), np.full(n, hip_y - 0.25)),
            "hip": (np.full(n, hip_x), np.full(n, hip_y)),
            "knee": (knee_x, knee_y), "ankle": (ankle_x, ankle_y),
            "heel": (ankle_x - 0.01, ankle_y + 0.02),
            "foot_index": (ankle_x + 0.05, ankle_y + 0.03),
        }
        for joint, (x, y) in points.items():
            data[f"{side}_{joint}_x"] = x
            data[f"{side}_{joint}_y"] = y
    return pd.DataFrame(data)


def process_video_dummy(video_path, out_dir, progress_callback=None):
    """D의 Streamlit UI 모의 실행만 지원. MediaPipe 분석이 아니다."""
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "landmarks.csv")
    skeleton_path = os.path.join(out_dir, "skeleton.mp4")
    _dummy_landmarks().to_csv(csv_path, index=False)
    shutil.copyfile(video_path, skeleton_path)
    if progress_callback:
        progress_callback(1.0)
    return csv_path, skeleton_path
