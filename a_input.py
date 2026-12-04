"""A가 보내준 관절 좌표 CSV를 B(gait_analysis)와 영상 코드(compare_view)가 같은 방식으로 읽게 해 주는 파일

A의 README(README_BC_먼저읽으세요.md)에서 정한 규칙을 코드로 옮긴 것이다.
    - 권장 입력: landmarks_raw_filtered_for_BC.csv  (+ 같은 영상의 metadata.json)
    - x, y는 0~1 정규화 좌표 -> metadata의 가로·세로 픽셀 수를 곱해 픽셀 좌표(_x_px, _y_px)로 바꾼다
    - 관절을 써도 되는지는 *_analysis_usable 로 판단한다 (원본 *_usable 이 아님)
    - 분석 구간은 segment_label 이 LR / RL 인 연속 구간 (그 안에서 사람이 안 잡힌 프레임은 좌표만 빈칸)
    - 빈칸은 0으로 바꾸거나 길게 메우지 않는다
    - 사람이 안 잡힌 프레임도 지우지 않는다 (지우면 회전·화면 밖 구간이 사라져 오는 길과 가는 길이 붙어 버림)

예전 형식(landmarks_pixels.csv, 이미 _x_px 열이 있는 표)도 그대로 읽을 수 있다.
"""
import json

import numpy as np
import pandas as pd

JOINTS = ["shoulder", "hip", "knee", "ankle", "heel", "foot_index"]
SIDES = ["left", "right"]
DIRECTION = {"LR": 1, "RL": -1}          # LR = 왼 -> 오 (+1),  RL = 오 -> 왼 (-1)


def load_a_csv(csv_path, metadata_path=None):
    """A의 CSV를 읽어 '픽셀 좌표 + 사용 가능 표시'가 정리된 표로 돌려준다.

    csv_path: landmarks_raw_filtered_for_BC.csv (또는 예전 landmarks_pixels.csv)
    metadata_path: 같은 영상의 metadata.json (정규화 좌표 파일이면 꼭 필요)
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")      # utf-8-sig: 맨 앞의 보이지 않는 BOM 문자를 지움

    # 1) 정규화 좌표(0~1) -> 픽셀 좌표
    #    가로(1920)와 세로(1080) 길이가 달라서, 정규화 좌표 그대로 각도를 재면 각도가 틀어진다.
    if "right_knee_x_px" not in df.columns:
        if metadata_path is None:
            raise ValueError("정규화 좌표 파일이라 metadata.json(영상 가로·세로 크기)이 필요해요.")
        with open(metadata_path, encoding="utf-8") as f:
            meta = json.load(f)
        px = {}
        for side in SIDES:
            for joint in JOINTS:
                px[f"{side}_{joint}_x_px"] = df[f"{side}_{joint}_x"] * meta["width_px"]
                px[f"{side}_{joint}_y_px"] = df[f"{side}_{joint}_y"] * meta["height_px"]
        df = pd.concat([df, pd.DataFrame(px)], axis=1)       # 새 열을 한꺼번에 붙인다

    # 2) 쓰면 안 되는 좌표는 빈칸으로, 사용 가능 표시는 *_analysis_usable 기준으로
    for side in SIDES:
        for joint in JOINTS:
            name = f"{side}_{joint}"
            if f"{name}_analysis_usable" in df.columns:
                ok = df[f"{name}_analysis_usable"] == 1
                df[f"{name}_usable"] = ok.astype(int)          # B 코드는 *_usable 을 보므로 같은 뜻으로 맞춘다
            elif f"{name}_usable" in df.columns:
                ok = df[f"{name}_usable"] == 1
            else:
                continue
            df.loc[~ok, [f"{name}_x_px", f"{name}_y_px"]] = np.nan

    # 3) [선택] A의 V2.2 구조 검사 결과가 있으면, 몸 구조가 틀린 프레임 전체를 뺀다
    if "whole_pose_geometry_bad" in df.columns:
        bad = df["whole_pose_geometry_bad"] == 1
        px_cols = [c for c in df.columns if c.endswith("_x_px") or c.endswith("_y_px")]
        df.loc[bad, px_cols] = np.nan
    return df


def segments_from_labels(df):
    """A가 붙인 구간 라벨로 '한 방향으로 걷는 구간' 목록을 만든다.

    LR 또는 RL 라벨이 이어지는 부분을 한 구간으로 본다.
    그 안에서 사람이 잠깐 안 잡힌 프레임(analysis_segment = 0)은 구간을 끊지 않고
    좌표만 빈칸으로 둔다. (5번 영상처럼 중간에 검출이 자주 끊기면 구간이 잘게 쪼개지는 것을 막음)

    돌려주는 값: [(시작 줄 번호, 끝 줄 번호+1, 방향 +1/-1), ...]
    라벨 열이 없는 예전 파일이면 None -> 각 코드가 직접 구간을 찾는다.
    """
    if "segment_label" not in df.columns or "analysis_segment" not in df.columns:
        return None
    labels = df["segment_label"].astype(str).to_numpy()
    use = np.isin(labels, list(DIRECTION))

    segments, i, n = [], 0, len(df)
    while i < n:
        if not use[i]:
            i += 1
            continue
        start = i
        while i < n and use[i] and labels[i] == labels[start]:     # 같은 라벨이 이어지는 동안
            i += 1
        segments.append((start, i, DIRECTION[labels[start]]))
    return segments
