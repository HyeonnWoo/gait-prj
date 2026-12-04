"""C: MediaPipe 영상 투영 보폭과 좌우 비대칭. Python 3.10+, numpy, pandas.

calc_asymmetry(df, gait_result) -> {"metrics": DataFrame, "summary": float}
원본 D 인터페이스는 그대로 유지. 상세 근거는 analyze_asymmetry()로 조회한다.
px 거리는 같은 프레임의 양쪽 뒤꿈치 수평 간격이며 3D 지면 보폭이 아니다.
입력 규격, B 이벤트 인덱스 기준 및 제한은 README.html 참조.
"""
from collections.abc import Mapping
import math
import numpy as np
import pandas as pd

SIDES = ("left", "right")
FEET = ("ankle", "heel", "foot_index")
COLUMNS = ["지표", "좌", "우", "비대칭지수(%)"]
STEP_COLUMNS = ["frame", "row_index", "time_s", "side", "source", "status",
                "reason", "heel_step_px", "ankle_step_px", "toe_step_px",
                "landmark_spread_px", "step_time_s", "timing_sensitivity_px"]
DEFAULTS = {"visibility_threshold": 0.5, "presence_threshold": 0.5,
            "min_knee_coverage": 0.7, "min_steps_per_side": 3,
            "min_step_time_s": 0.20, "max_step_time_s": 1.5,
            "smooth_window": 5, "min_peak_prominence_px": 12.0,
            "min_same_side_interval_s": 0.5,
            "events_index_basis": "row"}


def _number(value):
    if isinstance(value, (bool, np.bool_)):
        return float("nan")
    try:
        result = float(value)
        return result if math.isfinite(result) else float("nan")
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def symmetry_index(left, right):
    """양수/0 유효쌍의 SI(%). 결측, 음수, 0/0에는 NaN."""
    left, right = _number(left), _number(right)
    if not (math.isfinite(left) and math.isfinite(right)) or min(left, right) < 0:
        return float("nan")
    mean = 0.5 * (left + right)
    return abs(left - right) / mean * 100 if mean > 0 else float("nan")


def _numeric(values, n):
    try:
        a = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        return a if len(a) == n else np.full(n, np.nan)
    except (TypeError, ValueError):
        return np.full(n, np.nan)


def _runs(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _smooth(values, connected, window=5):
    """관측된 연속 구간만 평활화. 결측 구간과 프레임 공백을 연결하지 않는다."""
    out = np.full(len(values), np.nan)
    mask = np.isfinite(values)
    for start, end in _runs(mask):
        # split again at frame/time discontinuities
        boundaries = [start] + [i for i in range(start + 1, end) if not connected[i]] + [end]
        for a, b in zip(boundaries, boundaries[1:]):
            if b - a >= window:
                out[a:b] = pd.Series(values[a:b]).rolling(window, center=True,
                                                        min_periods=window).median()
    return out


def _peaks(y, times, prominence, min_interval):
    """연속 구간의 plateau 중앙 극대값. SciPy 의존성 없이 후보만 검출."""
    candidates = []
    for a, b in _runs(np.isfinite(y)):
        i = a + 1
        while i < b - 1:
            end = i
            while end + 1 < b and y[end + 1] == y[i]:
                end += 1
            if end < b - 1 and y[i] > y[i - 1] and y[end] > y[end + 1]:
                k = (i + end) // 2
                lo, hi = max(a, k - 12), min(b, k + 13)
                prom = min(y[k] - np.min(y[lo:k + 1]), y[k] - np.min(y[k:hi]))
                if prom >= prominence:
                    candidates.append((k, float(prom)))
            i = end + 1
    selected = []
    for k, prom in sorted(candidates, key=lambda z: -z[1]):
        if all(abs(times[k] - times[j]) >= min_interval for j in selected):
            selected.append(k)
    return sorted(selected)


def _prepare(df, metadata, config, warnings):
    if not isinstance(df, pd.DataFrame):
        warnings.append("df가 DataFrame이 아니므로 빈 입력으로 처리했습니다.")
        df = pd.DataFrame()
    d = df.copy(deep=True).reset_index(drop=True)
    n = len(d)
    frames = _numeric(d.get("frame", np.arange(n)), n)
    if "frame" not in d:
        warnings.append("frame 열이 없어 행 번호를 임시 프레임으로 사용했습니다.")
    fps = _number(metadata.get("fps"))
    if not math.isfinite(fps) or fps <= 0:
        v = _numeric(d.get("fps", []), n)
        valid_fps = v[np.isfinite(v) & (v > 0)]
        fps = float(np.median(valid_fps)) if len(valid_fps) else float("nan")
    times = _numeric(d.get("time_s", []), n)
    if not np.isfinite(times).all() and math.isfinite(fps) and fps > 0:
        if "time_s" not in d:
            times = frames / fps
            warnings.append("time_s가 없어 frame/fps로 시간을 만들었습니다(CFR 가정).")
    diffs = np.diff(times)
    if (not math.isfinite(fps) or fps <= 0) and len(diffs) and np.isfinite(diffs).all() and (diffs > 0).all():
        fps = 1 / float(np.median(diffs))
    order_ok = (n > 0 and np.isfinite(frames).all() and (frames == np.floor(frames)).all()
                and (np.diff(frames) > 0).all() and np.isfinite(times).all()
                and (diffs > 0).all())
    if not order_ok:
        warnings.append("프레임/시간이 비어 있거나 중복·역순·비정상입니다. 공간 분석을 중단했습니다.")
    connected = np.r_[False, (np.diff(frames) == 1) & (diffs > 0)] if n else np.array([], bool)
    if n > 1 and math.isfinite(fps) and fps > 0:
        connected[1:] &= diffs <= 1.6 / fps
    width, height = _number(metadata.get("width_px")), _number(metadata.get("height_px"))
    explicit_px = any(c.endswith("_x_px") for c in d.columns)
    bare_unit = config.get("coordinate_unit", metadata.get("coordinate_unit", "normalized"))
    unit_ok = explicit_px or bare_unit == "px" or (width > 0 and height > 0)
    if not unit_ok:
        warnings.append("정규화 좌표를 px로 바꿀 영상 크기가 없습니다. px/cm 지표는 비웁니다.")
    joints, quality = {}, {}
    for side in SIDES:
        for joint in ("shoulder", "hip", "knee") + FEET:
            name = f"{side}_{joint}"
            suffix = "_px" if name + "_x_px" in d else ""
            xy = np.column_stack([_numeric(d.get(name + "_" + axis + suffix, []), n)
                                  for axis in ("x", "y")])
            if not suffix and bare_unit != "px":
                xy *= np.array([width, height])
            valid = np.isfinite(xy).all(axis=1) & unit_ok
            fields = []
            if "detected" in d:
                valid &= _numeric(d.detected, n) == 1
            for field, threshold in (("usable", 1), ("visibility", config["visibility_threshold"]),
                                     ("presence", config["presence_threshold"])):
                col = name + "_" + field
                if col in d:
                    score = _numeric(d[col], n)
                    valid &= np.isfinite(score) & (score >= threshold) & (score <= 1)
                    fields.append(field)
            if math.isfinite(width) and width > 0 and math.isfinite(height) and height > 0:
                valid &= (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
            xy[~valid] = np.nan
            joints[name] = xy
            quality[name] = {"usable_frames": int(valid.sum()), "fraction": float(valid.mean()) if n else 0.0,
                             "longest_missing_frames": max([b - a for a, b in _runs(~valid)], default=0),
                             "confidence_fields": fields}
    if not any(q["confidence_fields"] for q in quality.values()):
        warnings.append("관절 신뢰도 열이 없습니다. 가려짐 검증이 제한됩니다.")
    hip = np.mean(np.stack([joints[s + "_hip"] for s in SIDES]), axis=0)
    valid_hip = np.isfinite(hip[:, 0])
    direction = _number(config.get("direction"))
    if direction not in (-1, 1):
        if valid_hip.sum() >= 10:
            h = hip[valid_hip, 0]
            displacement = float(np.median(h[-5:]) - np.median(h[:5]))
            direction = int(np.sign(displacement)) if abs(displacement) > 30 else None
        else:
            direction = None
    else:
        direction = int(direction)
    if direction is None:
        warnings.append("진행 방향을 확인할 수 없습니다. direction=1 또는 -1이 필요합니다.")
    motion = _smooth(hip[:, 0], connected, 9)
    delta = np.diff(motion)
    finite = np.isfinite(delta)
    reverse_fraction = (float(np.mean(delta[finite] * direction < -1))
                        if direction and finite.any() else None)
    turning = reverse_fraction is not None and reverse_fraction > 0.12
    if turning:
        warnings.append("역방향 이동/회전이 의심되어 공간 분석을 보류합니다. 보행 구간을 나눠 주세요.")
    view = str(config.get("camera_view", metadata.get("camera_view", "unknown"))).lower()
    blocked_view = view in ("front", "back", "frontal", "rear", "전면", "후면")
    if view not in ("side", "sagittal", "측면"):
        warnings.append("측면 촬영이 확정되지 않았습니다. 수평 투영 간격만 해석 가능합니다.")
    if blocked_view:
        warnings.append("전면/후면 영상에는 이 측면 수평 보폭 공식을 적용하지 않습니다.")
    # Foot length and cross-side continuity are anomaly screens, not identity verification.
    foot_lengths, jump_frames, swap_frames = {}, [], []
    for side in SIDES:
        a, b = joints[side + "_heel"], joints[side + "_foot_index"]
        lengths = np.linalg.norm(a - b, axis=1)
        finite_lengths = lengths[np.isfinite(lengths)]
        foot_lengths[side] = float(np.median(finite_lengths)) if len(finite_lengths) else None
        for name in FEET:
            arr = joints[side + "_" + name]
            move = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            threshold = max(40.0, 2 * (foot_lengths[side] or 20.0))
            jump_frames += (np.flatnonzero((move > threshold) & connected[1:]) + 1).tolist()
    l, r = joints["left_ankle"], joints["right_ankle"]
    for i in range(1, n):
        if not connected[i] or not np.isfinite(np.r_[l[i-1], r[i-1], l[i], r[i]]).all():
            continue
        direct = np.linalg.norm(l[i]-l[i-1]) + np.linalg.norm(r[i]-r[i-1])
        crossed = np.linalg.norm(l[i]-r[i-1]) + np.linalg.norm(r[i]-l[i-1])
        if direct > 30 and crossed < 0.45 * direct and np.linalg.norm(l[i-1]-r[i-1]) > 20:
            swap_frames.append(i)
    if swap_frames:
        warnings.append("좌우 ID 전환 의심 프레임이 있습니다. 자동으로 좌우를 바꾸지 않았습니다.")
    warnings.append("해부학적 좌우와 영상 반전 여부는 좌표만으로 확정할 수 없습니다.")
    return {"df": d, "n": n, "frames": frames, "times": times, "fps": fps, "connected": connected,
            "joints": joints, "hip": hip, "direction": direction,
            "spatial_ok": bool(order_ok and unit_ok and direction and not blocked_view and not turning),
            "quality": quality, "view": view, "turning": turning,
            "reverse_fraction": reverse_fraction, "foot_lengths": foot_lengths,
            "jump_rows": sorted(set(jump_frames)), "swap_rows": swap_frames,
            "unit_ok": bool(unit_ok), "order_ok": bool(order_ok)}


def _events_from_b(events, p, config, warnings):
    """기존 int 배열은 row 위치. frame/time은 명시적 레코드로 받는다."""
    entries, rejected = [], []
    if isinstance(events, pd.DataFrame):
        events = events.to_dict("records")
    if isinstance(events, Mapping):
        for side in SIDES:
            values = events.get(side, [])
            if isinstance(values, (list, tuple, np.ndarray, pd.Series)) and np.ndim(values) != 0:
                entries.extend((side, value) for value in values)
            elif values is not None:
                rejected.append({"side": side, "reason": "events_side_not_sequence", "value": repr(values)})
    elif isinstance(events, (list, tuple)):
        for e in events:
            if isinstance(e, Mapping):
                entries.append((e.get("side"), e))
            else:
                rejected.append({"reason": "flat_event_needs_side_record", "value": repr(e)})
    else:
        rejected.append({"reason": "events_bad_container", "value": repr(events)})
    parsed, seen = [], set()
    for side, item in entries:
        reason, index = None, None
        if side not in SIDES:
            reason = "unknown_side"
        else:
            basis, value = config["events_index_basis"], item
            if isinstance(item, Mapping):
                event_type = str(item.get("type", "heel_strike")).lower()
                if event_type not in ("heel_strike", "hs", "initial_contact", "contact"):
                    reason = "not_initial_contact"
                keys = [k for k in ("frame", "time_s", "index") if k in item]
                if len(keys) != 1:
                    reason = "exactly_one_event_locator_required"
                else:
                    key = keys[0]
                    basis, value = {"frame": "frame", "time_s": "time", "index": "row"}[key], item[key]
            v = _number(value)
            if not reason and not math.isfinite(v):
                reason = "nonfinite_event"
            if not reason and basis == "time":
                if not p["order_ok"]:
                    reason = "bad_time_axis"
                else:
                    index = int(np.argmin(abs(p["times"] - v)))
                    tolerance = 0.51 / p["fps"] if p["fps"] > 0 else 0.02
                    if abs(p["times"][index] - v) > tolerance:
                        reason = "event_time_outside_tolerance"
            elif not reason:
                if basis not in ("row", "frame") or v != math.floor(v):
                    reason = "event_not_integer_or_unknown_basis"
                elif basis == "row":
                    index = int(v)
                    if index < 0 or index >= p["n"]:
                        reason = "row_out_of_bounds"
                else:
                    matches = np.flatnonzero(p["frames"] == v)
                    if len(matches) != 1:
                        reason = "frame_not_unique_or_missing"
                    else:
                        index = int(matches[0])
        if not reason and (side, index) in seen:
            reason = "duplicate_event"
        if reason:
            rejected.append({"side": side, "value": repr(item), "reason": reason})
        else:
            seen.add((side, index))
            parsed.append({"index": index, "side": side, "source": "team_b", "detector_reason": ""})
    if rejected:
        warnings.append(f"B 이벤트 {len(rejected)}개를 형식/범위/중복 등의 이유로 제외했습니다.")
    return sorted(parsed, key=lambda e: e["index"]), rejected


def _detect_events(p, config):
    if not p["spatial_ok"]:
        return []
    out = []
    for side in SIDES:
        signals = {}
        for joint in FEET:
            rel = p["direction"] * (p["joints"][side + "_" + joint][:, 0] - p["hip"][:, 0])
            signals[joint] = _smooth(rel, p["connected"], config["smooth_window"])
        peaks = {j: _peaks(v, p["times"], config["min_peak_prominence_px"],
                          config["min_same_side_interval_s"]) for j, v in signals.items()}
        for i in peaks["heel"]:
            corroborated = all(any(abs(p["times"][i] - p["times"][j]) <= 0.20 for j in peaks[k])
                               for k in ("ankle", "foot_index"))
            out.append({"index": i, "side": side, "source": "auto_candidate",
                        "detector_reason": "" if corroborated else "landmark_peak_disagreement"})
    return sorted(out, key=lambda e: e["index"])


def _measure(events, p, config):
    records = []
    for e in events:
        i, side = e["index"], e["side"]
        reasons = [e["detector_reason"]] if e["detector_reason"] else []
        if not p["spatial_ok"]:
            reasons.append("unsafe_coordinate_or_view_or_direction")
        values = {}
        for joint, label in zip(FEET, ("ankle", "heel", "toe")):
            a, b = p["joints"][side + "_" + joint][i], p["joints"][("right" if side == "left" else "left") + "_" + joint][i]
            values[label] = float((a[0] - b[0]) * (p["direction"] or 1))
        if not all(math.isfinite(x) for x in values.values()):
            reasons.append("missing_or_low_confidence_foot_landmark")
        elif min(values.values()) <= 0:
            reasons.append("landing_foot_not_forward_in_all_landmarks")
        for s in SIDES:
            heel, toe = p["joints"][s + "_heel"][i], p["joints"][s + "_foot_index"][i]
            length = float(np.linalg.norm(heel - toe))
            typical = p["foot_lengths"][s]
            if typical and math.isfinite(length) and not 0.35 * typical <= length <= 2.5 * typical:
                reasons.append("implausible_foot_geometry")
        if any(abs(i - j) <= 2 for j in p["jump_rows"] + p["swap_rows"]):
            reasons.append("tracking_jump_or_swap_near_event")
        # Require a short usable context around the landing; no gap interpolation.
        a, b = max(0, i - 2), min(p["n"], i + 3)
        if b - a < 5 or not p["connected"][a + 1:b].all():
            reasons.append("discontinuous_event_context")
        for s in SIDES:
            if not all(np.isfinite(p["joints"][s + "_" + j][a:b]).all() for j in FEET):
                reasons.append("occluded_event_context")
                break
        spread = float(np.ptp(list(values.values()))) if all(map(math.isfinite, values.values())) else float("nan")
        typical = max([v for v in p["foot_lengths"].values() if v] or [20.0])
        if math.isfinite(spread) and spread > max(25.0, typical):
            reasons.append("landmark_distance_disagreement")
        lengths = []
        for j in range(a, b):
            lx = p["joints"][side + "_heel"][j, 0]
            rx = p["joints"][("right" if side == "left" else "left") + "_heel"][j, 0]
            lengths.append(float((lx - rx) * (p["direction"] or 1)))
        sensitivity = max(abs(v - values["heel"]) for v in lengths) if np.isfinite(lengths).all() else float("nan")
        records.append({"frame": int(p["frames"][i]) if np.isfinite(p["frames"][i]) else None,
                        "row_index": i, "time_s": float(p["times"][i]), "side": side, "source": e["source"],
                        "status": "rejected" if reasons else "candidate", "reason": ";".join(dict.fromkeys(reasons)),
                        "heel_step_px": values["heel"], "ankle_step_px": values["ankle"], "toe_step_px": values["toe"],
                        "landmark_spread_px": spread, "step_time_s": float("nan"), "timing_sensitivity_px": sensitivity})
    # Validate chronology using immediate raw neighbours; never bridge rejected events/gaps.
    base_valid = [r["status"] != "rejected" for r in records]
    for k, record in enumerate(records):
        if record["status"] == "rejected":
            continue
        e = events[k]
        plausible = []
        for j in (k - 1, k + 1):
            if j < 0 or j >= len(events):
                continue
            a, b = sorted((e["index"], events[j]["index"]))
            dt = abs(p["times"][b] - p["times"][a])
            pair_ok = (base_valid[j] and events[j]["side"] != e["side"]
                       and config["min_step_time_s"] <= dt <= config["max_step_time_s"]
                       and p["connected"][a + 1:b + 1].all())
            # The path must contain observed bilateral heels, preventing gap bridging.
            pair_ok = pair_ok and all(np.isfinite(p["joints"][s + "_heel"][a:b+1]).all() for s in SIDES)
            plausible.append(pair_ok)
            if pair_ok and j == k - 1:
                record["step_time_s"] = float(dt)
        if not any(plausible):
            record["status"], record["reason"] = "rejected", "no_plausible_adjacent_opposite_contact"
    return pd.DataFrame(records, columns=STEP_COLUMNS)


def _angles_and_cycles(gait, p, steps, config, warnings):
    angles = gait.get("angles", {})
    angle_stats = {s: (float("nan"), float("nan")) for s in SIDES}
    convention = gait.get("angle_convention", "unknown")
    if convention not in ("flexion_deg", "interior_deg") and isinstance(angles, (Mapping, pd.DataFrame)) and len(angles):
        warnings.append("B 각도 정의가 미확정입니다. ROM만 가능하며 최대 굴곡각은 비웁니다.")
    for s in SIDES:
        if not isinstance(angles, (Mapping, pd.DataFrame)):
            continue
        values = angles.get(s + "_knee", [])
        if p["n"] == 0:
            continue
        # Arrays are in input row order, never silently align by a possibly unrelated index.
        try:
            a = _numeric([_number(v) for v in values], p["n"])
        except TypeError:
            a = np.full(p["n"], np.nan)
        valid = np.isfinite(a) & (a >= 0) & (a <= 180) & np.isfinite(p["joints"][s + "_knee"]).all(axis=1)
        if valid.sum() < 10 or valid.mean() < config["min_knee_coverage"]:
            if np.isfinite(a).any():
                warnings.append(f"{s} 무릎 각도는 좌표/각도 유효율 부족으로 제외했습니다.")
            continue
        a = a[valid]
        if convention == "interior_deg":
            a = 180 - a
        angle_stats[s] = (float(np.ptp(a)), float(a.max()) if convention in ("flexion_deg", "interior_deg") else float("nan"))
    cycle = gait.get("cycle", {})
    cycles = {}
    for s in SIDES:
        raw = cycle.get(s + "_s", []) if isinstance(cycle, Mapping) else []
        if np.isscalar(raw):
            raw = [raw]
        try:
            a = np.array([_number(v) for v in raw], dtype=float)
        except (ValueError, TypeError):
            a = np.array([], float)
        a = a[np.isfinite(a) & (a >= 0.4) & (a <= 5.0)]
        # Original cycle keys are used, never inferred from incomplete event lists.
        cycles[s] = float(a.mean()) if len(a) else float("nan")
    if not any(math.isfinite(v) for v in cycles.values()):
        warnings.append("유효한 B 보행주기 자료가 없어 보행주기 지표는 비웠습니다.")
    return angle_stats, cycles


def analyze_asymmetry(df, gait_result):
    """상세 분석. 필수 상위 metrics/summary + steps/events/quality/warnings 제공.

    gait_result['metadata']: A metadata; ['config']: 선택 설정.
    B events가 명시된 경우 빈 배열도 존중하며 자동 검출로 대체하지 않는다.
    """
    gait = gait_result if isinstance(gait_result, Mapping) else {}
    metadata = dict(df.attrs.get("metadata", {})) if isinstance(df, pd.DataFrame) and isinstance(df.attrs.get("metadata"), Mapping) else {}
    if isinstance(gait.get("metadata"), Mapping):
        metadata.update(gait["metadata"])
    config = dict(DEFAULTS)
    if isinstance(gait.get("config"), Mapping):
        config.update(gait["config"])
    warnings = []
    # Malformed optional config cannot make a batch crash or silently change units.
    for key, default in DEFAULTS.items():
        if isinstance(default, (int, float)):
            v = _number(config[key])
            if not math.isfinite(v) or v <= 0:
                warnings.append(f"설정 {key}가 비정상이어서 기본값을 사용했습니다.")
                v = default
            config[key] = int(v) if isinstance(default, int) else v
    config["smooth_window"] = max(3, config["smooth_window"] | 1)
    p = _prepare(df, metadata, config, warnings)
    provided = "events" in gait and gait["events"] is not None
    if provided:
        events, rejected = _events_from_b(gait["events"], p, config, warnings)
    else:
        events, rejected = _detect_events(p, config), []
        warnings.append("B 착지 이벤트가 없어 발목·뒤꿈치·앞꿈치 극값으로 자동 후보를 검출했습니다. 실제 접지 정답이 아닙니다.")
    steps = _measure(events, p, config)
    eligible = steps[steps.status == "candidate"]
    counts = {s: int((eligible.side == s).sum()) for s in SIDES}
    means = {s: float(eligible.loc[eligible.side == s, "heel_step_px"].mean()) for s in SIDES}
    # SI of one/few events is deliberately withheld; side means remain inspectable.
    enough = all(counts[s] >= config["min_steps_per_side"] for s in SIDES)
    if not enough:
        warnings.append(f"좌우 각 {config['min_steps_per_side']}개 이상의 유효 후보가 없어 보폭 SI를 비웠습니다.")
    angles, cycles = _angles_and_cycles(gait, p, steps, config, warnings)
    rows = [("무릎 가동범위 (도)", angles["left"][0], angles["right"][0]),
            ("무릎 최대 굴곡각 (도)", angles["left"][1], angles["right"][1]),
            ("보행주기 (초)", cycles["left"], cycles["right"]),
            ("보폭 근사 (px)", means["left"], means["right"])]
    calibration = _number(config.get("calibration_cm_per_pixel", metadata.get("calibration_cm_per_pixel")))
    calibrated = bool(calibration > 0 and p["unit_ok"])
    if calibrated:
        rows.append(("보폭 근사 (cm)", means["left"] * calibration, means["right"] * calibration))
        warnings.append("cm는 제공된 단일 배율로 환산한 투영 추정치입니다. 같은 깊이·고정 카메라·측면 조건을 별도로 확인해야 합니다.")
    metrics = pd.DataFrame(rows, columns=COLUMNS[:3])
    metrics[COLUMNS[3]] = [symmetry_index(l, r) for l, r in zip(metrics["좌"], metrics["우"])]
    if not enough:
        metrics.loc[metrics["지표"].str.startswith("보폭"), COLUMNS[3]] = np.nan
    # Avoid counting the same spatial metric twice when cm is added.
    summary_values = metrics.loc[metrics["지표"] != "보폭 근사 (cm)", COLUMNS[3]].dropna()
    summary = float(summary_values.mean()) if len(summary_values) else float("nan")
    quality = {"input_frames": p["n"], "fps": p["fps"], "coordinate_unit": "px" if p["unit_ok"] else "unknown",
               "camera_view": p["view"], "mirror_applied": metadata.get("mirror_applied"),
               "anatomical_sides_verified": config.get("anatomical_sides_verified") is True,
               "direction": p["direction"], "turning_suspected": p["turning"],
               "reverse_motion_fraction": p["reverse_fraction"], "joints": p["quality"],
               "tracking_jump_frames": [int(p["frames"][i]) for i in p["jump_rows"] if np.isfinite(p["frames"][i])],
               "possible_id_swap_frames": [int(p["frames"][i]) for i in p["swap_rows"] if np.isfinite(p["frames"][i])],
               "event_source": "team_b" if provided else "auto_candidate", "candidate_events": len(events),
               "eligible_steps": counts, "rejected_steps": int((steps.status == "rejected").sum()),
               "min_steps_per_side": config["min_steps_per_side"],
               "spatial_analysis_enabled": p["spatial_ok"], "calibration_applied": calibrated,
               "calibration_cm_per_pixel": calibration if calibrated else None,
               "summary_metric_count": len(summary_values), "summary_is_clinical_score": False,
               "accuracy_validated_against_ground_truth": False,
               "result_status": "provisional_projected_estimate" if len(eligible) else "insufficient_data"}
    warnings += ["summary는 유효한 서로 다른 지표 SI의 평균으로, 임상 판정 점수가 아닙니다.",
                 "영상·좌표만으로 접지 시점 오차, 실제 거리 오차, 해부학적 좌우를 확정할 수 없습니다."]
    warnings = list(dict.fromkeys(warnings))
    metrics.attrs.update({"quality": quality, "warnings": warnings})
    return {"metrics": metrics, "summary": summary, "steps": steps,
            "events": [{"side": e["side"], "frame": int(p["frames"][e["index"]]) if np.isfinite(p["frames"][e["index"]]) else None,
                        "row_index": e["index"], "time_s": float(p["times"][e["index"]]), "source": e["source"]} for e in events],
            "rejected_events": rejected, "quality": quality, "warnings": warnings}


def calc_asymmetry(df, gait_result):
    """원본 함수 시그니처/최상위 반환 키/표 열/summary float 유지."""
    result = analyze_asymmetry(df, gait_result)
    return {"metrics": result["metrics"], "summary": result["summary"]}
