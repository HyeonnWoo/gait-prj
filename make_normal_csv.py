import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = "51subjs"
INFO_CSV = "WBDSinfo.csv"
SPEEDS = ["S", "C", "F"]

info = pd.read_csv(INFO_CSV)

# ── [추가] 나이대 그룹 나누기 ────────────────────────
# WBDSinfo의 AgeGroup 값: 젊은 성인은 "Young", 나머지는 고령자로 본다
info["group"] = np.where(info["AgeGroup"] == "Young", "Young", "Older")
print("AgeGroup 원래 값:", info["AgeGroup"].unique().tolist())
people = info.drop_duplicates("Subject")
if "Age" in info.columns:
    for g, part in people.groupby("group"):
        print(f"[{g}] {len(part)}명, 나이 {part['Age'].min()}~{part['Age'].max()}세")
        # ↑ 이 범위를 보고 compare_view.py의 OLDER_FROM_AGE 값을 정하기

info["code"] = info["FileName"].str.extract(r"walkO\d+([SCF])\.c3d$", expand=False)
info["speed_ms"] = pd.to_numeric(info["GaitSpeed(m/s)"], errors="coerce")
info["leg_m"] = pd.to_numeric(info["LegLength"], errors="coerce")

for group in ["Young", "Older"]:
    members = set(people.loc[people["group"] == group, "Subject"].astype(int))
    excluded = set()

    # 1) 속도별 정상 곡선 (S·C·F)
    for speed in SPEEDS:
        hip, knee, ankle = [], [], []
        pattern = os.path.join(DATA_DIR, f"WBDS*walkO{speed}ang.txt")
        for f in sorted(glob.glob(pattern)):
            num = int(os.path.basename(f)[4:6])
            if num not in members:
                continue
            d = pd.read_csv(f, sep="\t")
            h = (d["RHipAngleZ"] - d["RPelvisAngleZ"]).values
            k = d["RKneeAngleZ"].values
            a = d["RAnkleAngleZ"].values
            if np.isnan(h).any() or np.isnan(k).any() or np.isnan(a).any():
                print(f"[{group} {speed}] {os.path.basename(f)}: 빈 값이 있어서 제외")
                excluded.add((speed, num))
                continue
            hip.append(h); knee.append(k); ankle.append(a)
        if not knee:
            print(f"[{group} {speed}] 파일을 찾지 못했어요. DATA_DIR 경로를 확인하세요.")
            continue
        hip, knee, ankle = map(np.array, (hip, knee, ankle))
        out = pd.DataFrame({
            "phase": np.linspace(0, 1, 101),
            "hip": hip.mean(axis=0),     "hip_sd": hip.std(axis=0),
            "knee": knee.mean(axis=0),   "knee_sd": knee.std(axis=0),
            "ankle": ankle.mean(axis=0), "ankle_sd": ankle.std(axis=0),
        })
        out.to_csv(f"normal_curves_{group}_{speed}.csv", index=False)
        print(f"[{group} {speed}] 사용한 사람 수: {len(knee)}명 → normal_curves_{group}_{speed}.csv 저장")

    # 2) 속도표 (다리 길이로 나눈 걷는 속도의 평균)
    trials = info[info["code"].notna() & (info["group"] == group)].copy()
    trials["norm_speed"] = trials["speed_ms"] / trials["leg_m"]
    per_person = trials.groupby(["code", "Subject"])["norm_speed"].mean()
    per_person = per_person.drop(index=list(excluded), errors="ignore")
    speeds = per_person.groupby("code").agg(["mean", "std", "count"]).reindex(SPEEDS)
    speeds.to_csv(f"normal_speeds_{group}.csv")
    print(f"[{group}] 속도표 → normal_speeds_{group}.csv")
    print(speeds.round(3))
