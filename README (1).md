# 🚶 보행 영상 기반 좌우 비대칭 분석

측면(옆모습)에서 촬영한 보행 영상을 올리면 관절을 추적하고, 무릎 각도·보행주기·좌우 비대칭 지표를 계산해 보여주는 Streamlit 앱입니다.
정상 보행 인형과 내 걸음을 겹쳐 비교하는 영상도 만들어 줍니다.

> ⚠ 2차원 영상 기반의 **참고용 지표이며 의료적 진단이 아닙니다.** 판정 기준(정상 <10%, 주의 <20%)은 임시값입니다.

## 주요 기능

- **스켈레톤 영상**: MediaPipe로 관절을 추적해 원본 영상 위에 그려 줍니다.
- **정상 보행 비교**: 나이대(젊은 성인 / 고령자)와 걷는 속도에 맞춘 정상 보행 인형과 내 걸음을 비교합니다.
- **결과 분석**: 무릎 굴곡각, 착지(접지) 시점, 보행주기, 좌우 비대칭지수 표와 그래프를 보여줍니다.
- **분석 신뢰도**: 사람 인식률, 선명도, 밝기·대비, 해상도, 걸음 수를 종합해 0~100점으로 표시합니다.
- **최종 결과**: 평균 비대칭지수, 비대칭이 큰 지표 TOP 3, 걸음 습관 가이드, 요약 다운로드를 제공합니다.

## 분석 파이프라인

| 단계 | 모듈 | 역할 |
|------|------|------|
| A | `pose_processing.process_video` | 영상 → `landmarks.csv`, `skeleton.mp4`, `landmarks_pixels.csv`, `metadata.json` |
| A | `a_input.load_a_csv` | 픽셀 좌표 로드, 쓰면 안 되는 좌표는 빈칸 처리 |
| - | `geometry_guard_v22.apply_guard` | 구조상 불가능한 자세의 프레임 제외 |
| B | `gait_analysis.analyze_gait` | 무릎각, 착지, 보행주기 |
| C | `asymmetry.analyze_asymmetry` | 좌우 비대칭 지표, 요약, 품질 정보 |
| E | `compare_view` (+ `gait_doll`) | 정상 보행 비교 영상, 무릎 곡선, 요약 이미지 |
| D | `app.py` | Streamlit 메인 화면 |

## 폴더 구조

```
gait-prj/
├── app.py                    # Streamlit 메인 화면
├── a_input.py
├── asymmetry.py
├── gait_analysis.py
├── geometry_guard_v22.py
├── pose_processing.py
├── compare_view.py
├── gait_doll.py
├── normal_speeds_Young.csv   # 정상 보행 기준 데이터 (Young / Older)
├── normal_speeds_Older.csv
├── normal_curves_{Young|Older}_{S|C|F}.csv
├── fonts/                    # 비교 그래프용 한글 폰트
├── requirements.txt
├── packages.txt              # Streamlit Cloud 시스템 패키지
└── README.md
```

`normal_*.csv` 파일은 `make_normal_csv.py`로 만듭니다. 이 파일들과 `fonts/` 폴더가 없으면 정상 보행 비교 기능만 꺼지고 나머지 분석은 동작합니다.

## 로컬 실행

Python 3.10 ~ 3.11 권장.

```bash
pip install -r requirements.txt
streamlit run app.py
```

처음 실행하면 MediaPipe 모델 파일을 내려받느라 시간이 조금 걸립니다.

## Streamlit Community Cloud 배포

1. 이 저장소를 GitHub에 올립니다 (`requirements.txt`는 `app.py`와 같은 위치 또는 저장소 루트에 둡니다).
2. [share.streamlit.io](https://share.streamlit.io)에서 **New app**을 누르고 저장소, 브랜치, Main file path(`app.py`)를 지정합니다.
3. **Advanced settings**에서 Python 버전을 **3.11**로 선택합니다 (mediapipe 호환성).
4. Deploy 후 문제가 생기면 **Manage app → Logs**를 확인하고 **Reboot app**을 눌러 다시 시작합니다.

## 사용 방법

1. 사이드바에서 보행 영상(mp4, mov, avi)을 업로드합니다.
2. (선택) 나이를 입력합니다. 50세 이상이면 고령자 기준, 입력하지 않거나 50세 미만이면 젊은 성인 기준을 씁니다.
3. **분석 시작**을 누릅니다.
4. 세 개의 탭에서 결과를 확인합니다: 🎬 스켈레톤 영상 / 📊 결과 분석 / 🏁 최종 결과.

## 촬영 팁

- 전신이 보이는 **옆모습** 영상을 사용하세요.
- 밝은 곳에서, 카메라를 고정하고, 한 방향으로 3걸음 이상 걷는 영상이 좋습니다.
- 카메라 반대쪽 다리는 몸에 가려질 수 있으니, 반대 방향으로 걷는 영상도 함께 분석하면 좋습니다.
- 영상이 너무 짧거나 흐리면 분석 신뢰도 점수가 낮게 나옵니다.

## 주요 의존 패키지

| 패키지 | 용도 |
|--------|------|
| streamlit | 웹 화면 |
| mediapipe | 관절 추적 |
| opencv-python-headless | 영상 읽기/쓰기, 화질 측정 (서버용 headless 버전) |
| numpy, pandas, scipy | 수치 계산, 표 처리 |
| plotly | 인터랙티브 그래프 |
| matplotlib, imageio, imageio-ffmpeg | 정상 보행 비교 영상·그래프 생성 |
| pillow | 정상 보행 예시 GIF |
