# 🌱 온실 예보관
**내일 날씨로 우리 온실 안을 미리 보는 AI 스마트팜 코치**
경기도 스마트팜 농가(오이·토마토 53곳, 그중 외부 기상 센서가 있는 36곳으로 온도 모델 학습)의 실측 센서 데이터로 학습한 ML 모델을 OpenAI 에이전트가 도구로 호출합니다.

## 폴더 구조
```
onsil/
├── data/smartfarm.csv        # 원본: 경기도_스마트팜 농가 수집 데이터 (공공데이터포털)
├── data/sample_series.csv    # 대시보드 재생용 실제 농가 7일 기록 (train_models.py가 생성)
├── docs/                     # file_search용 재배 매뉴얼 PDF 넣는 곳
├── model/                    # 학습된 모델(.pkl) + 리포트용 통계(meta.json)
├── train_models.py           # 전처리 + 모델 2개 학습
├── compare_models.py         # 온도 예측 ML 3종 비교 (선형회귀·KNN·랜덤포레스트)
├── notebook/01_데이터정리.ipynb  # 컬럼 의미·시간 간격·결측 확인 → 전처리 근거
├── notebook/02_ML모델비교.ipynb  # ML 3종 비교 + 그래프 (compare_models.py와 같은 결과)
├── tools.py                  # ML 커스텀 툴 + JSON Schema
├── agent.py                  # Responses API Function Calling 루프 (web_search, file_search)
├── build_vector_store.py     # 재배 매뉴얼 → 벡터스토어 생성
└── app.py                    # Streamlit 웹 앱
```

## 실행 순서
```bash
pip install -r requirements.txt
python train_models.py          # 내 PC에서 모델 다시 학습 (약 20초, sklearn 버전 호환 위해 필수)
cp .env.example .env            # OPENAI_API_KEY 입력
# (선택) docs/ 에 PDF 넣고 → python build_vector_store.py → 출력된 VECTOR_STORE_ID 를 .env 에 입력
streamlit run app.py
```
API 키가 없어도 **직접 입력 예보, 리포트, 실제 농가 모니터링**은 동작합니다.

## 요구사항 대응
| 요구사항 | 구현 위치 |
|---|---|
| OpenAI API | `agent.py` `client.responses.create()` |
| web_search | `agent.py` `get_tools()` → 내일 날씨 예보 검색 |
| file_search | `agent.py` `get_tools()` + `build_vector_store.py` → 재배 매뉴얼 |
| ML 모델 커스텀 툴 | `tools.py` `predict_inside_temp`(RandomForest 회귀), `detect_anomaly`(IsolationForest) |
| Streamlit UI | `app.py` 3단계 진행바, 리포트 6종 차트, 실시간 재생, 챗봇 |

## 모델 성능
- 내부 온도 예측: **처음 보는 농가 9곳 기준 R² 0.77, 평균 오차 ±1.9℃** (농가 단위로 분리해서 검증)
- 머신러닝 3종 비교 (`python compare_models.py` → `model/compare_results.json`, 온도 예측용 175,237행 · 농가 36곳)

| 모델 | 무작위 분할 R² | 농가 단위 R² | 농가 단위 MAE | 농가 5겹 교차검증 R² |
|---|---|---|---|---|
| 선형회귀 (기준선) | 0.756 | 0.719 | 2.28℃ | 0.732 ± 0.051 |
| KNN (k=10, 스케일링) | 0.839 | 0.763 | 1.96℃ | 0.776 ± 0.041 |
| 랜덤포레스트 | 0.860 | 0.766 | 1.90℃ | 0.790 ± 0.041 |
- 이상 탐지: 작물별 IsolationForest (contamination 5%)

## 시연 시나리오
1. 직접 입력: 오이 / 기온 -5~6℃ / 맑음 → "🥶 한파 경계형" 리포트
2. AI 자동 예보: 지역 "평택", 방울토마토 → 웹 검색 → 툴 2회 호출 → 리포트 + 도구 호출 로그
3. 실제 농가 모니터링: 방울토마토 7일 기록 재생 → 이상 구간 빨간 X 표시
4. AI 상담: "지금 습도 95%, CO2 900인데 괜찮아?" → detect_anomaly 호출

## 수행일지용 문제해결 기록
| 문제 | 원인 | 해결 |
|---|---|---|
| CSV 한글 깨짐 / UnicodeDecodeError | 공공데이터는 cp949 인코딩 | `read_csv(encoding='cp949')` |
| `정제_값`, `측정_값` 의미 불명확 | 컬럼명이 측정 항목이 아님 | 상관분석(내부온도와 0.77)·값 범위(0~359)로 외부온도/풍향 판단 후 이름 변경 |
| 날짜 컬럼 없음 | 원본에 시간 정보 미포함 | 일사량 자기상관(24행 0.62)으로 1시간 간격 확인, 날짜 대신 외부조건→내부온도 관계만 학습 |
| 결측치 과다 | 농가별 센서 구성 차이 | 결측 56~90% 컬럼 삭제, 나머지는 결측 행 제외 |
| 농가_ID 중복 | 지역마다 ID 재사용 | `시군+품목+농가_ID` 로 농가 키 생성 |
| 정제_여부 4 이상값 | 외부온도 결측 69%, 평균 0.9℃ | 해당 그룹 제외 |
| 성능이 부풀려짐 (R² 0.85) | 시계열을 무작위 분할 → 인접 시간 누수 | 농가 단위 분할로 재검증 (R² 0.77) |
| 예측 근거 설명 부족 | RandomForest는 블랙박스 | 트리 경로 기여도 분해로 워터폴 차트 구현 |
| Streamlit 입력 때마다 모델 재로딩 | 스크립트 전체 재실행 구조 | 모델은 모듈 import 시 1회 로딩, 데이터는 `st.cache_data` |

## 한계
- 난방기·보온 설정 정보가 없어 **평균적인 경기도 스마트팜 기준** 예측입니다.
- 경기도 데이터만 사용했습니다. 다른 지역은 데이터 추가로 확장 가능합니다.

## 데이터 출처
- 경기도_스마트팜 농가 수집 데이터 (공공데이터포털, 이용허락범위 제한 없음)
