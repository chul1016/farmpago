# CLAUDE.md — 발전하조 모듈프로젝트(1) 컨텍스트

> 이 파일은 claude.ai에서 진행한 기획·분석 대화를 정리한 것이다. Claude Code는 이 내용을 기준으로 작업한다.
> 답변과 코드 주석은 **한국어**로, 설명은 **쉽게** 한다. 사용자는 Windows + VS Code(cmd 터미널) 환경이다.

---

## 1. 프로젝트 한눈에

| 항목 | 내용 |
|---|---|
| 과정 | SK쉴더스 루키즈 — AI 프로그래밍 모듈프로젝트(1) |
| 팀명 | 발전하조 (7명, 조장 임경호) |
| 타이틀 | Farm'ACO(팜파고) – AI 기반 경기도 스마트팜 재배 환경 예측 및 이상 징후 조기 탐지 시스템 |
| 주제 | 머신러닝과 딥러닝, 생성형 AI를 활용한 경기도 스마트팜 재배 환경 예측 및 관리 서비스 개발 |
| 핵심 가치 | 한파 예보가 나와도 농가는 **온실 안 온도가 얼마나 떨어질지** 미리 알기 어렵다 → 바깥 날씨로 온실 내부 온도를 **미리 예측**하고, 평소와 다른 환경을 탐지해 **사전 대비**(보온·난방)를 돕는다 |
| 대상 | 경험이 적은 초보 스마트팜 농가 |
| 기간 | 2026-11-27(금) ~ 12-03(목). 실제 구현 3~4일 |

### 기획서 상세 설명 (확정본)
한파 예보가 나와도 농가는 온실 안 온도가 얼마나 떨어질지 미리 알기 어려워 보온·난방 대비가 늦어질 수 있다. 본 프로젝트는 실제 스마트팜 농가의 환경 데이터(경기도 스마트팜 농가 수집 데이터)를 활용하여, 바깥 날씨로 온실 안 온도를 미리 예측하고 평소와 다른 위험한 환경을 찾아 알려주는 AI 스마트팜 관리 서비스를 개발한다.
머신러닝(선형회귀, KNN, 랜덤포레스트)과 딥러닝(MLP)으로 바깥 날씨에 따른 온실 안 온도를 예측하고, 어떤 모델이 더 정확한지 비교한다. 또한 이상 탐지 모델(IsolationForest)로 평소와 다른 온실 환경을 찾아낸다.
OpenAI API를 연동하여 사용자가 말로 질문하면 AI가 예측 모델을 도구로 불러 쓰고, 웹 검색으로 날씨 예보를, 파일 검색으로 작물 재배 매뉴얼을 찾아 결과와 대응 방법을 함께 알려준다.
최종적으로 Streamlit 웹 화면에서 온실 온도 예측 리포트, 실제 농가 데이터 모니터링, AI 상담 챗봇 기능을 제공한다.

---

## 2. 오리엔테이션 요구사항 (반드시 지킬 것)

### 필수 기술
1. **OpenAI API 필수**
2. **web_search 또는 file_search 중 1개 이상** 연동 → 우리는 **둘 다** 사용
3. **머신러닝 예측/분류 모델을 커스텀 툴로 등록** (Function Calling) — GPT가 스스로 판단해서 호출해야 함. Streamlit 버튼이 모델을 직접 부르고 GPT는 요약만 하는 구조는 요구사항 미달
4. **Streamlit** UI

목적 문구: "파이썬, 데이터 분석, 머신러닝, **딥러닝**, OpenAI API를 **종합**하여 지능형 서비스나 자동화 도구 구현" → 딥러닝(MLP) 포함 필수로 취급.

### 일정
- 11/27 17:00 킥오프 발표 / 매일 오전 수행일지 확인·팀 미팅
- **12/3 13:00 산출물 제출 (시간 엄수)** / 12/3 14:00 최종 발표 (15분 + Q&A 10분, 초과 시 감점)

### 산출물
1. 기획서 (주제, 기능 정의, 역할 분담, 마일스톤)
2. 수행일지 (팀 활동 + **개인별 상세 작업**)
3. 최종 결과 보고서 PPT (시스템 구성도 인포그래픽, 에이전트 상호작용 흐름도, 페르소나 기반 사용자 가이드/시연)
4. 최종 코드: GitHub 주소 + 소스 압축 파일

### 보안·라이선스
- OpenAI API Key 등 민감정보는 **반드시 제거 또는 환경변수 처리** (.env + .gitignore). 제출 전 git log로 키 커밋 이력 확인
- 외부 데이터·모델은 출처 명시, 라이선스 확인

### 평가 기준 중 프로젝트 관련 (80점)
| 항목 | 배점 |
|---|---|
| 산출물(분석/설계 문서, 소스 코드) 품질 | 15 |
| 프로젝트 의도 파악 | 10 |
| 강사 요구사항 충족 | 10 |
| 일정 계획대로 진행 | 10 |
| 문제점 파악과 대응 | 10 |
| **계획 대비 변경 내용·문제점 정리** | 10 |
| 기한 내 제출 | 5 |
| 설명과 시연 | 5 |
| 질문 대응 | 5 |

---

## 3. 팀 구성과 역할 (2인 1조)

| 팀원 | 수행 계획 |
|---|---|
| 임경호(조장), 이유승, 김민호 | 데이터 정리, 온실 온도 예측 머신러닝 모델(선형회귀·KNN·랜덤포레스트) 비교 + Streamlit 화면 뼈대 + 팀 일정 점검 |
| 엄세진, 임승연 | 딥러닝 모델(MLP)로 온실 온도 예측해 보고 머신러닝 모델과 비교 |
| 이채원, 조운철 | OpenAI API 연결, 예측 모델을 AI 도구로 등록, 재배 매뉴얼 검색 기능 |

- 수행일지는 **실제로 한 일만** 적는다. 하지 않은 일을 지어내지 않는다 (팀에서 "주작" 지적이 있었음).
- 같은 조라도 수행 내용 칸은 각자 맡은 부분을 구분해 적는다.

---

## 4. 계획 대비 변경 이력 (평가 10점 항목 — 기록 유지)

| 처음 계획 | 변경 | 이유 |
|---|---|---|
| 지역 + 토양 기반 작물 추천 | 스마트팜 온실 재배 환경 예측 | 토양 성분과 재배 적합 정답 데이터의 결합 불확실, "하드웨어 없는 스마트팜" 문제 |
| 청년 지원제도 매칭 포함 | 추후 확장으로 보류 (file_search 문서 추가로 연결 가능) | 사용자 대상이 달라 서비스 흐름이 분산 |
| 생산량·생육 상태 예측 (XGBoost, RF) | 재배 환경(내부 온도) 예측 | 확보 데이터에 생산량·생육 컬럼 없음 |
| XGBoost | 제외 | 수업 실습 없음, 별도 설치 필요 |
| LSTM 필수 | MLP 우선, LSTM은 가능성 검토 | 수업에는 LSTM 개념만 있고 실습 코드 없음 |
| CNN 병해충 진단 | 선택 기능 (사전학습 모델 활용 검토) | 이미지 데이터 없음 |
| 무작위 분할 검증 (R² 0.85) | 농가 단위 분할 검증 (R² 0.77) | 시계열 인접 행 누수로 성능이 부풀려짐 |

---

## 5. 데이터

### 사용 데이터
- **경기도_스마트팜 농가 수집 데이터** (공공데이터포털 data.go.kr/data/15154538, 경기데이터드림 연계, 이용허락범위 제한 없음)
- 경기데이터드림 다운로드 URL을 직접 열면 "정상적인 접근이 아닙니다" 오류 → 상세 페이지의 다운로드 버튼으로 받아야 함
- 파일 인코딩: **cp949** (`pd.read_csv(path, encoding='cp949')`)

### 구조
- 413,351행 × 15컬럼, 전부 경기도
- 컬럼: `도, 시군, 품목, 정제_여부, 농가_ID, 정제_값, 측정_값, 풍속_외부, 일사량_외부, 누적일사량_외부, 강우감지, 온도_내부, 상대습도_내부, 잔존CO2, 토양온도`
- 품목: 오이 144,808 / 방울토마토 120,655 / 완숙토마토 100,776 / 국화 47,112
- 시군: 평택, 광주, 안성, 이천, 오산, 고양, 화성
- **날짜·시간 컬럼 없음.** 일사량 자기상관(24행 0.62, 12행 -0.31)으로 **1시간 간격** 기록임을 확인

### 컬럼 해석 (명세서로 최종 확인 필요)
| 컬럼 | 추정 의미 | 근거 |
|---|---|---|
| 정제_값 | **외부 온도** | 범위 -23.9~47, 온도_내부와 상관 0.77, 토양온도와 0.68 |
| 측정_값 | **풍향(각도)** | 범위 0~359, 다른 변수와 상관 없음 |
| 정제_여부 | 데이터 정제 그룹(1~4) | 4번은 외부온도 결측 69%, 평균 0.9℃로 비정상 → 제외 |

### 결측 비율
온도_내부 1% / 상대습도_내부 7% / 정제_값 19% / 잔존CO2 27% / 풍속_외부 36% / 일사량_외부 39% / 측정_값 56% / 토양온도 57% / 누적일사량_외부 90%

### 데이터에 없는 것
pH, EC, 토양수분, 생산량, 생육 조사 → 이 기능은 이 데이터로 불가

### 전처리 규칙 (확정)
```python
df = pd.read_csv('data/smartfarm.csv', encoding='cp949')
df = df.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})
df = df.drop(columns=['누적일사량_외부', '토양온도', '풍향'])   # 결측 과다
df = df[df['정제_여부'] != 4]                                   # 비정상 그룹 제외
df = df[df['품목'].isin(['오이', '방울토마토', '완숙토마토'])]   # 국화 제외
df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)  # 농가_ID가 지역마다 중복
```
- 전처리 후 360,421행, 농가 53곳
- 온도 예측용(외부온도·일사량·풍속·온도_내부 결측 제거) 약 19만 행, 농가 36곳

---

## 6. 모델

### ① 온실 내부 온도 예측 (회귀) — 커스텀 툴
- 입력: `외부온도, 일사량_외부, 풍속_외부, 품목(원-핫)` → 출력: `온도_내부`
- 비교 모델: **선형회귀(기준선, 수업 04강) / KNN(수업 04강) / 랜덤포레스트(수업 외, 추가 비교)**
- 검증: **농가 단위 분할** (학습에 안 쓴 농가로 평가). 가능하면 GroupKFold 5겹
- 사전 검증 결과 (RandomForest, n_estimators=100, max_depth=12):
  - 무작위 분할: R² 0.85, MAE 1.7℃ (누수로 부풀려짐)
  - **농가 단위(처음 보는 농가 9곳): R² 0.77, MAE 1.9℃** ← 발표에 이 값 사용
  - 중요도: 외부온도 75% > 일사량 17% > 작물 > 풍속
- 사용 예: 새벽 = (최저기온, 일사량 0), 한낮 = (최고기온, 하늘 상태별 일사량: 맑음 600 / 구름많음 300 / 흐림 150)
- 위험 등급: 같은 작물 실제 농가 내부온도 분포 기준 (p5 미만 위험, p25 미만 주의 등)
- 한계: 난방기 설정 정보가 없어 **"평균적인 경기도 스마트팜" 기준** 예측

### ② 딥러닝 비교 (MLP) — 수업 06강 코드 사용
수업 예제는 분류(sigmoid)이므로 회귀로 두 곳만 바꾼다.
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
model = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(8, activation='relu'),
    Dense(1)                                  # 회귀: 활성화 없음
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.save('model/mlp.keras')                 # 수업 07강 .keras 저장
```
- MLP는 입력 스케일링(StandardScaler) 필수, 스케일러도 함께 저장

### ③ 이상 탐지 (IsolationForest) — 수업 05강
- 작물별로 `온도_내부, 상대습도_내부, 잔존CO2` 학습, contamination=0.05
- 쉽게 말해 "평소랑 다른 이상한 값 찾아주는 AI". 정답 없이 학습
- 화면 표현은 "위험"이 아니라 **"평소 패턴 이탈"**
- 근거 보강: 재배 매뉴얼 적정 범위와의 일치율 표

### 저장
- scikit-learn 모델: `joblib.dump(model, 'model/xxx.pkl')` (수업 07강)
- Keras 모델: `model.save('model/xxx.keras')`
- 권장: 전처리 + 모델을 sklearn `Pipeline`으로 묶어 저장 (학습·예측 불일치 방지)
- requirements.txt에 scikit-learn·tensorflow 버전 고정 (pkl 버전 호환)

---

## 7. 수업 자료 기준 (코드 스타일 규칙)

점수를 위해 **수업 자료에 나온 방식으로** 코드를 짠다.

| 수업 | 내용 |
|---|---|
| 01 데이터 수집 / 02 기초통계 / 03 전처리 | `fillna`, `dropna`, IQR 이상치, `LabelEncoder`, `OneHotEncoder`, `StandardScaler`, `MinMaxScaler` |
| 04 지도학습 | `train_test_split(test_size=0.2, random_state=42)`, `LinearRegression`, `LogisticRegression`, `KNeighborsClassifier`, `cross_val_score`, `accuracy_score`, `classification_report` |
| 05 비지도학습 | `KMeans`, `IsolationForest` |
| 05 딥러닝 대표 모델 | CNN, RNN, **LSTM/GRU는 개념만** (실습 코드 없음), 허깅페이스 pipeline |
| 06 딥러닝 기초 | 퍼셉트론 → **MLP**, `Sequential` + `Dense` 실습 |
| 07 Colab, 모델 저장 | `joblib.dump/load`, `pickle`, `model.save('*.keras')` / `load_model` |
| ChatGPT API 자료 | 아래 |

**수업에 없는 것:** RandomForest, XGBoost 실습 (XGBoost는 이름만 언급). 랜덤포레스트는 추가 비교 모델로만 사용.

### OpenAI (ChatGPT API 자료 방식 — Chat Completions 아님)
```python
from dotenv import load_dotenv
import os
from openai import OpenAI
load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

response = client.responses.create(model='gpt-4o-mini', input='...')
print(response.output_text)
```
- web_search: `tools=[{'type': 'web_search'}]`
- file_search: `vs = client.vector_stores.create(name=...)` → `client.vector_stores.file_batches.upload_and_poll(vector_store_id=vs.id, files=[...])` → `{'type': 'file_search', 'vector_store_ids': [vs.id]}`
- **Function Calling 5단계 루프**
  1. JSON Schema 도구 명세 + 질문 전송
  2. `function_call` 항목과 `call_id`, `arguments` 수신
  3. `json.loads(item.arguments)` 후 파이썬 함수 직접 실행
  4. `{'type': 'function_call_output', 'call_id': ..., 'output': json.dumps(result)}` + `previous_response_id=response.id` 전송 (instructions·tools는 매번 다시 전달)
  5. 최종 답변 `response.output_text`
- 스키마 규칙: `name`, `description`, `parameters`, `enum`으로 작물 제한, `required`, **`strict: True` + `additionalProperties: False`**

### Streamlit
- 대화 기록: `st.session_state`, 입력: `st.chat_input`, 모델 로딩 캐시: `st.cache_resource`, 데이터 캐시: `st.cache_data`
- 시각화: Plotly (`st.plotly_chart`)

---

## 8. 시스템 구조

### 데이터 파이프라인
경기도 CSV → 전처리 → 모델 학습(ML 3종 + MLP + 이상탐지) → **검증(농가 단위)** → 저장(.pkl/.keras) → 커스텀 툴 등록(JSON Schema) → OpenAI 에이전트(Function Calling + web/file search) → Streamlit

### 서비스 흐름
```
① 입력: 작물 + 지역
② AI 분석: GPT가 도구 선택
   ├─ web_search    → 내일 날씨 예보
   ├─ ML 툴①        → 온실 내부 온도 예측 (새벽/한낮)
   ├─ ML 툴②        → 이상 환경 판단
   └─ file_search   → 재배 매뉴얼 대응법
③ 리포트: 예측 온도 + 위험 등급 + 온실 페르소나 + 차트 + 할 일
④ 추가: 실제 농가 데이터 모니터링 / AI 상담 챗봇
```

### 안정성 설계 (중요)
- **리포트 화면**: 코드가 정해진 순서로 툴을 직접 실행 → 시연 때 항상 같은 결과
- **AI 상담 챗봇**: GPT가 자유롭게 툴 선택 → "커스텀 툴" 요구사항 충족
- GPT가 웹에서 뽑은 예보 숫자는 화면에 보여주고 사용자가 수정 가능하게. 툴 입력값 범위 검사 (기온 -30~50℃ 밖이면 거부) — 웹 검색 결과를 통한 프롬프트 인젝션 대비
- (권장) 숫자는 기상청 단기예보 API를 별도 툴로, web_search는 특보·뉴스 확인용

### 커스텀 툴 인터페이스 (조 간 약속)
```python
predict_inside_temp(crop, outside_temp, solar_radiation, wind_speed)
# → {'predicted_inside_temp', 'level', 'reference_range', 'baseline', 'contributions', 'model_note'}
detect_anomaly(crop, inside_temp, humidity, co2)
# → {'is_anomaly', 'anomaly_score', 'out_of_range', 'note'}
run_agent(message, previous_response_id=None)
# → {'text', 'response_id', 'tool_logs', 'sources'}
```
- crop enum: `['오이', '방울토마토', '완숙토마토']`

### 화면 (예시 팀 "나만의 AI 주치의" 구성 참고)
- 3단계 진행바: 1. 온실 정보 입력 → 2. AI 정밀 분석 → 3. 맞춤형 리포트
- 입력 방식 2개: 직접 입력 / AI 자동 예보(웹 검색)
- 페르소나 카드 예: 🥶 한파 경계형, 🌙 야간 보온 관리형, 🔥 한낮 과열 주의형, 🎢 일교차 롤러코스터형, 🌿 안정 운영형
- 차트: 위험도 게이지(go.Indicator), 불릿(평소 범위 대비), 요인 기여도 막대, 워터폴(평균 → 요인별 ± → 예측), 레이더(내일 조건 vs 농가 평소), 분포 + 예측값 세로선
- 각 차트 아래 한 줄 설명
- 모니터링 탭: 실제 농가 7일(168시간) 기록을 시간 순서로 재생, 이상 구간 빨간 X
- 챗봇 탭: 호출한 도구 로그를 펼쳐 보기 (Function Calling 시연용)

### 폴더 구조
```
data/ (smartfarm.csv, sample_series.csv)
model/ (*.pkl, *.keras, meta.json)
notebook/
docs/ (재배 매뉴얼 PDF, file_search용)
train_models.py / tools.py / agent.py / build_vector_store.py / app.py
requirements.txt / .env.example / .gitignore(.env 포함) / README.md
```

---

## 9. 기술 스택

| 영역 | 기술 |
|---|---|
| 언어 | Python 3.11 |
| 환경 | Colab(학습) + VS Code(앱) |
| 데이터 | pandas, numpy |
| ML | scikit-learn (LinearRegression, KNN, RandomForest, IsolationForest) |
| DL | TensorFlow/Keras (MLP) |
| 저장 | joblib(.pkl), .keras |
| AI | OpenAI Responses API (gpt-4o-mini), Function Calling, web_search, file_search |
| UI | Streamlit + Plotly |
| 보안 | python-dotenv, .gitignore |
| 협업 | GitHub, Notion, Google Drive |

**쓰지 않는 것:** Spring Boot/MQTT/InfluxDB(점수 무관·통합 위험 → 발표 "향후 확장" 슬라이드로만), LangChain/LangGraph(수업 방식과 다름), XGBoost

---

## 10. 문제 해결 기록 (수행일지·보고서용)

| 문제 | 원인 | 해결 |
|---|---|---|
| CSV 한글 깨짐 | 공공데이터 cp949 인코딩 | `encoding='cp949'` |
| 정제_값·측정_값 의미 불명확 | 컬럼명이 측정 항목이 아님 | 상관분석·값 범위로 외부온도/풍향 판단 |
| 날짜 컬럼 없음 | 원본에 시간 정보 없음 | 자기상관으로 1시간 간격 확인, 외부조건→내부온도 관계만 학습 |
| 결측 과다 | 농가별 센서 구성 차이 | 결측 56~90% 컬럼 삭제, 나머지는 결측 행 제외 |
| 농가_ID 중복 | 지역마다 ID 재사용 | 시군+품목+농가_ID 키 |
| 정제_여부 4 이상값 | 결측 69%, 평균 비정상 | 그룹 제외 |
| 성능 부풀려짐 | 시계열 무작위 분할 누수 | 농가 단위 분할 (0.85 → 0.77) |
| 예측 근거 설명 | 랜덤포레스트 블랙박스 | 트리 경로 기여도 분해(워터폴), Permutation Importance |
| 모델 매번 재로딩 | Streamlit 전체 재실행 | 모듈 import 1회 로딩 / cache |

수행일지 이슈(11/27, 확정본):
1. 프로젝트 주제를 선정하는 과정에서 구현 가능성, 차별성, 활용 가능한 데이터 여부를 함께 고려해야 하여 적절한 주제를 정하는 데 어려움이 있었음.
2. 스마트팜 및 작물 재배 관련 데이터셋과 공공 API를 찾는 과정에서 프로젝트에 적합한 데이터를 확보하는 데 어려움이 있었음. → 공공데이터포털의 경기도 스마트팜 농가 수집 데이터를 활용하기로 결정함.
3. 수집한 데이터가 AI 모델 학습에 적합한 형태인지 판단하고, 데이터 형식과 항목을 정리하는 과정에서 어려움이 예상됨. (날짜 정보 없음, 일부 항목 결측치 다수)

---

## 11. 보완 우선순위

| 순위 | 항목 |
|---|---|
| 필수 | 리포트는 툴 직접 실행 / 챗봇은 GPT 자유 호출 |
| 필수 | 재배 매뉴얼 PDF(농사로 오이·토마토) 확보 + file_search |
| 필수 | 시스템 구성도에 OpenAI·web/file search 표시 |
| 필수 | 가치 정의를 "사전 대비"로 정리 |
| 권장 | MLP + 선형회귀 기준선 + KNN + RF 비교표 |
| 권장 | 농가 단위 교차검증 + Permutation Importance |
| 권장 | "내 온실 보정": 어젯밤 실제 최저 내부온도 입력 → 예측과의 차이만큼 보정 (개인화) |
| 권장 | 기상청 단기예보 API 툴 |
| 여유 | Pipeline 저장, 입력 범위 검사, LSTM(과거 24시간 → 다음 6시간, 농가별 연속 구간만), CNN(허깅페이스 사전학습) |

---

## 12. 예상 질문과 답변 방향

| 질문 | 답변 |
|---|---|
| 제어기로 실시간 온도 보는데 예측이 왜 필요? | 사전 대비(보온·난방 준비 시간), 초보 농가 대상 |
| 평균 농가 기준이면 우리 온실엔 안 맞잖아? | 내 온실 보정 기능 |
| R² 0.77이면 충분? | 처음 보는 농가 기준 ±1.9℃, 저온 경보 판단에 충분 + 기준선 대비 개선 폭 |
| 왜 딥러닝 말고 RF? | 모델 비교표 (정형 데이터는 트리 모델이 적합·해석 가능) |
| 날씨 숫자가 틀리면? | 기상청 API, 사용자 수정, 범위 검사 |
| 이상 탐지 검증은? | 정답 없어 "평소 패턴 이탈"로 정의, 매뉴얼 적정 범위 일치율 |
| 하드웨어 없는데 스마트팜? | 실제 농가 센서 공개 데이터 기반 AI 소프트웨어 계층. 실농가 연동은 MQTT + 시계열 DB로 확장 가능 |

---

## 13. 참고한 팀 저장소 분석 (코드 재사용 안 함)

- **SmartForm-unive/Back-end**: Spring Boot + MQTT(Mosquitto) + InfluxDB + docker-compose. 센서는 `random`으로 만든 더미. 온도만 저장되고 습도 60·토양수분 45·CO2 450·일조량 800은 하드코딩. MQTT 토픽 불일치(`home/livingroom/sensors` vs `temp`), bridge.py 미완성, DB 비밀번호 root/root 하드코딩, openjdk 이미지 노후.
  → 참고 포인트: IoT 파이프라인 구조(발표 향후 확장 슬라이드), 센서 필드 이름 체계
- **SmartForm-unive/Front-end**: React + TS + Vite + Tailwind (Google AI Studio 템플릿), Gemini API 사용, 센서 값 `Math.random`, 백엔드 API 호출 없음, **Gemini 키가 빌드에 포함되어 GitHub Pages 배포 시 노출 위험**, 지원·복지 게시판은 하드코딩 목록.
  → 참고 포인트: 대시보드 화면 배치, 지원·복지 게시판(보류한 청년 지원제도 확장 시 참고)
- 실행 메모(Windows): Node.js 설치 후 `node`가 인식 안 되면 `set PATH=%PATH%;C:\Program Files\nodejs` 또는 재부팅. VS Code "작업 영역 신뢰" 필요. `npm audit fix --force` 금지.

---

## 14. Claude Code 작업 규칙

1. 코드는 **수업 자료 방식**을 우선한다 (Responses API, joblib, Sequential/Dense, train_test_split 등). 수업 밖 기법을 쓰면 주석에 이유를 적는다.
2. API 키를 코드에 쓰지 않는다. `.env`는 커밋하지 않는다.
3. 데이터 수치·성능은 실제로 실행한 결과만 쓴다. 추측한 값을 사실처럼 쓰지 않는다.
4. 수행일지·보고서 문장은 쉽고 짧게, 실제 한 일만.
5. 사용자가 "쉽게"를 요청하면 전문 용어 대신 비유와 한 줄 요약으로 설명한다.
