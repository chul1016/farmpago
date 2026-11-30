# FarmPAGO(팜파고) - 온실 내부 온도 예측 모델 비교 (선형회귀 · KNN · MLP 딥러닝 · 랜덤포레스트)
#
# 목적
#   바깥 날씨(외부온도, 일사량, 풍속) + 작물로 온실 내부 온도를 예측할 때
#   어떤 모델이 가장 정확하고 안정적인지 같은 조건에서 비교한다.
#
# 검증 방식
#   - 무작위 분할 : 수업 04강 train_test_split(test_size=0.2, random_state=42)
#   - 농가 단위 분할 : 학습에 쓰지 않은 농가로만 평가 (발표에 쓰는 값)
#     → 데이터가 1시간 간격 연속 기록이라 무작위로 나누면 바로 옆 시간 행이 학습/평가에 같이 들어가
#       성능이 부풀려지므로(누수) 농가 단위로 한 번 더 검증한다.
#   - 평가 지표 : R², MAE, RMSE (기획서 3.2절 기준)
#
# 실행 : python compare_models.py
# 결과 : model/compare_results.json (보고서·화면용 비교표)

import json  # 비교 결과를 JSON 파일로 저장
import time  # 모델별 학습 시간 측정
from pathlib import Path
import numpy as np  # 농가 무작위 선택
import pandas as pd  # 데이터 불러오기, 전처리
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold  # 데이터 분할, 교차검증
from sklearn.preprocessing import StandardScaler  # KNN·MLP용 스케일링 (수업 03강)
from sklearn.linear_model import LinearRegression  # 선형회귀 (수업 04강)
from sklearn.neighbors import KNeighborsRegressor  # KNN 회귀 (수업 04강 KNeighborsClassifier의 회귀 버전)
from sklearn.neural_network import MLPRegressor  # 딥러닝(MLP, 다층 퍼셉트론 신경망 - 기획서 3.1절)
from sklearn.ensemble import RandomForestRegressor  # 랜덤포레스트 (수업 외, 추가 비교 모델)
from sklearn.pipeline import make_pipeline  # 스케일링 + 모델 묶기 (교차검증 때 평가 데이터 정보가 섞이지 않게)
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error  # 회귀 평가 지표

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / 'data' / 'smartfarm.csv'
RESULT_PATH = PROJECT_ROOT / 'model' / 'compare_results.json'
CROPS = ['오이', '방울토마토', '완숙토마토']
FEATURES = ['외부온도', '일사량_외부', '풍속_외부']
TARGET = '온도_내부'


# 1. 데이터 불러오기 (공공데이터 CSV는 cp949 인코딩)
def load_data(path):
    """CSV를 읽어 CLAUDE.md 확정 전처리 규칙을 적용한다."""
    df = pd.read_csv(path, encoding='cp949')
    print('원본 크기:', df.shape)

    # 2. 전처리 (train_models.py와 같은 규칙)
    df = df.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})  # 상관분석·값 범위로 의미 확인
    df = df.drop(columns=['누적일사량_외부', '토양온도', '풍향'])  # 결측 56~90% 컬럼 삭제
    df = df[df['정제_여부'] != 4]  # 외부온도 결측 69%, 평균 비정상인 그룹 제외
    df = df[df['품목'].isin(CROPS)]  # 식용 작물만 (국화 제외)
    df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)  # 농가_ID가 지역마다 중복

    # 온도 예측에 필요한 컬럼만 남기고 결측 행 제거
    df = df[['농가', '품목'] + FEATURES + [TARGET]].dropna().reset_index(drop=True)
    print('온도 예측용 크기:', df.shape, '/ 농가 수:', df['농가'].nunique())
    return df


# 3. 입력(X) / 정답(y) 만들기
def make_xy(df):
    """작물은 원-핫 인코딩(수업 03강)해서 숫자 입력으로 바꾼다."""
    X = pd.get_dummies(df[['품목'] + FEATURES], columns=['품목'], dtype=int)
    X = X[FEATURES + [f'품목_{c}' for c in CROPS]]  # 컬럼 순서 고정 (tools.py 입력 순서와 동일)
    y = df[TARGET]
    return X, y


# 4. 비교할 모델 정의
def make_models():
    """비교 대상 모델들을 같은 조건으로 만들기 위해 함수로 생성한다."""
    return {
        # 기준선: 가장 단순한 모델. 이보다 좋아야 의미가 있음
        '선형회귀': LinearRegression(),
        # KNN은 거리 기반이라 단위가 다른 입력(℃, W/㎡, m/s)을 StandardScaler로 맞춘 뒤 사용
        'KNN': make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, n_jobs=-1)),
        # 딥러닝(MLP): 다층 퍼셉트론 신경망 (기획서 3.1절 비교 모델, 스케일링 필수)
        'MLP(딥러닝)': make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(64, 32), batch_size=512, max_iter=60, early_stopping=True, random_state=42),
        ),
        # 프로토타입(train_models.py)과 같은 설정
        '랜덤포레스트': RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
        # 실제 서비스 모델: 외부온도에 단조 제약 (추울수록 내부온도가 올라가는 역전 방지, train_models.py와 동일)
        '랜덤포레스트(단조 제약)': RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42,
                                                monotonic_cst=[1, 0, 0, 0, 0, 0]),
    }


# 5. 평가 함수
def evaluate(model, X_train, X_test, y_train, y_test):
    """학습 후 평가 데이터로 R²(설명력), MAE(평균 절대 오차 ℃), RMSE(큰 오차 민감도 ℃)를 계산한다."""
    start = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        'r2': round(float(r2_score(y_test, y_pred)), 3),
        'mae': round(float(mean_absolute_error(y_test, y_pred)), 2),
        'rmse': round(float(root_mean_squared_error(y_test, y_pred)), 2),
        'seconds': round(time.time() - start, 1),
    }


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    groups = df['농가']  # 농가 단위 분할 기준

    # 5-1. 무작위 분할 (수업 04강 방식)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5-2. 농가 단위 분할: 농가의 25%(9곳)를 평가용으로 떼어 둠 (train_models.py와 같은 농가)
    farms = df['농가'].unique()
    rng = np.random.RandomState(42)
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    is_test = df['농가'].isin(test_farms)
    print(f'농가 단위 분할: 학습 농가 {len(farms) - len(test_farms)}곳 / 평가 농가 {len(test_farms)}곳')

    results = {}
    for name, model in make_models().items():
        print(f'\n[{name}] 학습 중...')
        random_score = evaluate(model, X_train, X_test, y_train, y_test)
        farm_score = evaluate(make_models()[name], X[~is_test], X[is_test], y[~is_test], y[is_test])

        # 5-3. 농가 단위 5겹 교차검증 (수업 04강 cross_val_score + 수업 외 GroupKFold)
        #      평가 농가 9곳이 우연히 쉬운/어려운 농가일 수 있어, 농가를 5묶음으로 바꿔 가며 평균을 낸다.
        cv_r2 = cross_val_score(make_models()[name], X, y, cv=GroupKFold(n_splits=5), groups=groups, scoring='r2', n_jobs=-1)

        results[name] = {
            'random_split': random_score,
            'farm_split': farm_score,
            'farm_cv5_r2_mean': round(float(cv_r2.mean()), 3),
            'farm_cv5_r2_std': round(float(cv_r2.std()), 3),
        }
        print(f'  무작위 분할   R²={random_score["r2"]}  MAE={random_score["mae"]}℃  RMSE={random_score["rmse"]}℃')
        print(f'  농가 단위 분할 R²={farm_score["r2"]}  MAE={farm_score["mae"]}℃  RMSE={farm_score["rmse"]}℃  ({farm_score["seconds"]}초)')
        print(f'  농가 5겹 교차검증 R² 평균={cv_r2.mean():.3f} (±{cv_r2.std():.3f})')

    # 6. 비교표 출력 + 저장
    table = pd.DataFrame({
        name: {
            '무작위 R²': r['random_split']['r2'],
            '무작위 MAE(℃)': r['random_split']['mae'],
            '무작위 RMSE(℃)': r['random_split']['rmse'],
            '농가단위 R²': r['farm_split']['r2'],
            '농가단위 MAE(℃)': r['farm_split']['mae'],
            '농가단위 RMSE(℃)': r['farm_split']['rmse'],
            '농가 5겹 R² 평균': r['farm_cv5_r2_mean'],
        }
        for name, r in results.items()
    }).T
    print('\n=== 모델 비교표 ===')
    print(table)

    top = max(results, key=lambda n: results[n]['farm_cv5_r2_mean'])
    print(f'\n농가 5겹 교차검증 기준 가장 정확한 모델: {top}')
    # 서비스에는 단조 제약 모델을 사용 (정확도가 비슷하면 상식에 맞는 예측을 우선)
    best = '랜덤포레스트(단조 제약)'
    print(f'서비스 사용 모델: {best}')

    output = {
        'features': FEATURES,
        'rows': int(len(df)),
        'farms': int(len(farms)),
        'test_farms': int(len(test_farms)),
        'results': results,
        'best_model': best,
    }
    with open(RESULT_PATH, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f'저장 완료: {RESULT_PATH}')


# 주요 설명
# - 데이터 : train_models.py와 같은 전처리 규칙을 적용하고, 온도 예측에 필요한 컬럼의 결측 행만 제거했습니다.
# - 입력/정답 : 외부온도·일사량·풍속 + 작물(원-핫) → 온실 내부 온도
# - 모델 : 선형회귀(기준선), KNN(스케일링 후 가까운 10개 평균), 랜덤포레스트(트리 100개 평균)
# - 검증 : 무작위 분할(수업 방식)과 농가 단위 분할을 함께 보여 주어, 누수로 성능이 부풀려지는 문제를 확인합니다.
#          발표·보고서에는 농가 단위 결과를 사용합니다.
# - 수업 외 기법 : RandomForestRegressor, KNeighborsRegressor, GroupKFold, make_pipeline (각 줄 주석에 이유 표시)
