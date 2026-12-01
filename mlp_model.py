# Farm'ACO(팜파고) - 딥러닝(MLP) 온실 내부 온도 예측 + 기존 모델과 같은 방식으로 평가
#
# 목적
#   기존 머신러닝 모델(선형회귀·KNN·랜덤포레스트)과 "같은 입력, 같은 분할, 같은 평가 함수"로
#   다층 퍼셉트론(MLP)을 학습·평가해서 비교표(model/compare_results.json)에 추가한다.
#
# 입력 : 외부온도, 일사량, 풍속 + 작물 원-핫 (compare_models.make_xy 그대로 사용)
# 출력 : 온실 내부 온도(℃)
#
# 실행 : python mlp_model.py        (약 5~10분)
# 결과 : model/compare_results.json 에 "MLP" 항목 추가 (기존 항목은 그대로)
#        model/compare_results.backup.json (추가 전 원본 백업)
#        model/mlp_model.pkl (전체 데이터로 다시 학습한 MLP)
#        model/mlp_results.json (은닉층 후보 비교 + 한파 방향성 확인 결과)
#
# 주의 : compare_models.py를 다시 실행하면 compare_results.json을 새로 쓰므로 MLP 항목이 사라짐
#        → 그 다음에 이 파일을 한 번 더 실행하면 다시 추가됨

import json  # 결과 저장
import shutil  # 비교표 백업
import time  # 학습 시간 측정
import numpy as np
import pandas as pd
import joblib  # 모델 저장 (.pkl)
from sklearn.model_selection import train_test_split, cross_val_score, GroupKFold
from sklearn.preprocessing import StandardScaler  # MLP는 입력 크기(단위)에 민감 → 표준화 필수
from sklearn.neural_network import MLPRegressor  # 다층 퍼셉트론 회귀 (딥러닝)
from sklearn.ensemble import RandomForestRegressor  # 한파 비교용 (제약 없는 기존 RF)
from sklearn.pipeline import make_pipeline  # 스케일링 + MLP 묶기 (교차검증 때 평가 데이터 정보 누수 방지)

# 기존 코드의 전처리·입력 생성·평가 함수를 그대로 가져와서 "같은 조건" 보장 (기존 파일은 수정하지 않음)
from compare_models import load_data, make_xy, evaluate, DATA_PATH

RESULTS_PATH = 'model/compare_results.json'
SEED = 42  # compare_models.py와 같은 값

# 은닉층 후보: 학습 농가(27곳) 안에서만 비교해서 고름 (평가 농가 9곳은 고르는 데 쓰지 않음)
HIDDEN_CANDIDATES = [(32,), (64, 32), (128, 64, 32)]

# 한파 방향성 확인 조건: 오이 · 밤(일사량 0) · 풍속 1.0 m/s
#   풍속 1.0은 기존 랜덤포레스트로 기술정리 문서 수치(-15℃ → 12.8℃, -3℃ → 9.0℃)가 재현되는 조건
COLD_CROP, COLD_SOLAR, COLD_WIND = '오이', 0.0, 1.0


# 1. MLP 모델 정의
def make_mlp(hidden=(64, 32)):
    """StandardScaler + MLPRegressor를 Pipeline으로 묶는다."""
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=hidden,  # 은닉층 뉴런 수
            activation='relu',
            solver='adam',
            alpha=1e-4,  # L2 규제 (과적합 방지)
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=100,  # 최대 에폭
            early_stopping=True,  # 학습 데이터의 10%를 검증용으로 떼어 성능이 안 오르면 조기 종료
            n_iter_no_change=5,
            random_state=SEED,
        ),
    )


# 2. 은닉층 크기 고르기 (학습 농가 안에서 농가 단위 3겹 교차검증)
def select_hidden(X_train, y_train, groups_train):
    scores = {}
    for hidden in HIDDEN_CANDIDATES:
        start = time.time()
        cv = cross_val_score(make_mlp(hidden), X_train, y_train, cv=GroupKFold(n_splits=3),
                             groups=groups_train, scoring='r2')
        scores[str(hidden)] = round(cv.mean(), 3)
        print(f'  은닉층 {hidden}: 학습 농가 3겹 R²={cv.mean():.3f} ({time.time() - start:.0f}초)')
    best = max(HIDDEN_CANDIDATES, key=lambda h: scores[str(h)])
    return best, scores


# 3. 한파 방향성 확인: 외부온도만 바꿔 가며 예측
def cold_curve(model, columns, temps):
    rows = []
    for t in temps:
        row = {'외부온도': t, '일사량_외부': COLD_SOLAR, '풍속_외부': COLD_WIND}
        for c in ['오이', '방울토마토', '완숙토마토']:
            row[f'품목_{c}'] = 1 if c == COLD_CROP else 0
        rows.append(row)
    return model.predict(pd.DataFrame(rows)[columns]).round(1).tolist()


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    X, y = make_xy(df)
    groups = df['농가']

    # 3-1. 무작위 분할 (compare_models.py와 동일)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # 3-2. 농가 단위 분할 27/9 (compare_models.py · train_models.py와 같은 코드 → 같은 평가 농가)
    farms = df['농가'].unique()
    rng = np.random.RandomState(SEED)
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    is_test = df['농가'].isin(test_farms)
    print(f'농가 단위 분할: 학습 농가 {len(farms) - len(test_farms)}곳 / 평가 농가 {len(test_farms)}곳')

    # 4. 은닉층 크기 선택 (학습 농가만 사용)
    print('\n[MLP] 은닉층 크기 선택 중...')
    hidden, hidden_scores = select_hidden(X[~is_test], y[~is_test], groups[~is_test])
    print(f'  → 선택: {hidden}')

    # 5. 기존 모델과 같은 방식으로 평가
    print('\n[MLP] 평가 중...')
    random_score = evaluate(make_mlp(hidden), X_train, X_test, y_train, y_test)
    farm_score = evaluate(make_mlp(hidden), X[~is_test], X[is_test], y[~is_test], y[is_test])
    cv_r2 = cross_val_score(make_mlp(hidden), X, y, cv=GroupKFold(n_splits=5), groups=groups, scoring='r2')
    mlp_result = {
        'random_split': random_score,
        'farm_split': farm_score,
        'farm_cv5_r2_mean': round(cv_r2.mean(), 3),
        'farm_cv5_r2_std': round(cv_r2.std(), 3),
    }
    print(f'  무작위 분할   R²={random_score["r2"]}  MAE={random_score["mae"]}℃')
    print(f'  농가 단위 분할 R²={farm_score["r2"]}  MAE={farm_score["mae"]}℃')
    print(f'  농가 5겹 교차검증 R² 평균={cv_r2.mean():.3f} (±{cv_r2.std():.3f})')

    # 6. 비교표에 MLP 추가 (기존 항목·best_model은 건드리지 않음)
    shutil.copy(RESULTS_PATH, 'model/compare_results.backup.json')
    with open(RESULTS_PATH, encoding='utf-8') as f:
        compare = json.load(f)
    compare['results']['MLP'] = mlp_result
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(compare, f, ensure_ascii=False, indent=2)

    table = pd.DataFrame({
        name: {'무작위 R²': r['random_split']['r2'], '농가단위 R²': r['farm_split']['r2'],
               '농가단위 MAE(℃)': r['farm_split']['mae'],
               '농가 5겹 R²': f"{r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}"}
        for name, r in compare['results'].items()
    }).T
    print('\n=== 모델 비교표 (MLP 추가) ===')
    print(table.to_string())

    # 7. 전체 데이터로 다시 학습해서 저장 (train_models.py와 같은 방식)
    print('\n[MLP] 전체 데이터로 최종 학습 중...')
    final_mlp = make_mlp(hidden).fit(X, y)
    joblib.dump(final_mlp, 'model/mlp_model.pkl', compress=3)

    # 8. 한파 방향성 확인 (오이 · 밤 · 풍속 1.0) - 제약 없는 RF, 서비스 RF(단조 제약)와 비교
    rf_plain = RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=SEED).fit(X, y)
    rf_mono = joblib.load('model/temp_model.pkl')
    temps = list(range(-20, 6))
    curves = {
        'MLP': cold_curve(final_mlp, list(X.columns), temps),
        '랜덤포레스트': cold_curve(rf_plain, list(X.columns), temps),
        '랜덤포레스트(단조 제약)': cold_curve(rf_mono, list(X.columns), temps),
    }
    i15, i3 = temps.index(-15), temps.index(-3)
    print(f'\n=== 한파 방향성 ({COLD_CROP} · 일사량 {COLD_SOLAR} · 풍속 {COLD_WIND}) ===')
    for name, c in curves.items():
        flag = '역전' if c[i15] > c[i3] else '정상'
        print(f'  {name:14s} 외부 -15℃ → {c[i15]}℃ / -3℃ → {c[i3]}℃  ({flag})')
    print('\n  외부온도  ' + '  '.join(f'{name}' for name in curves))
    for k, t in enumerate(temps):
        print(f'  {t:5d}℃   ' + '   '.join(f'{curves[n][k]:5.1f}' for n in curves))

    with open('model/mlp_results.json', 'w', encoding='utf-8') as f:
        json.dump({
            'hidden_selected': list(hidden),
            'hidden_candidates_r2': hidden_scores,
            'metrics': mlp_result,
            'cold_check': {'crop': COLD_CROP, 'solar': COLD_SOLAR, 'wind': COLD_WIND,
                           'outside_temps': temps, 'predictions': curves},
        }, f, ensure_ascii=False, indent=2)
    print('\n저장 완료: model/compare_results.json (MLP 추가), model/mlp_model.pkl, model/mlp_results.json')
