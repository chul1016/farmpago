# Farm'ACO(팜파고) - 입력 특성 추가 실험
#
# 목적
#   기본 입력(외부온도·일사량·풍속·작물)에 특성을 더 넣으면 온실 내부온도 예측이 좋아지는지 확인한다.
#   후보는 "예측할 때 실제로 값을 구할 수 있는 것"만 고른다 (기상청 예보·사용자 입력으로 얻을 수 있는 값).
#     - 강우감지        : 원본 컬럼 → 기상청 예보 강수 여부로 대체 가능
#     - 시군(원-핫)     : 원본 컬럼 → 사용자가 지역 선택
#     - 1시간 전 값     : 1시간 간격 연속 기록이라 농가별 shift → 기상청 시간별 예보로 대체 가능
#     - 최근 3시간 평균 : 온실이 열을 머금는 효과 반영 → 기상청 시간별 예보로 대체 가능
#   내부습도·CO2는 예보로 알 수 없으므로 후보에서 제외 (넣으면 성능이 좋아 보여도 실제 사용 불가)
#
# 검증 : 농가 단위 5겹 교차검증 (GroupKFold, compare_models.py와 같은 방식)
# 실행 : python feature_experiment.py
# 결과 : model/feature_experiment.json

import json
import pandas as pd
from sklearn.model_selection import cross_validate, GroupKFold  # 농가 단위 교차검증 (수업 외, 누수 방지)
from sklearn.linear_model import LinearRegression  # 수업 04강
from sklearn.ensemble import RandomForestRegressor  # 수업 외, compare_models.py와 같은 설정

DATA_PATH = 'data/smartfarm.csv'
CROPS = ['오이', '방울토마토', '완숙토마토']
BASE = ['외부온도', '일사량_외부', '풍속_외부']
TARGET = '온도_내부'


# 1. 데이터 불러오기 + 확정 전처리 (compare_models.py와 같은 규칙)
df = pd.read_csv(DATA_PATH, encoding='cp949')
df = df.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})
df = df.drop(columns=['누적일사량_외부', '토양온도', '풍향'])
df = df[df['정제_여부'] != 4]
df = df[df['품목'].isin(CROPS)]
df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)

# 2. 시간 특성 만들기: 결측 제거 "전에" 농가별로 만들어야 행 간격(1시간)이 유지된다
g = df.groupby('농가', sort=False)
df['외부온도_1h전'] = g['외부온도'].shift(1)
df['일사량_1h전'] = g['일사량_외부'].shift(1)
df['외부온도_3h평균'] = g['외부온도'].transform(lambda s: s.rolling(3, min_periods=3).mean())
df['일사량_3h평균'] = g['일사량_외부'].transform(lambda s: s.rolling(3, min_periods=3).mean())

print('강우감지 값 분포:', df['강우감지'].value_counts(dropna=False).head().to_dict())

LAG = ['외부온도_1h전', '일사량_1h전']
ROLL = ['외부온도_3h평균', '일사량_3h평균']

# 3. 모든 후보를 같은 행으로 비교하기 위해 필요한 컬럼이 다 있는 행만 사용
need = ['농가', '품목', '시군', '강우감지', TARGET] + BASE + LAG + ROLL
data = df[need].dropna().reset_index(drop=True)
print('실험용 크기:', data.shape, '/ 농가 수:', data['농가'].nunique())

crop_oh = pd.get_dummies(data['품목'], prefix='품목', dtype=int)
city_oh = pd.get_dummies(data['시군'], prefix='시군', dtype=int)


def build(cols, city=False):
    X = pd.concat([data[cols], crop_oh], axis=1)
    if city:
        X = pd.concat([X, city_oh], axis=1)
    return X


CANDIDATES = {
    '기본(현재 모델)': build(BASE),
    '+강우감지': build(BASE + ['강우감지']),
    '+시군': build(BASE, city=True),
    '+1시간 전 값': build(BASE + LAG),
    '+3시간 평균': build(BASE + ROLL),
    '+1시간 전 + 3시간 평균': build(BASE + LAG + ROLL),
}

y = data[TARGET]
groups = data['농가']
cv = GroupKFold(n_splits=5)
models = {
    '선형회귀': lambda: LinearRegression(),
    '랜덤포레스트': lambda: RandomForestRegressor(n_estimators=100, max_depth=12, n_jobs=-1, random_state=42),
}

# 4. 후보별 · 모델별 교차검증
results = {}
for cand, X in CANDIDATES.items():
    results[cand] = {}
    for mname, make in models.items():
        s = cross_validate(make(), X, y, cv=cv, groups=groups,
                           scoring=['r2', 'neg_mean_absolute_error'])
        r2, mae = s['test_r2'], -s['test_neg_mean_absolute_error']
        results[cand][mname] = {'r2_mean': round(r2.mean(), 3), 'r2_std': round(r2.std(), 3),
                                'mae_mean': round(mae.mean(), 2)}
        print(f'{cand:<22} {mname:<7} R²={r2.mean():.3f}(±{r2.std():.3f})  MAE={mae.mean():.2f}℃')

table = pd.DataFrame({c: {f'{m} R²': v[m]['r2_mean'] for m in models} |
                         {f'{m} MAE': v[m]['mae_mean'] for m in models}
                      for c, v in results.items()}).T
print('\n=== 특성 추가 실험 (농가 단위 5겹) ===')
print(table)

with open('model/feature_experiment.json', 'w', encoding='utf-8') as f:
    json.dump({'rows': int(len(data)), 'farms': int(data['농가'].nunique()), 'results': results},
              f, ensure_ascii=False, indent=2)
print('저장 완료: model/feature_experiment.json')
