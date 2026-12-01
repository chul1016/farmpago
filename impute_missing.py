# Farm'ACO(팜파고) - 결측치 대체 실험: "지우기" 대신 "올바른 값으로 채우기"
#
# 문제
#   기존 전처리는 외부온도·일사량·풍속·내부온도 중 하나라도 비면 행을 지워서
#   360,421행 → 175,237행으로 51%가 사라졌다.
#
# 결측 구조 분석 결과 (이 파일 3장 출력)
#   - 대부분 몇 주~몇 달씩 통째로 빈 구간이고, 17개 농가는 일사량·풍속 센서가 아예 없다.
#   - 날짜 컬럼이 없어 다른 농가의 "같은 시각" 값을 빌려 올 수도 없다.
#   → 통째로 빈 외부온도·일사량을 채우면 "올바른 값"이 아니라 지어낸 값이 되므로 채우지 않는다.
#
# 대체 규칙 (근거가 있는 값만)
#   1) 짧은 공백 보간 : 같은 농가, 원본에서 이어진 행(1시간 간격) 안의 3시간 이하 공백만 앞뒤 값으로 선형 보간
#   2) 풍속 중앙값   : 풍속만 빈 행은 그 농가의 풍속 중앙값 (없으면 같은 시군 중앙값)
#                      풍속은 중요도 1.8%로 가장 작아 대체 오차의 영향이 작다
#   3) 정답(내부온도)은 대체하지 않는다 (지어낸 정답으로 학습·평가하면 성능이 거짓으로 오름)
#   4) 추가 데이터 실험 : data/region_2025_winter.csv(타 지역 2025년 겨울)를 정리해서 학습에만 추가
#
# 공정한 평가
#   대체한 행은 학습에만 쓰고, 평가는 항상 "원래 결측이 없던 실제 행"으로만 한다.
#   평가 농가 9곳 · 5겹 묶음은 compare_models.py와 같다 → 대체 전(A) 결과가 기존 비교표와 같게 재현됨.
#
# 실행 : python impute_missing.py   (약 10~15분, MLP가 대부분)
# 결과 : model/impute_results.json  (Streamlit 홈 '성능 검증'에서 표시)

import json
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error

# 기존 코드와 같은 상수·입력 생성·모델 설정을 그대로 사용 (기존 파일 수정 없음)
from compare_models import make_models, DATA_PATH, CROPS, FEATURES, TARGET
from mlp_model import make_mlp

X_COLUMNS = FEATURES + [f'품목_{c}' for c in CROPS]


def make_xy(df):
    """compare_models.make_xy와 같은 입력. 일부 작물이 없는 부분집합에서도 컬럼이 빠지지 않게 고정"""
    X = pd.get_dummies(df[['품목'] + FEATURES], columns=['품목'], dtype=int).reindex(columns=X_COLUMNS, fill_value=0)
    return X, df[TARGET]

SEED = 42
INTERP_LIMIT = 3  # 보간할 최대 공백 길이(시간)
REGION_PATH = 'data/region_2025_winter.csv'
OUT_PATH = 'model/impute_results.json'
NIGHT_HOURS = [0, 1, 2, 3, 4, 5, 20, 21, 22, 23]

VARIANTS = {
    'A': '대체 전 (결측 행 삭제)',
    'B': '짧은 공백 보간 (3시간 이하)',
    'C': '보간 + 풍속 중앙값 대체',
    'D': 'C + 2025 겨울 타 지역 데이터',
}


# 1. 데이터 불러오기 + 기존과 같은 전처리 (결측 행은 아직 지우지 않음)
def load_raw():
    df = pd.read_csv(DATA_PATH, encoding='cp949')
    df = df.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})
    df = df.drop(columns=['누적일사량_외부', '토양온도', '풍향'])
    df = df[df['정제_여부'] != 4]
    df = df[df['품목'].isin(CROPS)].copy()
    df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)
    # 연속 구간 번호: 농가가 바뀌거나 원본 행 번호가 1 이상 건너뛰면 새 구간 (구간을 넘어 보간하지 않음)
    row_no = pd.Series(df.index, index=df.index)
    df['구간'] = ((df['농가'] != df['농가'].shift()) | (row_no.diff() != 1)).cumsum()
    return df


# 2. 대체 함수
def fill_short_gaps(s, limit):
    """양쪽 값이 있는 공백 중 길이가 limit 이하인 것만 선형 보간 (긴 공백은 일부도 채우지 않음)"""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform('size')
    filled = s.interpolate(limit_area='inside')
    return s.where(~(isna & (run_len <= limit)), filled)


def impute(df):
    out = df.copy()
    log = {}
    for c in FEATURES:
        before = out[c].isna()
        out[c] = out.groupby('구간')[c].transform(lambda s: fill_short_gaps(s, INTERP_LIMIT))
        log[c] = {'interp': int((before & out[c].notna()).sum())}

    # 풍속 중앙값: 농가 → 시군 → 전체 순서로 대체
    wind_before = out['풍속_외부'].isna()
    farm_med = out.groupby('농가')['풍속_외부'].transform('median')
    city_med = out.groupby('시군')['풍속_외부'].transform('median')
    out['풍속_외부'] = out['풍속_외부'].fillna(farm_med).fillna(city_med).fillna(out['풍속_외부'].median())
    log['풍속_외부']['median'] = int((wind_before & out['풍속_외부'].notna()).sum())
    out['풍속대체'] = wind_before
    return out, log


# 3. 추가 데이터 정리 (타 지역 2025년 1~3월)
def load_region():
    r = pd.read_csv(REGION_PATH, encoding='utf-8-sig')
    raw_rows = len(r)
    r['품목'] = r['품목'].replace({'토마토': '완숙토마토'})  # 일반 토마토 = 완숙토마토로 간주
    r = r[r['품목'].isin(CROPS)]  # 딸기·파프리카 제외 (서비스 작물 아님)
    crop_rows = len(r)
    # 이상값 제거: 1~3월 외부 25℃ 초과, 풍속 15m/s 초과, 밤 시간 일사량 50 초과
    bad = (r['외부온도'] > 25) | (r['풍속_외부'] > 15) | (r['시'].isin(NIGHT_HOURS) & (r['일사량_외부'] > 50))
    r = r[~bad].copy()
    r['농가'] = '지역_' + r['시도'] + '_' + r['시군'] + '_' + r['품목']
    info = {'raw_rows': raw_rows, 'crop_rows': crop_rows, 'clean_rows': len(r),
            'min_outside_temp': round(float(r['외부온도'].min()), 2)}
    return r[['농가', '품목'] + FEATURES + [TARGET]], info


# 4. 평가: 학습은 변형 데이터 전체, 평가는 원래 결측이 없던 실제 행만
def fit_predict(model, train, test):
    Xtr, ytr = make_xy(train)
    Xte, yte = make_xy(test)
    start = time.time()
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return {'r2': round(r2_score(yte, pred), 3), 'mae': round(mean_absolute_error(yte, pred), 2),
            'seconds': round(time.time() - start, 1)}


def evaluate_variant(make_model, data, extra, base, test_farms, fold_of):
    """data: 이번 변형의 경기도 데이터(orig=원래 결측 없던 행), extra: 학습에만 넣는 추가 데이터"""
    def with_extra(train):
        return pd.concat([train, extra], ignore_index=True) if extra is not None else train

    # 무작위 분할 (기존과 같은 비율·seed) - 평가는 실제 행만
    tr_idx, te_idx = train_test_split(np.arange(len(data)), test_size=0.2, random_state=SEED)
    test = data.iloc[te_idx]
    random_score = fit_predict(make_model(), with_extra(data.iloc[tr_idx]), test[test['orig']])

    # 농가 단위 분할 (기존과 같은 평가 농가 9곳)
    is_test = data['농가'].isin(test_farms)
    farm_score = fit_predict(make_model(), with_extra(data[~is_test]), data[is_test & data['orig']])

    # 농가 단위 5겹 (기존과 같은 묶음, 대체로 새로 생긴 농가는 항상 학습 쪽)
    fold = data['농가'].map(fold_of)
    cv = []
    for k in range(5):
        res = fit_predict(make_model(), with_extra(data[fold != k]), data[(fold == k) & data['orig']])
        cv.append(res['r2'])
    return {'random_split': random_score, 'farm_split': farm_score,
            'farm_cv5_r2_mean': round(float(np.mean(cv)), 3), 'farm_cv5_r2_std': round(float(np.std(cv)), 3),
            'train_rows': int(len(data) + (len(extra) if extra is not None else 0))}


if __name__ == '__main__':
    raw = load_raw()
    total = len(raw)
    print(f'전처리 후 전체 {total:,}행 / 농가 {raw["농가"].nunique()}곳')

    filled, fill_log = impute(raw)
    orig_ok = raw[FEATURES + [TARGET]].notna().all(axis=1)

    # 변형 데이터 만들기 (정답 결측 행은 모든 변형에서 제외)
    interp_only = raw.copy()
    interp_only[FEATURES] = filled[FEATURES]
    interp_only.loc[filled['풍속대체'], '풍속_외부'] = np.nan  # B는 풍속 중앙값 대체를 하지 않음
    keep = ['농가', '품목'] + FEATURES + [TARGET, 'orig']
    sets = {}
    for key, src in [('A', raw), ('B', interp_only), ('C', filled)]:
        d = src.assign(orig=orig_ok)
        sets[key] = d[d[FEATURES + [TARGET]].notna().all(axis=1)][keep].reset_index(drop=True)
    region, region_info = load_region()
    region['orig'] = False

    # ── 결측치 대체 전/후 비교표
    rows = []
    for c in FEATURES + [TARGET]:
        miss = int(raw[c].isna().sum())
        interp = fill_log.get(c, {}).get('interp', 0)
        med = fill_log.get(c, {}).get('median', 0)
        rows.append({'컬럼': c, '결측(대체 전)': miss, '결측률(대체 전)': round(miss / total * 100, 1),
                     '보간으로 채움': interp, '중앙값으로 채움': med,
                     '결측(대체 후)': miss - interp - med,
                     '결측률(대체 후)': round((miss - interp - med) / total * 100, 1)})
    missing_table = pd.DataFrame(rows)
    print('\n=== 1. 컬럼별 결측치 대체 전/후 ===')
    print(missing_table.to_string(index=False))

    usable = []
    for key in 'ABC':
        d = sets[key]
        usable.append({'단계': VARIANTS[key], '학습 가능 행': len(d), '전체 대비(%)': round(len(d) / total * 100, 1),
                       '농가 수': int(d['농가'].nunique()), '대체값이 들어간 행': int((~d['orig']).sum())})
    usable.append({'단계': VARIANTS['D'], '학습 가능 행': len(sets['C']) + len(region),
                   '전체 대비(%)': None, '농가 수': int(sets['C']['농가'].nunique()),
                   '대체값이 들어간 행': int((~sets['C']['orig']).sum())})
    usable_table = pd.DataFrame(usable)
    print('\n=== 2. 학습에 쓸 수 있는 행 ===')
    print(usable_table.to_string(index=False))
    print(f"  추가 데이터: 원본 {region_info['raw_rows']:,}행 → 서비스 작물 {region_info['crop_rows']:,}행 "
          f"→ 이상값 제거 후 {region_info['clean_rows']:,}행 (외부온도 최저 {region_info['min_outside_temp']}℃)")

    # ── 기존과 같은 평가 농가 / 5겹 묶음 (대체 전 A 기준)
    base = sets['A']
    farms = base['농가'].unique()
    rng = np.random.RandomState(SEED)
    test_farms = set(rng.choice(farms, size=max(1, int(len(farms) * 0.25)), replace=False))
    Xa, ya = make_xy(base)
    fold_of = {}
    for k, (_, te) in enumerate(GroupKFold(n_splits=5).split(Xa, ya, groups=base['농가'])):
        for f in base['농가'].iloc[te].unique():
            fold_of[f] = k

    with open('model/mlp_results.json', encoding='utf-8') as f:
        hidden = tuple(json.load(f)['hidden_selected'])
    model_makers = {name: (lambda n=name: make_models()[n]) for name in make_models()}
    model_makers['MLP'] = lambda: make_mlp(hidden)

    # ── 변형 × 모델 평가
    results = {}
    for key in 'ABCD':
        data = sets['C'] if key == 'D' else sets[key]
        extra = region if key == 'D' else None
        results[key] = {}
        for name, maker in model_makers.items():
            t0 = time.time()
            results[key][name] = evaluate_variant(maker, data, extra, base, test_farms, fold_of)
            r = results[key][name]
            print(f"[{key}] {name:14s} 무작위 {r['random_split']['r2']:.3f} | 농가 {r['farm_split']['r2']:.3f} "
                  f"({r['farm_split']['mae']}℃) | 5겹 {r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}"
                  f"  ({time.time() - t0:.0f}초)")

    print('\n=== 3. 결측치 대체 전/후 R² (평가는 모두 원래 실제 행) ===')
    for name in model_makers:
        line = ' | '.join(f"{key} {results[key][name]['farm_split']['r2']:.3f}/{results[key][name]['farm_cv5_r2_mean']:.3f}"
                          for key in 'ABCD')
        print(f'  {name:14s} (농가 R²/5겹 R²)  {line}')

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump({
            'variants': VARIANTS,
            'interp_limit_hours': INTERP_LIMIT,
            'total_rows': total,
            'missing_table': missing_table.to_dict(orient='records'),
            'usable_table': usable_table.to_dict(orient='records'),
            'region_info': region_info,
            'eval_note': '대체한 행은 학습에만 사용, 평가는 원래 결측이 없던 실제 행만 (평가 농가 9곳·5겹 묶음은 기존과 동일)',
            'results': results,
        }, f, ensure_ascii=False, indent=2)
    print(f'\n저장 완료: {OUT_PATH}')
