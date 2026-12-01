# Farm'ACO(팜파고) - 전처리 전/후 비교표
#
# 1) 단계별 변화 : 원본 → 전처리 각 단계 → 온도 예측용 (기존: 결측 행 삭제 / 개선: 결측치 대체)
# 2) 컬럼별 변화 : 결측률, 평균, 최소~최대가 전처리 전후에 어떻게 달라졌는지
#
# 실행 : python preprocess_report.py   (약 30초)
# 결과 : model/preprocess_report.json  (Streamlit 홈 '성능 검증'에서 표시)

import json
import pandas as pd

from compare_models import DATA_PATH, CROPS, FEATURES, TARGET
from impute_missing import impute  # 결측치 대체 규칙은 impute_missing.py와 같은 함수 사용

OUT_PATH = 'model/preprocess_report.json'
DROP_COLS = ['누적일사량_외부', '토양온도', '풍향']


def shape_row(step, df, how, why):
    return {'단계': step, '행': int(len(df)), '컬럼': int(df.shape[1]), '처리': how, '이유': why}


if __name__ == '__main__':
    raw = pd.read_csv(DATA_PATH, encoding='cp949')
    steps = [shape_row('원본', raw, "CSV 읽기 (encoding='cp949')", '공공데이터 한글 인코딩')]

    df = raw.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})
    steps.append(shape_row('1. 컬럼 의미 정리', df, '정제_값 → 외부온도, 측정_값 → 풍향',
                           '내부온도와 상관 0.77 · 값 범위(0~359)로 판단'))
    df = df.drop(columns=DROP_COLS)
    steps.append(shape_row('2. 결측 과다 컬럼 삭제', df, '누적일사량 · 토양온도 · 풍향 삭제', '결측 56~90%'))
    df = df[df['정제_여부'] != 4]
    steps.append(shape_row('3. 이상 그룹 제외', df, '정제_여부 = 4 제거', '외부온도 결측 69%, 평균 0.9℃로 비정상'))
    df = df[df['품목'].isin(CROPS)].copy()
    steps.append(shape_row('4. 식용 작물만', df, '오이 · 방울토마토 · 완숙토마토', '국화 제외'))
    df['농가'] = df['시군'] + '_' + df['품목'] + '_' + df['농가_ID'].astype(str)
    steps.append(shape_row('5. 농가 키 생성', df, '시군 + 품목 + 농가_ID', f'농가_ID가 지역마다 중복 → {df["농가"].nunique()}농가'))

    cols = FEATURES + [TARGET]
    dropped = df.dropna(subset=cols)
    steps.append(shape_row('6. (기존) 결측 행 삭제', dropped, '입력 4개 중 하나라도 비면 삭제',
                           f'{len(dropped) / len(df):.0%}만 남음 · {dropped["농가"].nunique()}농가'))

    row_no = pd.Series(df.index, index=df.index)
    df['구간'] = ((df['농가'] != df['농가'].shift()) | (row_no.diff() != 1)).cumsum()
    filled, _ = impute(df)
    imputed = filled.drop(columns=['구간', '풍속대체']).dropna(subset=cols)  # 대체용 보조 컬럼 제외
    steps.append(shape_row('6. (개선) 결측치 대체 후', imputed, '3시간 이하 공백 보간 + 풍속 농가 중앙값',
                           f'{len(imputed) / len(df):.0%} 사용 · {imputed["농가"].nunique()}농가 · 정답은 대체 안 함'))

    # 컬럼별 전/후 (원본 vs 최종 온도 예측용 데이터)
    raw_named = raw.rename(columns={'정제_값': '외부온도', '측정_값': '풍향'})
    columns = []
    for c in raw_named.columns:
        before = raw_named[c]
        row = {'컬럼': c, '원본 결측률(%)': round(before.isna().mean() * 100, 1)}
        num = pd.api.types.is_numeric_dtype(before)
        if num:
            row['원본 평균'] = round(float(before.mean()), 1)
            row['원본 범위'] = f'{before.min():g} ~ {before.max():g}'
        if c in DROP_COLS:
            row['처리'] = '컬럼 삭제'
        elif c in cols:
            for tag, data in [('기존', dropped), ('개선', imputed)]:
                row[f'{tag} 결측률(%)'] = round(data[c].isna().mean() * 100, 1)
                row[f'{tag} 평균'] = round(float(data[c].mean()), 1)
                row[f'{tag} 범위'] = f'{data[c].min():g} ~ {data[c].max():g}'
            row['처리'] = '정답 · 결측 행 제외' if c == TARGET else '모델 입력 · 결측 대체/제외'
        elif c in ['시군', '품목', '농가_ID']:
            row['처리'] = '농가 키 · 작물 원-핫에 사용'
        elif c == '정제_여부':
            row['처리'] = '4 그룹 제외 후 사용 안 함'
        else:
            row['처리'] = '온도 예측에 사용 안 함' + (' (이상 탐지에 사용)' if c in ['상대습도_내부', '잔존CO2'] else '')
        columns.append(row)

    steps_df, cols_df = pd.DataFrame(steps), pd.DataFrame(columns)
    pd.set_option('display.width', 250)
    print('=== 1. 전처리 단계별 변화 ===')
    print(steps_df[['단계', '행', '컬럼', '처리']].to_string(index=False))
    print('\n=== 2. 컬럼별 전처리 전/후 ===')
    print(cols_df.astype(object).fillna('').to_string(index=False))

    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump({'steps': steps, 'columns': columns}, f, ensure_ascii=False, indent=2)
    print(f'\n저장 완료: {OUT_PATH}')
