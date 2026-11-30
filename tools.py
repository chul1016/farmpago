"""
FarmPAGO(팜파고) - ML 커스텀 툴
GPT가 Function Calling으로 호출하는 함수들과 JSON Schema 명세
"""
import json
import math
import numbers
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent
TEMP_MODEL = joblib.load(PROJECT_ROOT / 'model' / 'temp_model.pkl')
ANOMALY_MODELS = joblib.load(PROJECT_ROOT / 'model' / 'anomaly_models.pkl')
with open(PROJECT_ROOT / 'model' / 'meta.json', encoding='utf-8') as f:
    META = json.load(f)

CROPS = META['crops']
FEATURE_NAMES_KR = {'외부온도': '외부 온도', '일사량_외부': '일사량', '풍속_외부': '풍속'}


# 입력값 허용 범위 (웹 검색 결과에 잘못된 숫자가 섞여 들어와도 예측하지 않도록 거부)
VALID_RANGE = {
    '외부 기온(℃)': (-30, 50),
    '일사량(W/㎡)': (0, 1500),
    '풍속(m/s)': (0, 40),
    '내부 온도(℃)': (-10, 60),
    '습도(%)': (0, 100),
    'CO2(ppm)': (0, 5000),
}


def _check_range(values):
    """values: {항목명: 값}. bool/NaN/비숫자 및 범위 밖 항목이 있으면 오류 문장, 없으면 None을 돌려준다."""
    errors = []
    for name, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
            errors.append(f'{name} 값({value!r})이 유효한 숫자가 아닙니다.')
            continue
        num_val = float(value)
        low, high = VALID_RANGE[name]
        if not low <= num_val <= high:
            errors.append(f'{name} {value}은(는) 허용 범위({low}~{high}) 밖입니다.')
    return ' '.join(errors) if errors else None


def _make_x(crop, outside_temp, solar, wind):
    """학습 때와 같은 컬럼 순서로 입력 1행 만들기 (전처리 일관성)"""
    row = {'외부온도': outside_temp, '일사량_외부': solar, '풍속_외부': wind}
    for c in CROPS:
        row[f'품목_{c}'] = 1 if c == crop else 0
    return pd.DataFrame([row])[META['x_columns']]


def _rf_contributions(model, x):
    """랜덤포레스트 예측값을 '평균값 + 요인별 기여'로 분해 (워터폴 차트용)"""
    x_arr = x.to_numpy(dtype=np.float32)
    bias, contrib = 0.0, np.zeros(x_arr.shape[1])
    for est in model.estimators_:
        tree = est.tree_
        path = est.decision_path(x_arr).indices
        values = tree.value[:, 0, 0]
        bias += values[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            contrib[tree.feature[parent]] += values[child] - values[parent]
    n = len(model.estimators_)
    return bias / n, contrib / n


# ─────────────────────────────────────────
# 커스텀 툴 ① 온실 내부 온도 예측
# ─────────────────────────────────────────
def predict_inside_temp(crop, outside_temp, solar_radiation, wind_speed):
    if crop not in CROPS:
        return {'error': f'지원 작물은 {CROPS} 입니다.'}
    error = _check_range({'외부 기온(℃)': outside_temp, '일사량(W/㎡)': solar_radiation, '풍속(m/s)': wind_speed})
    if error:
        return {'error': error}
    x = _make_x(crop, outside_temp, solar_radiation, wind_speed)
    pred = float(TEMP_MODEL.predict(x)[0])
    base, contrib = _rf_contributions(TEMP_MODEL, x)

    # 기여도를 외부온도/일사량/풍속/작물 4개로 묶기
    grouped = {}
    for col, v in zip(META['x_columns'], contrib):
        key = '작물 특성' if col.startswith('품목_') else FEATURE_NAMES_KR[col]
        grouped[key] = grouped.get(key, 0) + float(v)

    # 비교 기준: 밤(일사량 0) 예측은 실제 농가의 '밤' 기록과, 낮 예측은 전체 기록과 비교
    #   (낮·밤을 합친 분포로 비교하면 원래 추운 새벽은 늘 하위권 → 거의 항상 '위험'이 나오던 문제 수정)
    is_night = solar_radiation == 0
    crop_stats = META['crop_stats'][crop]
    stats = crop_stats.get('온도_내부_밤', crop_stats['온도_내부']) if is_night else crop_stats['온도_내부']
    if pred < stats['p5']:
        level = '위험(저온)'
    elif pred < stats['p25']:
        level = '주의(저온)'
    elif pred > stats['p95']:
        level = '위험(고온)'
    elif pred > stats['p75']:
        level = '주의(고온)'
    else:
        level = '정상'

    return {
        'crop': crop,
        'input': {'외부온도': outside_temp, '일사량': solar_radiation, '풍속': wind_speed},
        'predicted_inside_temp': round(pred, 1),
        'level': level,
        'reference_range': {'하위5%': stats['p5'], '중간50%': [stats['p25'], stats['p75']], '상위5%': stats['p95']},
        'reference_basis': '실제 농가 밤 기록' if is_night else '실제 농가 전체 기록',
        'baseline': round(base, 1),
        'contributions': {k: round(v, 2) for k, v in grouped.items()},
        'model_note': f"경기도 {META['metrics']['total_farms']}개 스마트팜 실측 기반, "
                      f"처음 보는 농가 기준 평균 오차 ±{META['metrics']['mae']}℃",
        # 기록이 적은 혹한 구간은 예측이 실제보다 덜 떨어질 수 있음을 정직하게 알림
        'caution': (f"영하 10℃ 이하는 학습 기록이 적은 구간(밤 {META.get('low_temp_night_rows', '-')}행)이라 "
                    "실제 온실은 예측보다 더 낮아질 수 있습니다.") if outside_temp <= -10 else None,
    }


# ─────────────────────────────────────────
# 커스텀 툴 ② 온실 환경 이상 탐지
# ─────────────────────────────────────────
def detect_anomaly(crop, inside_temp, humidity, co2):
    if crop not in CROPS:
        return {'error': f'지원 작물은 {CROPS} 입니다.'}
    error = _check_range({'내부 온도(℃)': inside_temp, '습도(%)': humidity, 'CO2(ppm)': co2})
    if error:
        return {'error': error}
    x = pd.DataFrame([[inside_temp, humidity, co2]], columns=['온도_내부', '상대습도_내부', '잔존CO2'])
    model = ANOMALY_MODELS[crop]
    is_anomaly = bool(model.predict(x)[0] == -1)
    score = float(model.decision_function(x)[0])  # 음수일수록 이상

    stats = META['crop_stats'][crop]
    out_of_range = []
    for col, name, val in [('온도_내부', '온도', inside_temp), ('상대습도_내부', '습도', humidity), ('잔존CO2', 'CO2', co2)]:
        if val < stats[col]['p5']:
            out_of_range.append(f'{name} 낮음 ({val} < 실제 농가 하위 5% {stats[col]["p5"]})')
        elif val > stats[col]['p95']:
            out_of_range.append(f'{name} 높음 ({val} > 실제 농가 상위 5% {stats[col]["p95"]})')

    return {
        'crop': crop,
        'is_anomaly': is_anomaly,
        'anomaly_score': round(score, 3),
        'out_of_range': out_of_range,
        'note': '같은 작물 실제 스마트팜의 평소 환경 패턴과 비교한 결과입니다.',
    }


# ─────────────────────────────────────────
# Responses API용 JSON Schema 명세 (수업 자료: strict + additionalProperties False)
# ─────────────────────────────────────────
TOOL_SCHEMAS = [
    {
        'type': 'function',
        'name': 'predict_inside_temp',
        'description': '외부 기온, 일사량, 풍속으로 해당 작물 스마트팜 온실의 내부 온도를 예측한다. '
                       '밤(일사량 0)과 낮을 각각 호출하면 최저/최고 내부 온도를 알 수 있다.',
        'parameters': {
            'type': 'object',
            'properties': {
                'crop': {'type': 'string', 'enum': CROPS, 'description': '작물'},
                'outside_temp': {'type': 'number', 'description': '외부 기온(℃)'},
                'solar_radiation': {'type': 'number', 'description': '일사량(W/㎡). 밤 0, 흐린 낮 100~300, 맑은 낮 500~800'},
                'wind_speed': {'type': 'number', 'description': '풍속(m/s)'},
            },
            'required': ['crop', 'outside_temp', 'solar_radiation', 'wind_speed'],
            'additionalProperties': False,
        },
        'strict': True,
    },
    {
        'type': 'function',
        'name': 'detect_anomaly',
        'description': '온실 내부 온도, 습도, CO2가 같은 작물 실제 스마트팜의 평소 패턴에서 벗어났는지 탐지한다.',
        'parameters': {
            'type': 'object',
            'properties': {
                'crop': {'type': 'string', 'enum': CROPS, 'description': '작물'},
                'inside_temp': {'type': 'number', 'description': '내부 온도(℃)'},
                'humidity': {'type': 'number', 'description': '내부 상대습도(%)'},
                'co2': {'type': 'number', 'description': '내부 CO2(ppm)'},
            },
            'required': ['crop', 'inside_temp', 'humidity', 'co2'],
            'additionalProperties': False,
        },
        'strict': True,
    },
]

TOOL_FUNCTIONS = {
    'predict_inside_temp': predict_inside_temp,
    'detect_anomaly': detect_anomaly,
}


def run_tool(name, arguments_json):
    """GPT가 보낸 function_call을 실제 파이썬 함수로 실행 (JSON/인자 예외 안전 방어)."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return {'error': f'알 수 없는 도구: {name}'}
    if isinstance(arguments_json, dict):
        args = arguments_json
    else:
        try:
            args = json.loads(arguments_json) if arguments_json else {}
        except (TypeError, json.JSONDecodeError) as exc:
            return {'error': f'도구 인자 JSON 파싱 실패: {exc}'}
        if not isinstance(args, dict):
            return {'error': '도구 인자는 JSON 객체(dict) 형식이어야 합니다.'}
    try:
        return func(**args)
    except Exception as exc:
        return {'error': f'도구 실행 중 오류 발생: {exc}'}
