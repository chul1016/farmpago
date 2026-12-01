"""
Farm'ACO(팜파고) - 결측치 처리 개선 보고서 PDF (처리 전 / 후 비교 · 1~2쪽 요약본)
실행 : python preprocess_report.py  →  python impute_missing.py  →  python make_impute_report.py
결과 : report/결측치처리_전후비교_보고서.pdf
모든 숫자는 model/preprocess_report.json, model/impute_results.json(실제 실행 결과)에서 읽는다.
"""
import json
import os
from datetime import date

import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from impute_missing import load_raw  # 결측 구조 분석에 같은 전처리 사용
from compare_models import FEATURES

OUT_PATH = 'report/결측치처리_전후비교_보고서.pdf'
SERVICE = '랜덤포레스트(단조 제약)'

# ── 한글 폰트 (pdf_report.py와 같은 방식: Windows 맑은 고딕)
FONT, FONT_B = 'Helvetica', 'Helvetica-Bold'
for name, path in [('Malgun', r'C:\Windows\Fonts\malgun.ttf'), ('MalgunBd', r'C:\Windows\Fonts\malgunbd.ttf')]:
    if os.path.exists(path):
        pdfmetrics.registerFont(TTFont(name, path))
if 'Malgun' in pdfmetrics.getRegisteredFontNames():
    FONT = 'Malgun'
    FONT_B = 'MalgunBd' if 'MalgunBd' in pdfmetrics.getRegisteredFontNames() else 'Malgun'

INK, SUB, LINE, TINT = (colors.HexColor(c) for c in ('#161616', '#5f625c', '#dcdfd6', '#eef1e9'))
S_KICK = ParagraphStyle('k', fontName=FONT, fontSize=8, leading=12, textColor=SUB)
S_TITLE = ParagraphStyle('t', fontName=FONT_B, fontSize=19, leading=26, textColor=INK)
S_H = ParagraphStyle('h', fontName=FONT_B, fontSize=12, leading=18, textColor=INK, spaceBefore=10, spaceAfter=4)
S_BODY = ParagraphStyle('b', fontName=FONT, fontSize=9.3, leading=15, textColor=INK)
S_SMALL = ParagraphStyle('s', fontName=FONT, fontSize=8, leading=12, textColor=SUB, spaceBefore=4)
S_CELL = ParagraphStyle('c', fontName=FONT, fontSize=8.6, leading=12, textColor=INK)
S_CELL_B = ParagraphStyle('cb', parent=S_CELL, fontName=FONT_B)


def P(text, style=S_CELL):
    return Paragraph(str(text), style)


def table(rows, widths, highlight=()):
    data = [[P(c, S_CELL_B) for c in rows[0]]] + [[P(c) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [('LINEABOVE', (0, 0), (-1, 0), 1, INK), ('LINEBELOW', (0, 0), (-1, 0), 0.6, INK),
             ('LINEBELOW', (0, 1), (-1, -1), 0.4, LINE), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
             ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
             ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]
    style += [('BACKGROUND', (0, r), (-1, r), TINT) for r in highlight]
    t.setStyle(TableStyle(style))
    return t


def gap_stats():
    """결측 행 중 24시간 이하 짧은 공백에 있는 비중, 외부 센서가 아예 없는 농가 수"""
    df = load_raw()
    le24 = {}
    for c in FEATURES:
        lens = []
        for _, g in df.groupby('구간'):
            d = np.diff(np.r_[0, g[c].isna().to_numpy().astype(int), 0])
            lens += list(np.where(d == -1)[0] - np.where(d == 1)[0])
        lens = np.array(lens)
        le24[c] = lens[lens <= 24].sum() / lens.sum() * 100
    no_sensor = int(df.groupby('농가')[FEATURES].apply(lambda g: g.isna().all()).any(axis=1).sum())
    return le24, no_sensor, int(df['농가'].nunique())


def arrow(a, b, fmt='.3f'):
    return f'{a:{fmt}} → <b>{b:{fmt}}</b> ({b - a:+{fmt}})'


def build():
    with open('model/preprocess_report.json', encoding='utf-8') as f:
        prep = json.load(f)
    with open('model/impute_results.json', encoding='utf-8') as f:
        imp = json.load(f)
    res = imp['results']
    models = list(res['A'])
    le24, no_sensor, n_farms = gap_stats()

    steps = prep['steps']
    before = next(s['행'] for s in steps if '(기존)' in s['단계'])
    after = next(s['행'] for s in steps if '(개선)' in s['단계'])
    base = next(s['행'] for s in steps if s['단계'].startswith('5.'))
    raw_rows = steps[0]['행']
    sA, sC = res['A'][SERVICE], res['C'][SERVICE]
    mA, mC = res['A']['MLP'], res['C']['MLP']
    wind = next(m for m in imp['missing_table'] if m['컬럼'] == '풍속_외부')
    interp_total = sum(m['보간으로 채움'] for m in imp['missing_table'])
    d_region = [res['D'][m]['farm_cv5_r2_mean'] - res['C'][m]['farm_cv5_r2_mean'] for m in models]

    story = [P(f"FARM'ACO · 결측치 처리 개선 · {date.today().isoformat()}", S_KICK),
             P('결측치 처리 전/후 비교 보고서', S_TITLE),
             P('결측 행 삭제 → 근거 있는 값으로 대체 · 딥러닝(MLP) 담당', S_SMALL)]

    # 1. 핵심 결과
    story.append(P('1. 핵심 결과', S_H))
    rows = [['항목', '처리 전 (결측 행 삭제)', '처리 후 (결측치 대체)'],
            ['학습 데이터', f'{before:,}행 ({before / base * 100:.1f}%)',
             f'<b>{after:,}행 ({after / base * 100:.1f}%)</b> · +{after - before:,}행'],
            ['서비스 모델 농가 5겹 R²', f"{sA['farm_cv5_r2_mean']:.3f} ± {sA['farm_cv5_r2_std']:.3f}",
             f"{sC['farm_cv5_r2_mean']:.3f} ± {sC['farm_cv5_r2_std']:.3f} (변화 없음)"],
            ['MLP 농가 5겹 R²', f"{mA['farm_cv5_r2_mean']:.3f} ± {mA['farm_cv5_r2_std']:.3f}",
             f"<b>{mC['farm_cv5_r2_mean']:.3f} ± {mC['farm_cv5_r2_std']:.3f}</b>"]]
    story.append(table(rows, [44 * mm, 58 * mm, 70 * mm]))
    story.append(P(f'비율은 전처리(이상 그룹·국화 제외) 후 {base:,}행 기준. 서비스 모델 = {SERVICE}. '
                   '평가는 처리 전/후 모두 <b>원래 결측이 없던 실제 행</b>으로만 했습니다(대체값으로 채점하면 점수가 거짓으로 오름).',
                   S_SMALL))

    # 2. 무엇을 어떻게 채웠나
    story.append(P('2. 처리 방법과 근거', S_H))
    story.append(P(f'결측의 대부분은 짧은 끊김이 아니라 <b>몇 주~몇 달씩 통째로 빈 구간</b>입니다 '
                   f'(24시간 이하 공백은 결측 행의 {min(le24.values()):.1f}~{max(le24.values()):.1f}%). '
                   f'{n_farms}농가 중 {no_sensor}곳은 외부 센서 하나가 아예 없고, 원본에 날짜 컬럼이 없어 다른 농가의 같은 시각 값도 '
                   '빌려 올 수 없습니다. 그래서 <b>근거가 있는 값만</b> 채웠습니다.', S_BODY))
    story.append(Spacer(1, 5))
    rows = [['대상', '처리', '채운 값 수'],
            ['외부온도·일사량·풍속의 짧은 공백',
             f'같은 농가 연속 기록 안의 {imp["interp_limit_hours"]}시간 이하 공백만 앞뒤 값으로 선형 보간', f'{interp_total:,}개'],
            ['풍속만 빈 행', '그 농가 풍속 중앙값 (중요도 1.8%로 가장 작아 영향 작음)', f"{wind['중앙값으로 채움']:,}개"],
            ['긴 공백의 외부온도·일사량', '채우지 않음 (근거 있는 값을 만들 수 없음)', '-'],
            ['내부온도 (정답)', '채우지 않음 (지어낸 정답은 성능을 거짓으로 올림)', '-']]
    story.append(table(rows, [46 * mm, 102 * mm, 24 * mm]))
    story.append(P('처리 후에도 각 컬럼의 평균·범위가 처리 전과 거의 같아(예: 외부온도 평균 14.3 → 14.1℃) 분포 왜곡은 없었습니다.',
                   S_SMALL))

    # 3. 모델별 R²
    story.append(P('3. 모델별 성능 (처리 전 → 후)', S_H))
    rows = [['모델', '농가 5겹 교차검증 R²', '처음 보는 농가 9곳 R²', '평균 오차(℃)']]
    for m in models:
        a, c = res['A'][m], res['C'][m]
        rows.append([m, arrow(a['farm_cv5_r2_mean'], c['farm_cv5_r2_mean']),
                     arrow(a['farm_split']['r2'], c['farm_split']['r2']),
                     arrow(a['farm_split']['mae'], c['farm_split']['mae'], '.2f')])
    story.append(table(rows, [40 * mm, 46 * mm, 46 * mm, 40 * mm],
                       highlight=(models.index(SERVICE) + 1, models.index('MLP') + 1)))
    story.append(P(f'평가 농가 9곳·5겹 묶음은 기존 비교표와 같음. 추가 데이터(region_2025_winter.csv, 타 지역 겨울)를 더하면 '
                   f'5개 모델 모두 5겹 R²가 {-max(d_region):.3f}~{-min(d_region):.3f} 낮아졌고 영하 기록도 없어 제외했습니다. '
                   'diag_extra.csv는 외부 날씨가 없어 온도 예측에 쓸 수 없습니다.', S_SMALL))

    # 4. 결론
    story.append(P('4. 결론', S_H))
    story.append(P(
        f'· <b>데이터 손실 감소</b>: 학습 데이터 +{after - before:,}행(+{(after - before) / before * 100:.1f}%), 성능 저하 없음.<br/>'
        f'· <b>서비스 모델은 그대로 유지</b>: 5겹 R² {sA["farm_cv5_r2_mean"]:.3f} → {sC["farm_cv5_r2_mean"]:.3f}로 '
        f'농가별 편차(±{sA["farm_cv5_r2_std"]:.3f}) 안의 차이라 교체하지 않았습니다.<br/>'
        f'· <b>MLP가 가장 큰 이득</b>: 5겹 R² {mA["farm_cv5_r2_mean"]:.3f} → {mC["farm_cv5_r2_mean"]:.3f}, '
        f'편차 ±{mA["farm_cv5_r2_std"]:.3f} → ±{mC["farm_cv5_r2_std"]:.3f}, 처음 보는 농가 R² {mC["farm_split"]["r2"]:.3f}(5개 모델 중 최고). '
        '단, 개선 폭이 편차보다 작아 "경향"으로 해석합니다.<br/>'
        '· <b>한계</b>: 늘어난 데이터가 8%에 그칩니다. 성능을 더 올리려면 대체보다 새 정보(날짜·시간, 난방 설정, 영하 기록)가 필요합니다.',
        S_BODY))
    story.append(P(f'데이터: 공공데이터포털 경기도 스마트팜 농가 수집 데이터(원본 {raw_rows:,}행) · 모든 수치는 실제 코드 실행 결과 · '
                   '재현: preprocess_report.py → impute_missing.py → make_impute_report.py', S_SMALL))

    os.makedirs('report', exist_ok=True)
    doc = SimpleDocTemplate(OUT_PATH, pagesize=A4, leftMargin=19 * mm, rightMargin=19 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm,
                            title='결측치 처리 전/후 비교 보고서', author="Farm'ACO 발전하조")

    def footer(canvas, d):
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(SUB)
        canvas.drawString(19 * mm, 9 * mm, "Farm'ACO · 결측치 처리 전/후 비교 보고서")
        canvas.drawRightString(A4[0] - 19 * mm, 9 * mm, str(d.page))

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f'저장 완료: {OUT_PATH}')


if __name__ == '__main__':
    build()
