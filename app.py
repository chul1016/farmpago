"""
Farm'ACO(팜파고) - Streamlit 웹 앱
실행: streamlit run app.py
"""
import os
import time
import json
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from dotenv import load_dotenv

from tools import predict_inside_temp, detect_anomaly, META, CROPS

load_dotenv()
HAS_KEY = bool(os.getenv('OPENAI_API_KEY'))

st.set_page_config(page_title="Farm'ACO | AI 온실 예보", page_icon='', layout='wide')

# ─────────────────────────────────────────
# 공통 스타일
# ─────────────────────────────────────────
st.markdown("""
<style>
/* ───────── 디자인 기준 ─────────
   실제 스마트팜 기업 사이트(N.THING, Source.ag, Priva, Ridder 등)를 브라우저로 열어 확인한 공통 패턴:
   밝은 미색 배경 · 검정 글자 · 포인트 색 1개 · 큰 제목(중간 굵기) · 얇은 구분선 · 번호 라벨 · 이모지 없음
   한글 폰트는 국내 스마트팜 사이트(그린랩스, 엔씽)가 쓰는 Pretendard */
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable.min.css');
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {--ink:#161616; --sub:#5f625c; --mute:#8b8e86; --line:#dcdfd6; --bg:#f6f7f2; --paper:#ffffff;
       --green:#1f4d2b; --green-soft:#e6ede3; --mono:'IBM Plex Mono', ui-monospace, monospace;}
html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {
  font-family:'Pretendard Variable', Pretendard, -apple-system, sans-serif !important;}
/* 아이콘 폰트는 덮어쓰지 않음 (채팅 아바타·화살표 아이콘이 글자로 보이는 문제 방지) */
[data-testid="stIconMaterial"], [class*="material-symbols"] {font-family:'Material Symbols Rounded' !important;}
.block-container {padding-top:0.5rem; max-width:1200px; word-break:keep-all;}
header[data-testid="stHeader"] {background:transparent; height:0;}
html {scroll-behavior:smooth;}
a {text-decoration:none !important;}

/* 번호 라벨 (예: 01 — SERVICE) */
.label {font-family:var(--mono); font-size:12px; letter-spacing:2px; color:var(--mute); text-transform:uppercase;
        display:flex; align-items:center; gap:14px; margin-bottom:22px;}
.label .no {color:var(--green); font-weight:500;}
.label .dash {width:40px; height:1px; background:var(--line);}

/* ① 내비게이션 */
.nav {display:flex; align-items:center; justify-content:space-between; height:72px; border-bottom:1px solid var(--line);}
.wordmark {font-size:22px; font-weight:800; letter-spacing:-0.5px; color:var(--ink);}
.wordmark span {color:var(--green);}
.nav-links {display:flex; align-items:center; gap:34px;}
.nav-links a {color:#3a3c37 !important; font-size:14.5px; font-weight:500;}
.nav-links a:hover {color:var(--green) !important;}
.nav-links a.nav-cta {background:var(--ink); color:#fff !important; padding:12px 22px; font-weight:600; font-size:14px;}

/* ② 히어로: 왼쪽 큰 제목 / 오른쪽 설명+버튼 (N.THING 방식) */
.hero {display:grid; grid-template-columns:1.25fr 1fr; gap:56px; align-items:end; padding:88px 0 48px;}
.hero-title {font-size:68px !important; line-height:1.12 !important; font-weight:600 !important; color:var(--ink);
             letter-spacing:-2.5px; margin:0 !important; padding:0 !important;}
.hero-text {font-size:16.5px; line-height:1.85; color:var(--sub); margin:0 0 28px;}
.btns {display:flex; gap:10px;}
.btn-dark {background:var(--ink); color:#fff !important; padding:15px 26px; font-weight:600; font-size:14.5px;}
.btn-line {border:1px solid #b9bcb3; color:var(--ink) !important; padding:14px 25px; font-weight:600; font-size:14.5px;}
.hero-caption {font-family:var(--mono); font-size:11.5px; letter-spacing:1.5px; color:var(--mute); margin-top:10px;}

/* 숫자 줄 (얇은 세로선으로 구분) */
.stats {display:grid; grid-template-columns:repeat(4,1fr); border-top:1px solid var(--line); border-bottom:1px solid var(--line);
        margin:56px 0 0;}
.stat {padding:30px 28px; border-left:1px solid var(--line);}
.stat:first-child {border-left:none; padding-left:0;}
.stat-num {font-size:44px; font-weight:600; letter-spacing:-1.5px; color:var(--ink); line-height:1;}
.stat-num small {font-size:18px; font-weight:500; margin-left:4px; color:var(--sub);}
.stat-label {font-size:13.5px; color:var(--sub); margin-top:12px;}

/* 섹션 공통 */
.section {padding:110px 0 0;}
.sec-head {display:grid; grid-template-columns:1.25fr 1fr; gap:56px; align-items:end; margin-bottom:48px;}
.sec-title {font-size:42px !important; line-height:1.2 !important; font-weight:600 !important; color:var(--ink);
            letter-spacing:-1.5px; margin:0 !important; padding:0 !important;}
.sec-text {color:var(--sub); font-size:15.5px; line-height:1.85; margin:0;}
.sec-text b {color:var(--ink); font-weight:600;}

/* 서비스 3칸 (위쪽 선 + 번호, 카드 상자 없음) */
.cols3 {display:grid; grid-template-columns:repeat(3,1fr); border-top:1px solid var(--ink);}
.col {padding:28px 30px 8px 0;}
.col + .col {padding-left:30px; border-left:1px solid var(--line);}
.col .num {font-family:var(--mono); font-size:12px; color:var(--mute); margin-bottom:40px;}
.col h3 {font-size:22px !important; font-weight:600 !important; color:var(--ink); letter-spacing:-0.5px;
         margin:0 0 12px !important; padding:0 !important;}
.col p {color:var(--sub); font-size:14.5px; line-height:1.8; margin:0;}
.col .more {display:inline-block; margin-top:22px; font-size:14px; font-weight:600; color:var(--ink) !important;
            border-bottom:1px solid var(--ink); padding-bottom:2px;}

/* 작동 방식: 진녹색 띠 (Priva·Ridder의 브랜드 색 면) */
.band {background:var(--green); color:#e9efe6; padding:80px 64px; margin-top:110px;}
.band .label {color:#a9bfa8;} .band .label .no {color:#fff;} .band .label .dash {background:#4d7356;}
.band .sec-title {color:#fff;}
.flow4 {display:grid; grid-template-columns:repeat(4,1fr); margin-top:44px; border-top:1px solid #4d7356;}
.flow {padding:26px 26px 0 0;}
.flow + .flow {padding-left:26px; border-left:1px solid #4d7356;}
.flow .num {font-family:var(--mono); font-size:12px; color:#a9bfa8; margin-bottom:28px;}
.flow h4 {font-size:19px !important; font-weight:600 !important; color:#fff; margin:0 0 10px !important; padding:0 !important;}
.flow p {font-size:14px; line-height:1.75; color:#c9d6c6; margin:0;}

/* 성능 표 */
table.perf {width:100%; border-collapse:collapse; border-top:1px solid var(--ink);}
.perf th {text-align:left; font-family:var(--mono); font-size:11.5px; letter-spacing:1px; color:var(--mute);
          font-weight:400; padding:16px 0; border-bottom:1px solid var(--line); text-transform:uppercase;}
.perf td {padding:22px 0; font-size:17px; color:var(--ink); border-bottom:1px solid var(--line);}
.perf tr.best td {font-weight:700;}
.perf td.model {font-size:18px; font-weight:600;}
.tag {font-size:11.5px; font-weight:600; color:var(--green); border:1px solid var(--green); padding:3px 8px; margin-left:10px;
      vertical-align:middle;}
.note {font-size:13px; color:var(--mute); margin-top:16px;}

/* 서비스 영역 머리 */
.app-head {padding-top:110px; margin-bottom:8px;}

/* 푸터 */
.footer {margin-top:120px; border-top:1px solid var(--ink); padding:48px 0 28px;}
.foot-grid {display:grid; grid-template-columns:1.5fr 1fr 1fr 1.3fr; gap:32px;}
.footer p {color:var(--sub); font-size:13.5px; line-height:1.8; margin:12px 0 0;}
.footer h5 {font-family:var(--mono); font-size:11.5px !important; letter-spacing:1.5px; color:var(--mute); font-weight:400 !important;
            margin:0 0 16px !important; padding:0 !important; text-transform:uppercase;}
.footer a, .footer span {display:block; color:#3a3c37 !important; font-size:14px; margin-bottom:9px;}
.foot-bottom {margin-top:48px; padding-top:20px; border-top:1px solid var(--line); color:var(--mute); font-size:12.5px;
              display:flex; justify-content:space-between; gap:20px;}

@media (max-width:900px) {
  .hero, .sec-head, .cols3, .flow4, .stats, .foot-grid {grid-template-columns:1fr;}
  .col + .col, .flow + .flow, .stat {border-left:none; padding-left:0;}
  .nav-links a:not(.nav-cta) {display:none;}
  .hero-title {font-size:44px !important;}
  .band {padding:56px 28px;}
}

/* ───────── 서비스(앱) 영역 위젯 ───────── */
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius:0 !important; border-color:var(--line) !important;
                                                 background:var(--paper);}
div[data-testid="stMetric"] {background:var(--paper); border:1px solid var(--line); border-radius:0; padding:18px 20px;}
div[data-testid="stMetricLabel"] p {color:var(--sub); font-size:13px;}
div[data-testid="stMetricValue"] {font-weight:600; letter-spacing:-1px;}
.stTabs [data-baseweb="tab-list"] {gap:30px; border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"] {padding:14px 0; height:auto; font-size:15px;}
.stTabs [data-baseweb="tab"] p {font-size:15.5px; font-weight:500;}
.stTabs [aria-selected="true"] p {color:var(--ink); font-weight:700;}
.stTabs [data-baseweb="tab-highlight"] {background:var(--ink); height:2px;}
.stTabs [data-baseweb="tab-border"] {display:none;}
.stButton button {border-radius:0; font-weight:600; padding:10px 18px;}
.stButton button[kind="primary"] {background:var(--ink); border-color:var(--ink); color:#fff;}
.stButton button[kind="primary"]:hover {background:var(--green); border-color:var(--green);}

/* 진행 단계 */
.step-wrap {display:flex; align-items:center; gap:12px; margin:22px 0 24px; font-family:var(--mono);}
.step {font-size:12px; color:var(--mute); white-space:nowrap; letter-spacing:.5px;}
.step.on {color:var(--ink); font-weight:500;}
.bar {height:1px; flex:1; max-width:120px; background:var(--line);}
.bar.on {background:var(--ink);}

/* Streamlit 제목 옆 링크 아이콘 숨김, 표 세로줄 제거, 푸터 로고 줄바꿈 방지 */
[data-testid="stHeaderActionElements"] {display:none !important;}
table.perf, .perf th, .perf td {border-left:none !important; border-right:none !important; border-top:none;}
table.perf {border:none !important; border-top:1px solid var(--ink) !important;}
.footer .wordmark span {display:inline; color:var(--green) !important; font-size:inherit; margin:0;}
.stTabs [data-baseweb="tab-list"] {gap:32px !important;}

/* AI 상담 탭: 오른쪽 안내 패널 · 도구 표시 · 추천 질문 버튼 */
.side {padding-top:4px;}
.side-label {font-family:var(--mono); font-size:11px; letter-spacing:1.5px; color:var(--mute); text-transform:uppercase; margin-bottom:8px;}
.side-name {font-size:20px; font-weight:700; letter-spacing:-0.4px;}
.side-status {font-size:13px; color:var(--sub); margin-top:4px; display:flex; align-items:center; gap:7px;}
.dot {width:7px; height:7px; border-radius:50%; background:#b9bcb3; display:inline-block;}
.dot.on {background:#2f8a4a;}
.cap {display:flex; justify-content:space-between; gap:10px; padding:9px 0; border-bottom:1px solid var(--line); font-size:13.5px;}
.cap b {font-weight:600;} .cap span {color:var(--mute); font-size:12.5px;}
.cap.off b, .cap.off span {color:#b0b3aa;}
[class*="st-key-ex_"] button {justify-content:flex-start; text-align:left; min-height:0; padding:10px 14px;
                              background:var(--paper); border-color:var(--line);}
[class*="st-key-ex_"] button p {white-space:normal; text-align:left; font-weight:500; font-size:13.5px; line-height:1.5;}
[class*="st-key-ex_"] button:hover {border-color:var(--ink); color:var(--ink);}
.tool-line {font-family:var(--mono); font-size:11.5px; color:var(--green); margin:6px 0 2px; letter-spacing:.3px;}
div[data-testid="stChatMessage"] {background:transparent; padding:10px 4px;}
div[data-testid="stChatInput"] textarea {font-size:14.5px;}

.persona {border-left:3px solid; padding:18px 22px; margin:6px 0 18px; background:var(--paper);}
.desc {color:var(--sub); font-size:13.5px; margin-top:-8px;}
</style>
""", unsafe_allow_html=True)

# Plotly 차트: 밝은 배경용 템플릿 + 투명 배경 + Pretendard (모든 차트에 한 번에 적용)
import plotly.io as pio
pio.templates['farmaco'] = go.layout.Template(pio.templates['plotly_white'])
pio.templates['farmaco'].layout.update(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                                       polar_bgcolor='rgba(0,0,0,0)',
                                       font=dict(family='Pretendard Variable, Pretendard, sans-serif', color='#3a3c37'))
pio.templates.default = 'farmaco'

SKY_SOLAR = {'맑음': 600, '구름많음': 300, '흐림·비': 150}
COLORS = {'정상': '#1f4d2b', '주의(저온)': '#3b6ea5', '위험(저온)': '#1d4e89',
          '주의(고온)': '#c26a1b', '위험(고온)': '#b23a2b'}


def step_bar(step):
    names = ['1. 온실 정보 입력', '2. AI 정밀 분석', '3. 맞춤형 리포트 확인']
    html = '<div class="step-wrap">'
    for i, n in enumerate(names, start=1):
        on = 'on' if step >= i else ''
        html += f'<span class="step {on}">{n}</span>'
        if i < 3:
            html += f'<span class="bar {"on" if step > i else ""}"></span>'
    st.markdown(html + '</div>', unsafe_allow_html=True)


def desc(text):
    st.markdown(f'<div class="desc">{text}</div>', unsafe_allow_html=True)


@st.cache_data
def load_samples():
    return pd.read_csv('data/sample_series.csv', encoding='utf-8-sig')


# ─────────────────────────────────────────
# 리포트 계산: 새벽(최저기온, 일사 0) / 한낮(최고기온, 하늘상태 일사)
# ─────────────────────────────────────────
def build_report(crop, t_min, t_max, solar_day, wind, humidity=None, co2=None):
    night = predict_inside_temp(crop, t_min, 0, wind)
    day = predict_inside_temp(crop, t_max, solar_day, wind)
    if 'error' in night or 'error' in day:  # AI가 찾은 예보 숫자가 허용 범위 밖이면 차트를 만들지 않음
        return None
    anomaly = None
    if humidity is not None and co2 is not None:
        anomaly = detect_anomaly(crop, night['predicted_inside_temp'], humidity, co2)
    return {'crop': crop, 'night': night, 'day': day, 'anomaly': anomaly,
            'inputs': {'최저기온': t_min, '최고기온': t_max, '한낮 일사량': solar_day, '풍속': wind}}


def make_persona(report):
    n, d = report['night']['level'], report['day']['level']
    if '저온' in n and '고온' in d:
        return '일교차 롤러코스터형', '#6b3fa0', '새벽엔 너무 춥고 한낮엔 너무 더워요. 보온과 환기를 시간대별로 나눠 관리해야 해요.'
    if n == '위험(저온)':
        return '한파 경계형', '#1d4e89', '새벽 내부 온도가 실제 농가 밤 기록 하위 5%보다 낮아질 수 있어요. 보온 커튼과 난방기를 미리 점검하세요.'
    if n == '주의(저온)':
        return '야간 보온 관리형', '#3b6ea5', '새벽에 평소보다 쌀쌀해져요. 해 지기 전 보온 커튼을 닫아 두는 게 좋아요.'
    if '고온' in d:
        return '한낮 과열 주의형', '#b23a2b', '한낮 내부 온도가 평소보다 높아져요. 오전 중 천창·측창 환기와 차광을 준비하세요.'
    return '안정 운영형', '#1f4d2b', '내일은 실제 스마트팜 농가들의 평소 범위 안에서 운영될 것으로 보여요.'


def render_report(report):
    crop, night, day = report['crop'], report['night'], report['day']
    stats = META['crop_stats'][crop]
    inside = stats['온도_내부']                          # 낮 비교 기준: 실제 농가 전체 기록
    inside_n = stats.get('온도_내부_밤', inside)          # 새벽 비교 기준: 실제 농가 밤(일사량 0) 기록

    st.success('분석이 완료되었습니다! 아래 리포트를 확인해 주세요.')
    if night.get('caution'):
        st.warning(night['caution'])

    c1, c2, c3 = st.columns(3)
    c1.metric('새벽 예측 내부 온도', f"{night['predicted_inside_temp']}℃",
              f"{night['predicted_inside_temp'] - inside_n['p50']:+.1f}℃ (농가 평소 밤 대비)")
    c2.metric('한낮 예측 내부 온도', f"{day['predicted_inside_temp']}℃",
              f"{day['predicted_inside_temp'] - inside['p50']:+.1f}℃ (농가 평소 대비)")
    c3.metric('모델 신뢰도', f"±{META['metrics']['mae']}℃",
              f"처음 보는 농가 기준 R² {META['metrics']['r2']}", delta_color='off')

    # 나의 온실 페르소나 (예시 팀의 'AI 건강 페르소나' 구조)
    title, color, text = make_persona(report)
    st.markdown('#### 나의 AI 온실 페르소나')
    st.markdown(f'<div class="persona" style="border-color:{color}; background:{color}12;">'
                f'<b style="color:{color}; font-size:20px;">{title}</b><br>{text}</div>',
                unsafe_allow_html=True)

    # ── 1행: 게이지 / 불릿
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('##### 1. 새벽 최저 내부 온도 위험도')
        desc(f'{crop} 실제 스마트팜 {stats["farms"]}곳의 밤(해가 없는 시간) 내부 온도 분포와 비교합니다. 초록 구간이 평소 범위예요.')
        fig = go.Figure(go.Indicator(
            mode='gauge+number+delta', value=night['predicted_inside_temp'],
            number={'suffix': '℃'}, delta={'reference': inside_n['p50'], 'suffix': '℃'},
            gauge={'axis': {'range': [0, 40]},
                   'bar': {'color': COLORS[night['level']]},
                   'steps': [{'range': [0, inside_n['p5']], 'color': 'rgba(59,130,246,0.45)'},
                             {'range': [inside_n['p5'], inside_n['p25']], 'color': 'rgba(59,130,246,0.2)'},
                             {'range': [inside_n['p25'], inside_n['p75']], 'color': 'rgba(34,197,94,0.35)'},
                             {'range': [inside_n['p75'], inside_n['p95']], 'color': 'rgba(249,115,22,0.3)'},
                             {'range': [inside_n['p95'], 40], 'color': 'rgba(239,68,68,0.35)'}]}))
        fig.update_layout(height=280, margin=dict(t=20, b=10, l=30, r=30))
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.markdown('##### 2. 시간대별 예측 온도 vs 평소 범위')
        desc('막대가 예측값, 세로선이 평소 중앙값이에요. 새벽은 농가의 밤 기록, 한낮은 전체 기록과 비교합니다.')
        for label, r, ref in [('새벽', night, inside_n), ('한낮', day, inside)]:
            fig = go.Figure(go.Indicator(
                mode='number+gauge', value=r['predicted_inside_temp'], number={'suffix': '℃'},
                title={'text': label, 'font': {'size': 13}},
                gauge={'shape': 'bullet', 'axis': {'range': [0, 45]},
                       'threshold': {'line': {'color': 'red', 'width': 3}, 'value': ref['p50']},
                       'bar': {'color': '#161616', 'thickness': 0.35},
                       'steps': [{'range': [0, ref['p25']], 'color': 'rgba(59,130,246,0.45)'},
                                 {'range': [ref['p25'], ref['p75']], 'color': 'rgba(34,197,94,0.35)'},
                                 {'range': [ref['p75'], 45], 'color': 'rgba(239,68,68,0.35)'}]}))
            fig.update_layout(height=110, margin=dict(t=10, b=10, l=80, r=30))
            st.plotly_chart(fig, width='stretch')

    # ── 2행: 요인 기여도 / 워터폴
    col3, col4 = st.columns(2)
    with col3:
        st.markdown('##### 3. 내부 온도 결정 요인 (모델 전체)')
        desc('RandomForest가 내부 온도를 예측할 때 어떤 요인을 중요하게 봤는지 보여줍니다.')
        imp = {}
        for k, v in META['feature_importance'].items():
            name = '작물 특성' if k.startswith('품목_') else {'외부온도': '외부 온도', '일사량_외부': '일사량', '풍속_외부': '풍속'}[k]
            imp[name] = imp.get(name, 0) + v
        imp = dict(sorted(imp.items(), key=lambda x: x[1]))
        fig = go.Figure(go.Bar(x=[v * 100 for v in imp.values()], y=list(imp.keys()), orientation='h',
                               marker_color='#1f4d2b', text=[f'{v*100:.1f}%' for v in imp.values()],
                               textposition='outside'))
        fig.update_layout(height=280, xaxis_title='기여 비율(%)', xaxis_range=[0, 100], margin=dict(t=10, b=10))
        st.plotly_chart(fig, width='stretch')

    with col4:
        st.markdown('##### 4. 새벽 예측 온도는 어떻게 나왔나')
        desc('평소 평균에서 시작해 요인별로 온도를 얼마나 올리고 내렸는지 분해했어요.')
        contrib = night['contributions']
        fig = go.Figure(go.Waterfall(
            measure=['absolute'] + ['relative'] * len(contrib) + ['total'],
            x=['평소 평균'] + list(contrib.keys()) + ['예측'],
            y=[night['baseline']] + list(contrib.values()) + [0],
            text=[f"{night['baseline']}℃"] + [f'{v:+.1f}' for v in contrib.values()] + [f"{night['predicted_inside_temp']}℃"],
            textposition='outside',
            increasing={'marker': {'color': '#c26a1b'}}, decreasing={'marker': {'color': '#3b6ea5'}},
            totals={'marker': {'color': '#1f4d2b'}}))
        fig.update_layout(height=280, yaxis_title='℃', margin=dict(t=10, b=10))
        st.plotly_chart(fig, width='stretch')

    # ── 3행: 레이더 / 분포
    col5, col6 = st.columns(2)
    with col5:
        st.markdown('##### 5. 내일 날씨 vs 실제 농가 평소 조건')
        desc('실제 농가 기록의 하위 5%~상위 5%를 0~100으로 맞춰 비교했어요.')

        def norm(col, val):
            s = stats[col]
            return max(0, min(100, (val - s['p5']) / (s['p95'] - s['p5'] + 1e-9) * 100))

        cats = ['최저기온', '최고기온', '한낮 일사량', '풍속']
        mine = [norm('외부온도', report['inputs']['최저기온']), norm('외부온도', report['inputs']['최고기온']),
                norm('일사량_외부', report['inputs']['한낮 일사량']), norm('풍속_외부', report['inputs']['풍속'])]
        avg = [norm('외부온도', stats['외부온도']['p25']), norm('외부온도', stats['외부온도']['p75']),
               norm('일사량_외부', stats['일사량_외부']['p95']), norm('풍속_외부', stats['풍속_외부']['p50'])]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=avg + avg[:1], theta=cats + cats[:1], fill='toself', name='실제 농가 평소', line_color='#8b8e86', fillcolor='rgba(139,142,134,0.25)'))
        fig.add_trace(go.Scatterpolar(r=mine + mine[:1], theta=cats + cats[:1], fill='toself', name='내일 우리 온실', line_color='#1f4d2b', fillcolor='rgba(31,77,43,0.25)'))
        fig.update_layout(height=300, polar={'radialaxis': {'range': [0, 100]}}, margin=dict(t=20, b=20))
        st.plotly_chart(fig, width='stretch')

    with col6:
        st.markdown(f'##### 6. {crop} 농가 내부 온도 분포 속 내 위치')
        desc('실제 농가 기록 전체의 내부 온도 분포입니다. 빨간 선이 내일 예측값이에요.')
        h = stats['inside_hist']
        centers = [(a + b) / 2 for a, b in zip(h['edges'][:-1], h['edges'][1:])]
        fig = go.Figure(go.Bar(x=centers, y=h['counts'], marker_color='#c9cec2', name='실제 농가 기록'))
        fig.add_vline(x=night['predicted_inside_temp'], line_color='#1d4e89', line_width=3, annotation_text='새벽 예측')
        fig.add_vline(x=day['predicted_inside_temp'], line_color='#b23a2b', line_width=3, annotation_text='한낮 예측')
        fig.update_layout(height=300, xaxis_title='내부 온도(℃)', yaxis_title='기록 수', margin=dict(t=20, b=10))
        st.plotly_chart(fig, width='stretch')

    # 이상 탐지 결과
    if report.get('anomaly'):
        a = report['anomaly']
        st.markdown('##### 7. 현재 습도·CO2 기준 이상 환경 진단 (IsolationForest)')
        if a['is_anomaly'] or a['out_of_range']:
            st.warning('' + (' / '.join(a['out_of_range']) if a['out_of_range'] else '평소 패턴과 다른 조합이에요.'))
        else:
            st.info('평소 실제 농가 패턴 범위 안이에요.')

    st.caption(f"{night['model_note']}. 난방기·보온 설정에 따라 실제 값은 달라질 수 있어요. "
               '데이터 출처: 경기도 스마트팜 농가 수집 데이터(공공데이터포털)')


# ═════════════════════════════════════════
# 화면 시작
# ═════════════════════════════════════════
def html(*lines):
    """HTML 조각 출력. 줄 앞 공백이 4칸 이상이면 마크다운 코드블록이 되므로 공백 없이 이어 붙인다."""
    st.markdown(''.join(lines), unsafe_allow_html=True)


M = META['metrics']
compare = None
if os.path.exists('model/compare_results.json'):  # compare_models.py 실행 결과 (처음 보는 농가 기준)
    with open('model/compare_results.json', encoding='utf-8') as f:
        compare = json.load(f)

def label(no, text):
    """번호 라벨: 01 ── SERVICE (실제 기업 사이트의 섹션 표기 방식)"""
    dash = '<span class="dash"></span>' if no else ''
    return f'<div class="label"><span class="no">{no}</span>{dash}{text}</div>'


# ── ① 상단 내비게이션: 워드마크 / 메뉴 / 검정 CTA 버튼
html('<div class="nav"><div class="wordmark">Farm<span>\'</span>ACO</div>',
     '<div class="nav-links"><a href="#service">서비스</a><a href="#how">작동 방식</a>',
     '<a href="#tech">성능 검증</a><a href="#app" class="nav-cta">예측 시작하기</a></div></div>')

# ── ② 히어로: 왼쪽 큰 제목 / 오른쪽 설명 + 버튼
html('<div class="hero"><div>', label('', 'Greenhouse Climate Forecast · Gyeonggi'),
     '<h1 class="hero-title">내일 날씨로<br>온실 안을<br>미리 봅니다</h1></div>',
     '<div><p class="hero-text">한파 예보가 나와도 온실 안이 몇 도까지 떨어질지는 알기 어렵습니다. ',
     f'Farm\'ACO는 경기도 스마트팜 {M["total_farms"]}곳의 실측 센서 기록으로 학습한 모델로 ',
     '내일 새벽과 한낮의 온실 내부 온도를 예측하고, 평소와 다른 환경을 찾아 보온·난방을 미리 준비하도록 돕습니다.</p>',
     '<div class="btns"><a href="#app" class="btn-dark">예측 시작하기</a>',
     '<a href="#how" class="btn-line">작동 방식 보기</a></div></div></div>')

# 히어로 이미지 대신 실제 농가 7일 실측 그래프 (스톡 사진이 아닌 우리 데이터)
_hero = load_samples()
_hero = _hero[_hero['품목'] == '오이'].reset_index(drop=True)
_fig = go.Figure()
_fig.add_trace(go.Scatter(x=_hero['시간'], y=_hero['외부온도'], name='외부 온도', line=dict(color='#a7aba0', width=1.5),
                          fill='tozeroy', fillcolor='rgba(167,171,160,0.12)'))
_fig.add_trace(go.Scatter(x=_hero['시간'], y=_hero['온도_내부'], name='온실 내부 온도', line=dict(color='#1f4d2b', width=2.5)))
_fig.update_layout(height=340, margin=dict(t=10, b=30, l=40, r=10), showlegend=True,
                   legend=dict(orientation='h', x=0, y=1.08, font=dict(size=12)),
                   xaxis=dict(title=None, showgrid=False, ticksuffix='h', linecolor='#161616'),
                   yaxis=dict(title=None, ticksuffix='℃', gridcolor='#e4e6de', zeroline=False))
st.plotly_chart(_fig, width='stretch', config={'displayModeBar': False})
html(f'<div class="hero-caption">실측 데이터 · {_hero["농가"].iloc[0]} 농가 · {len(_hero)}시간 · 1시간 간격 기록</div>')

# 숫자 줄
html('<div class="stats">',
     f'<div class="stat"><div class="stat-num">{M["total_farms"]}<small>곳</small></div><div class="stat-label">학습한 실제 스마트팜 농가</div></div>',
     f'<div class="stat"><div class="stat-num">{M["train_rows"] / 10000:.1f}<small>만 건</small></div><div class="stat-label">시간별 센서 기록</div></div>',
     f'<div class="stat"><div class="stat-num">±{M["mae"]}<small>℃</small></div><div class="stat-label">처음 보는 농가 기준 평균 오차</div></div>',
     f'<div class="stat"><div class="stat-num">{len(CROPS)}<small>종</small></div><div class="stat-label">{" · ".join(CROPS)}</div></div>',
     '</div>')

# ── ③ 서비스: 위쪽 검정 선 + 3칸 (상자 없음)
html('<div id="service" class="section"><div class="sec-head"><div>', label('01', 'Service'),
     '<h2 class="sec-title">농가가 매일 확인할<br>세 가지 화면</h2></div>',
     '<p class="sec-text">예보를 보고 판단하는 데 필요한 것만 남겼습니다. 예측, 실제 기록, 그리고 물어볼 수 있는 상담 창구입니다.</p></div>',
     '<div class="cols3">',
     '<div class="col"><div class="num">01</div><h3>내일 온실 예보</h3>',
     '<p>최저·최고기온과 하늘 상태를 넣으면 새벽과 한낮의 내부 온도, 위험 등급, 해야 할 일을 알려 드립니다.</p>',
     '<a href="#app" class="more">예보 보기 →</a></div>',
     '<div class="col"><div class="num">02</div><h3>실측 모니터링</h3>',
     '<p>실제 농가의 7일 센서 기록을 시간 순서로 재생하고, 평소 패턴에서 벗어난 시점을 표시합니다.</p>',
     '<a href="#app" class="more">기록 보기 →</a></div>',
     '<div class="col"><div class="num">03</div><h3>AI 상담</h3>',
     '<p>질문하면 AI가 예측 도구, 날씨 검색, 재배 매뉴얼 중 필요한 것을 골라 근거와 함께 답합니다.</p>',
     '<a href="#app" class="more">상담하기 →</a></div>',
     '</div></div>')

# ── ④ 작동 방식: 진녹색 띠
html('<div id="how" class="band">', label('02', 'How it works'),
     '<h2 class="sec-title">공공 실측 데이터에서<br>내일의 리포트까지</h2><div class="flow4">',
     '<div class="flow"><div class="num">STEP 01</div><h4>실측 데이터</h4>',
     '<p>경기도 스마트팜 농가 수집 데이터(공공데이터포털)를 정제해 외부 날씨와 온실 내부 온도의 관계를 학습합니다.</p></div>',
     '<div class="flow"><div class="num">STEP 02</div><h4>예측 모델</h4>',
     '<p>선형회귀·KNN·랜덤포레스트를 같은 조건으로 비교해 가장 정확한 모델을 쓰고, IsolationForest로 이상 환경을 찾습니다.</p></div>',
     '<div class="flow"><div class="num">STEP 03</div><h4>AI 에이전트</h4>',
     '<p>OpenAI Function Calling으로 예측 모델을 도구처럼 호출하고, 웹 검색과 재배 매뉴얼 검색을 함께 씁니다.</p></div>',
     '<div class="flow"><div class="num">STEP 04</div><h4>맞춤 리포트</h4>',
     '<p>예측 온도, 위험 등급, 온실 유형, 대응 방법을 한 장의 리포트로 정리합니다.</p></div>',
     '</div></div>')

# ── ⑤ 성능 검증: 선만 있는 표 (실제 실행 결과만 표시)
rows = ''
if compare:
    for name, r in compare['results'].items():
        best = name == compare['best_model']
        rows += (f'<tr class="{"best" if best else ""}"><td class="model">{name}{"<span class=tag>현재 사용</span>" if best else ""}</td>'
                 f'<td>{r["farm_split"]["r2"]:.3f}</td><td>{r["farm_split"]["mae"]:.2f}℃</td>'
                 f'<td>{r["farm_cv5_r2_mean"]:.3f} ± {r["farm_cv5_r2_std"]:.3f}</td></tr>')
html('<div id="tech" class="section"><div class="sec-head"><div>', label('03', 'Validation'),
     '<h2 class="sec-title">처음 보는 농가로<br>검증한 성능</h2></div>',
     '<p class="sec-text">시간 순서로 이어진 기록을 무작위로 나누면 바로 옆 시간이 정답을 알려 주는 셈이라 성능이 부풀려집니다. ',
     '그래서 <b>학습에 쓰지 않은 농가</b>로만 평가했습니다.</p></div>',
     '<table class="perf"><thead><tr><th>Model</th><th>R² · 처음 보는 농가</th><th>평균 오차</th><th>농가 5겹 교차검증 R²</th></tr></thead>',
     f'<tbody>{rows}</tbody></table>',
     f'<div class="note">학습 {compare["farms"] - compare["test_farms"] if compare else ""}개 농가 / 평가 {compare["test_farms"] if compare else ""}개 농가 · compare_models.py 실행 결과</div></div>')

if not HAS_KEY:
    st.warning('.env 에 OPENAI_API_KEY 가 없어서 AI 기능(자동 예보, 상담)은 꺼져 있어요.')

# ── ⑥ 실제 서비스 영역
html('<div id="app" class="app-head"><div class="sec-head"><div>', label('04', 'Try it'),
     '<h2 class="sec-title">우리 온실의 내일을<br>확인해 보세요</h2></div>',
     '<p class="sec-text">직접 입력하거나, 지역만 알려 주면 AI가 예보를 찾아 분석합니다.</p></div></div>')

if 'step' not in st.session_state:
    st.session_state.step = 1
    st.session_state.report = None
    st.session_state.mode = None

tab1, tab2, tab3 = st.tabs(['내일 온실 예보', '실제 농가 모니터링', 'AI 상담'])

# ─────────────────────────────────────────
# 탭1: 내일 온실 예보
# ─────────────────────────────────────────
with tab1:
    step_bar(st.session_state.step)

    if st.session_state.step == 1:
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown('### 직접 입력')
                desc('일기예보를 보고 내일 날씨를 직접 입력합니다.')
                crop = st.selectbox('작물', CROPS, key='m_crop')
                t_min, t_max = st.slider('내일 기온 범위(℃)', -20, 40, (-3, 8))
                sky = st.radio('한낮 하늘 상태', list(SKY_SOLAR), horizontal=True)
                solar = st.slider('한낮 일사량(W/㎡)', 0, 1000, SKY_SOLAR[sky],
                                  help='하늘 상태를 고르면 기본값이 정해져요. 직접 조정해도 됩니다.')
                wind = st.slider('풍속(m/s)', 0.0, 10.0, 1.0, 0.5)
                use_env = st.checkbox('현재 온실 습도·CO2도 진단하기')
                hum = co2 = None
                if use_env:
                    hum = st.slider('현재 내부 습도(%)', 0, 100, 80)
                    co2 = st.slider('현재 내부 CO2(ppm)', 200, 1500, 500)
                if st.button('분석하기', type='primary', width='stretch', key='manual_go'):
                    st.session_state.step = 2
                    st.session_state.mode = 'manual'
                    st.session_state.params = dict(crop=crop, t_min=t_min, t_max=t_max, solar_day=solar,
                                                   wind=wind, humidity=hum, co2=co2)
                    st.rerun()
        with right:
            with st.container(border=True):
                st.markdown('### AI 자동 예보')
                desc('지역만 입력하면 AI가 웹에서 내일 예보를 찾아 자동으로 분석합니다.')
                region = st.text_input('지역', '평택')
                crop_ai = st.selectbox('작물', CROPS, key='a_crop')
                if st.button('AI에게 맡기기', type='primary', width='stretch',
                             disabled=not HAS_KEY, key='ai_go'):
                    st.session_state.step = 2
                    st.session_state.mode = 'ai'
                    st.session_state.params = dict(region=region, crop=crop_ai)
                    st.rerun()

    elif st.session_state.step == 2:
        p = st.session_state.params
        with st.spinner('AI가 온실 환경을 정밀 분석하고 있어요...'):
            if st.session_state.mode == 'manual':
                st.session_state.report = build_report(**p)
                st.session_state.agent_out = None
            else:
                from agent import run_agent
                try:
                    out = run_agent(f"{p['region']}에서 {p['crop']}를 키우고 있어. 내일 날씨 예보를 찾아서 "
                                    f"새벽과 한낮의 온실 내부 온도를 예측하고 관리 방법을 알려줘.")
                except Exception as e:  # API 키 오류, 네트워크 오류 등
                    st.error(f'AI 호출 중 오류가 발생했어요: {e}')
                    st.session_state.step = 1
                    st.stop()
                preds = [log for log in out['tool_logs'] if log['name'] == 'predict_inside_temp']
                if len(preds) >= 2:
                    preds.sort(key=lambda l: l['args']['solar_radiation'])
                    n_args, d_args = preds[0]['args'], preds[-1]['args']
                    st.session_state.report = build_report(p['crop'], n_args['outside_temp'], d_args['outside_temp'],
                                                           d_args['solar_radiation'], d_args['wind_speed'])
                else:
                    st.session_state.report = None
                st.session_state.agent_out = out
        st.session_state.step = 3
        st.rerun()

    else:
        if st.button('← 다시 입력하기'):
            st.session_state.step = 1
            st.rerun()
        out = st.session_state.get('agent_out')
        if out:
            with st.container(border=True):
                st.markdown('### AI 예보관 코멘트')
                st.markdown(out['text'])
                if out['sources']:
                    st.caption('출처: ' + ' · '.join(f"[{s['title'] or s['url']}]({s['url']})" if s['url'] else s['title']
                                                     for s in out['sources']))
                with st.expander('AI가 호출한 도구 보기 (Function Calling 로그)'):
                    for log in out['tool_logs']:
                        st.code(f"{log['name']}({json.dumps(log['args'], ensure_ascii=False)})", language='python')
        if st.session_state.report:
            render_report(st.session_state.report)
        elif out:
            st.info('AI가 예측 도구를 두 번 호출하지 않았거나 예보 숫자가 허용 범위 밖이라 차트는 생략했어요. '
                    '위 코멘트를 참고해 주세요.')

# ─────────────────────────────────────────
# 탭2: 실제 농가 모니터링 (공개 실측 기록을 1시간씩 재생)
# ─────────────────────────────────────────
with tab2:
    st.markdown('### 실제 스마트팜 농가 7일 기록 재생')
    desc('경기도 실제 스마트팜 농가의 센서 기록(1시간 간격)을 순서대로 재생합니다. 빨간 점은 AI가 탐지한 이상 환경이에요.')
    samples = load_samples()
    # 조작부를 한 줄 카드로 묶음: 작물 | 재생 속도 | 재생 버튼
    with st.container(border=True):
        c_crop, c_speed, c_play = st.columns([2, 2, 1], vertical_alignment='bottom')
        crop_m = c_crop.selectbox('작물', CROPS, key='mon_crop')
        speed = c_speed.select_slider('재생 속도', ['느리게', '보통', '빠르게'], value='보통')
        play = c_play.button('▶ 재생', type='primary', width='stretch', key='play')
        s = samples[samples['품목'] == crop_m].reset_index(drop=True)
        hour = st.slider('시간(h)', 0, len(s) - 1, len(s) - 1, key='hour')
        st.caption(f"농가: {s['농가'].iloc[0]} (공공데이터 익명 ID)")
    delay = {'느리게': 0.3, '보통': 0.1, '빠르게': 0.02}[speed]

    metric_box, chart_box = st.empty(), st.empty()

    def draw(h):
        cur = s.iloc[h]
        with metric_box.container():
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('내부 온도', f"{cur['온도_내부']:.1f}℃")
            m2.metric('내부 습도', f"{cur['상대습도_내부']:.0f}%")
            m3.metric('CO2', f"{cur['잔존CO2']:.0f}ppm")
            m4.metric('상태', '이상' if cur['이상'] else '정상')
        view = s.iloc[:h + 1]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view['시간'], y=view['온도_내부'], name='내부 온도(℃)', line=dict(color='#1f4d2b')))
        fig.add_trace(go.Scatter(x=view['시간'], y=view['외부온도'], name='외부 온도(℃)', line=dict(color='#8b8e86', dash='dot')))
        fig.add_trace(go.Scatter(x=view['시간'], y=view['상대습도_내부'], name='습도(%)', yaxis='y2', line=dict(color='#3b6ea5')))
        bad = view[view['이상']]
        fig.add_trace(go.Scatter(x=bad['시간'], y=bad['온도_내부'], mode='markers', name='이상 탐지',
                                 marker=dict(color='red', size=10, symbol='x')))
        fig.update_layout(height=380, xaxis=dict(title='경과 시간(h)', range=[0, len(s)]),
                          yaxis=dict(title='온도(℃)'), yaxis2=dict(title='습도(%)', overlaying='y', side='right', range=[0, 100]),
                          legend=dict(orientation='h', y=1.12), margin=dict(t=30, b=10))
        chart_box.plotly_chart(fig, width='stretch')

    if play:
        for h in range(0, len(s), 2):
            draw(h)
            time.sleep(delay)
    else:
        draw(hour)

# ─────────────────────────────────────────
# 탭3: AI 상담 챗봇
# ─────────────────────────────────────────
with tab3:
    # 실제 서비스 상담창 구성: 왼쪽 대화창 / 오른쪽 안내·추천 질문 패널
    if 'messages' not in st.session_state:
        st.session_state.messages = []
        st.session_state.prev_id = None

    TOOL_NAMES = {'predict_inside_temp': '온도 예측 모델', 'detect_anomaly': '이상 환경 진단'}
    EXAMPLES = ['평택 방울토마토인데 내일 한파 오면 온실 몇 도까지 떨어져?',
                '오이 온실인데 지금 습도 95%, CO2 900ppm이면 괜찮아?',
                '완숙토마토 겨울철 야간 적정 온도랑 보온 방법 알려줘']
    AVATAR = {'assistant': ':material/eco:', 'user': ':material/person:'}

    def show_tools(m):
        """답변 아래에 GPT가 스스로 고른 도구를 표시 (Function Calling 시연용)"""
        logs = m.get('tool_logs') or []
        if logs:
            names = {}
            for log in logs:
                n = TOOL_NAMES.get(log['name'], log['name'])
                names[n] = names.get(n, 0) + 1
            st.markdown('<div class="tool-line">사용한 도구 · ' +
                        ' · '.join(f'{n} {c}회' for n, c in names.items()) + '</div>', unsafe_allow_html=True)
            with st.expander('도구 호출 상세'):
                for log in logs:
                    st.json({'도구': log['name'], '입력': log['args'], '결과': log['result']}, expanded=False)
        if m.get('sources'):
            st.caption('출처: ' + ' · '.join(f"[{s['title'] or s['url']}]({s['url']})" if s['url'] else s['title']
                                             for s in m['sources']))

    chat_col, side_col = st.columns([2.3, 1], gap='large')

    with side_col:
        status = ('<span class="dot on"></span>상담 가능' if HAS_KEY
                  else '<span class="dot"></span>API 키 없음 · 상담 꺼짐')
        html('<div class="side">',
             '<div class="side-label">Assistant</div>',
             '<div class="side-name">Farm&#39;ACO AI 코치</div>',
             f'<div class="side-status">{status}</div>',
             '<div class="side-label" style="margin-top:22px">이렇게 답합니다</div>',
             '<div class="cap"><b>온실 내부 온도 예측</b><span>랜덤포레스트 모델</span></div>',
             '<div class="cap"><b>이상 환경 진단</b><span>IsolationForest 모델</span></div>',
             '<div class="cap"><b>날씨 예보 검색</b><span>웹 검색</span></div>',
             '<div class="cap off"><b>재배 매뉴얼 검색</b><span>준비 중</span></div>',
             '<div class="side-label" style="margin-top:22px">추천 질문</div></div>')
        for i, ex in enumerate(EXAMPLES):
            if st.button(ex, width='stretch', disabled=not HAS_KEY, key=f'ex_{i}'):
                st.session_state.pending_q = ex
        if st.session_state.messages and st.button('대화 초기화', width='stretch', key='chat_reset'):
            st.session_state.messages = []
            st.session_state.prev_id = None
            st.rerun()

    with chat_col:
        box = st.container(height=520, border=True)
        with box:
            # 첫 인사 (화면 표시용, API 대화 기록에는 넣지 않음)
            with st.chat_message('assistant', avatar=AVATAR['assistant']):
                st.markdown("안녕하세요, **Farm'ACO AI 코치**입니다. "
                            '지역과 작물을 알려 주시면 내일 날씨를 찾아 '
                            '온실 안 온도를 예측해 드리고, 지금 습도·CO2 값을 알려 주시면 평소와 다른지 확인해 드려요.')
            for m in st.session_state.messages:
                with st.chat_message(m['role'], avatar=AVATAR[m['role']]):
                    st.markdown(m['content'])
                    if m['role'] == 'assistant':
                        show_tools(m)

        placeholder = '예) 평택 오이 온실, 내일 새벽 몇 도까지 떨어질까?' if HAS_KEY else '.env에 OPENAI_API_KEY를 넣으면 상담할 수 있어요'
        typed = st.chat_input(placeholder, disabled=not HAS_KEY)
        q = typed or st.session_state.pop('pending_q', None)
        if q:
            st.session_state.messages.append({'role': 'user', 'content': q})
            with box:
                with st.chat_message('user', avatar=AVATAR['user']):
                    st.markdown(q)
                with st.chat_message('assistant', avatar=AVATAR['assistant']):
                    try:
                        with st.spinner('필요한 도구를 고르고 있어요...'):
                            from agent import run_agent
                            out = run_agent(q, previous_response_id=st.session_state.prev_id)
                        msg = {'role': 'assistant', 'content': out['text'] or '답변을 만들지 못했어요. 질문을 조금 바꿔 다시 물어봐 주세요.',
                               'tool_logs': out['tool_logs'], 'sources': out['sources']}
                        st.session_state.prev_id = out['response_id']
                    except Exception as e:  # 네트워크·API 오류가 나도 앱이 멈추지 않도록
                        msg = {'role': 'assistant', 'content': f'지금은 답변할 수 없어요. 잠시 후 다시 시도해 주세요. (오류: {type(e).__name__})'}
                    st.markdown(msg['content'])
                    show_tools(msg)
            st.session_state.messages.append(msg)

# ─────────────────────────────────────────
# 푸터 (기업 홈페이지 하단: 회사·데이터 출처·라이선스)
# ─────────────────────────────────────────
html('<div class="footer"><div class="foot-grid">',
     '<div><div class="wordmark">Farm<span>&#39;</span>ACO</div>',
     '<p>AI 기반 경기도 스마트팜 재배 환경 예측 및<br>이상 징후 조기 탐지 시스템</p></div>',
     '<div><h5>Service</h5><a href="#app">내일 온실 예보</a><a href="#app">실측 모니터링</a><a href="#app">AI 상담</a></div>',
     '<div><h5>Technology</h5><span>scikit-learn · TensorFlow</span><span>OpenAI Responses API</span><span>Streamlit · Plotly</span></div>',
     '<div><h5>Data</h5><span>경기도 스마트팜 농가 수집 데이터</span><span>공공데이터포털 · 이용허락범위 제한 없음</span></div>',
     '</div><div class="foot-bottom"><span>© 2026 발전하조 · AI 모듈프로젝트</span>',
     '<span>예측값은 평균적인 경기도 스마트팜 기준이며 난방·보온 설정에 따라 달라질 수 있습니다.</span></div></div>')
