"""홈 페이지: 서비스 소개 + 실측 데이터 + 작동 방식 + 성능 검증"""
import streamlit as st
import plotly.graph_objects as go

from tools import CROPS
from ui_common import M, html, load_samples, load_compare, load_impute, load_preprocess

# ── 히어로: 왼쪽 제목 / 오른쪽 설명 + 시작 버튼
left, right = st.columns([1.15, 1], gap='large', vertical_alignment='bottom')
with left:
    html('<div class="hero">',
         '<div class="kicker">경기도 스마트팜 실측 데이터 기반 AI</div>',
         '<h1 class="hero-title">내일 날씨로<br>온실 안을 미리 봅니다</h1></div>')
with right:
    html('<p class="hero-text">한파 예보가 나와도 온실 안이 몇 도까지 떨어질지는 알기 어렵습니다. ',
         f'Farm&#39;ACO는 경기도 스마트팜 {M["total_farms"]}곳의 실측 센서 기록으로 학습한 모델로 ',
         '내일 새벽과 한낮의 온실 내부 온도를 예측하고, 평소와 다른 환경을 찾아 보온·난방을 미리 준비하도록 돕습니다.</p>')
    with st.container(horizontal=True):
        if st.button('온실 예보 시작', type='primary', icon=':material/arrow_forward:', key='hero_start'):
            st.switch_page('app_pages/forecast.py')
        if st.button('AI 상담', icon=':material/forum:', key='hero_chat'):
            st.switch_page('app_pages/chat.py')

# ── 실제 농가 7일 실측 그래프 (스톡 사진 대신 우리 데이터)
hero = load_samples()
hero = hero[hero['품목'] == '오이'].reset_index(drop=True)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hero['시간'], y=hero['외부온도'], name='외부 온도', line=dict(color='#a7aba0', width=1.5),
                         fill='tozeroy', fillcolor='rgba(167,171,160,0.12)'))
fig.add_trace(go.Scatter(x=hero['시간'], y=hero['온도_내부'], name='온실 내부 온도', line=dict(color='#1f4d2b', width=2.2)))
fig.update_layout(height=300, margin=dict(t=10, b=30, l=40, r=10), showlegend=True,
                  legend=dict(orientation='h', x=0, y=1.1, font=dict(size=12)),
                  xaxis=dict(title=None, showgrid=False, ticksuffix='h', linecolor='#c9cec2'),
                  yaxis=dict(title=None, ticksuffix='℃', gridcolor='#e4e6de', zeroline=False))
st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
html(f'<div class="hero-caption">실측 데이터 · {hero["농가"].iloc[0]} 농가 · {len(hero)}시간 · 1시간 간격 기록</div>')

# ── 숫자 줄
html('<div class="stats">',
     f'<div class="stat"><div class="stat-num">{M["total_farms"]}<small>곳</small></div><div class="stat-label">학습한 실제 스마트팜 농가</div></div>',
     f'<div class="stat"><div class="stat-num">{M["train_rows"] / 10000:.1f}<small>만 건</small></div><div class="stat-label">시간별 센서 기록</div></div>',
     f'<div class="stat"><div class="stat-num">±{M["mae"]}<small>℃</small></div><div class="stat-label">처음 보는 농가 기준 평균 오차</div></div>',
     f'<div class="stat"><div class="stat-num">{len(CROPS)}<small>종</small></div><div class="stat-label">{" · ".join(CROPS)}</div></div>',
     '</div>')

# ── 서비스 3가지 (각 카드에서 해당 페이지로 이동)
html('<div class="section"><div class="kicker">Service</div>',
     '<h2 class="sec-title">농가가 매일 확인할 세 가지 화면</h2></div>')
SERVICES = [
    ('app_pages/forecast.py', '온실 예보', ':material/thermostat:',
     '최저·최고기온과 하늘 상태를 넣으면 새벽과 한낮의 내부 온도, 위험 등급, 해야 할 일을 알려 드립니다.'),
    ('app_pages/monitor.py', '실측 기록', ':material/show_chart:',
     '공공데이터에 저장된 실제 농가 7일 기록을 재생하고, 평소 패턴에서 벗어난 시점을 표시합니다.'),
    ('app_pages/chat.py', 'AI 상담', ':material/forum:',
     '질문하면 AI가 온도 예측 모델, 이상 환경 진단, 날씨 검색 중 필요한 것을 골라 근거와 함께 답합니다.'),
]
for col, (path, title, icon, text) in zip(st.columns(3), SERVICES):
    with col.container(border=True, height='stretch'):
        st.markdown(f'##### {icon} {title}')
        st.caption(text)
        st.page_link(path, label=f'{title} 바로가기', icon=':material/arrow_forward:')

# ── 작동 방식 (연한 배경 띠)
html('<div class="band"><div class="kicker">How it works</div>',
     '<h2 class="sec-title">공공 실측 데이터에서 내일의 리포트까지</h2><div class="flow4">',
     '<div class="flow"><div class="num">01</div><h4>실측 데이터</h4>',
     '<p>경기도 스마트팜 농가 수집 데이터(공공데이터포털)를 정제해 외부 날씨와 온실 내부 온도의 관계를 학습합니다.</p></div>',
     '<div class="flow"><div class="num">02</div><h4>예측 모델</h4>',
     '<p>선형회귀·KNN·랜덤포레스트·MLP(딥러닝)를 같은 조건으로 비교해 모델을 고르고, IsolationForest로 이상 환경을 찾습니다.</p></div>',
     '<div class="flow"><div class="num">03</div><h4>AI 에이전트</h4>',
     '<p>OpenAI Function Calling으로 예측 모델을 도구처럼 호출하고, 웹 검색으로 날씨 예보를 찾습니다.</p></div>',
     '<div class="flow"><div class="num">04</div><h4>맞춤 리포트</h4>',
     '<p>예측 온도, 위험 등급, 온실 유형, 대응 방법을 한 장의 리포트로 정리합니다.</p></div>',
     '</div></div>')


# ── 성능 검증 (compare_models.py · mlp_model.py · impute_missing.py 실행 결과를 그대로 표시)
def perf_table(headers, rows, best_row=None):
    """홈 공통 표 (.perf 스타일). rows: [[셀, ...], ...], 첫 칸은 모델/항목 이름"""
    head = ''.join(f'<th>{h}</th>' for h in headers)
    body = ''
    for i, r in enumerate(rows):
        cls = ' class="best"' if i == best_row else ''
        body += f'<tr{cls}><td class="model">{r[0]}</td>' + ''.join(f'<td>{c}</td>' for c in r[1:]) + '</tr>'
    html(f'<table class="perf"><tr>{head}</tr>{body}</table>')


compare = load_compare()
if compare:
    html('<div class="section"><div class="sec-head"><div><div class="kicker">Validation</div>',
         '<h2 class="sec-title">처음 보는 농가로 검증한 모델 성능</h2></div>',
         '<p class="sec-text">기록이 1시간 간격으로 이어져 있어 무작위로 나누면 바로 옆 시간이 학습과 평가에 함께 들어가 ',
         f'성능이 부풀려집니다. 그래서 <b>학습에 쓰지 않은 농가 {compare["test_farms"]}곳</b>으로 평가하고, ',
         '농가를 5묶음으로 바꿔 가며 교차검증했습니다.</p></div></div>')
    best = compare['best_model']
    names = list(compare['results'])
    rows = []
    for name in names:
        r = compare['results'][name]
        tag = '<span class="tag">서비스 사용</span>' if name == best else (
              '<span class="tag">딥러닝</span>' if name == 'MLP' else '')
        rows.append([f'{name}{tag}', f"{r['random_split']['r2']:.3f}", f"{r['farm_split']['r2']:.3f}",
                     f"{r['farm_split']['mae']:.2f}℃", f"{r['farm_cv5_r2_mean']:.3f} ± {r['farm_cv5_r2_std']:.3f}"])
    perf_table(['모델', '무작위 분할 R²', '처음 보는 농가 R²', '평균 오차', '농가 5겹 교차검증 R²'], rows,
               best_row=names.index(best))
    html(f'<div class="note">학습 {compare["farms"] - compare["test_farms"]}농가 / 평가 {compare["test_farms"]}농가 · '
         f'{compare["rows"]:,}행 · 서비스 모델은 한파일수록 예측이 높아지는 역전을 막는 단조 제약 랜덤포레스트입니다.</div>')

impute = load_impute()
if impute:
    V = impute['variants']
    COL_KR = {'외부온도': '외부 온도', '일사량_외부': '일사량', '풍속_외부': '풍속', '온도_내부': '내부 온도 (정답)'}
    html('<div class="section"><div class="sec-head"><div><div class="kicker">Missing values</div>',
         '<h2 class="sec-title">결측치를 지우지 않고 채웠을 때</h2></div>',
         '<p class="sec-text">센서 값이 하나라도 비면 행을 지워 학습 데이터가 절반으로 줄었습니다. ',
         f'근거가 있는 값만 채웠습니다: <b>같은 농가의 {impute["interp_limit_hours"]}시간 이하 짧은 공백은 앞뒤 값으로 보간</b>, ',
         '<b>풍속만 빈 행은 그 농가의 중앙값</b>. 몇 주씩 통째로 빈 외부 온도·일사량과 정답인 내부 온도는 채우지 않았습니다.</p>',
         '</div></div>')

    prep = load_preprocess()
    tab0, tab1, tab2 = st.tabs(['전처리 전 / 후', '결측치 대체 전 / 후', '대체 후 R² 변화'])
    with tab0:
        if prep:
            rows = [[s['단계'], f"{s['행']:,}", s['컬럼'], s['처리'], s['이유']] for s in prep['steps']]
            perf_table(['단계', '행', '컬럼', '처리', '이유'], rows, best_row=len(rows) - 1)
            html('<div style="height:28px"></div>')
            dash = '<span style="color:var(--mute)">-</span>'
            rows = []
            for c in prep['columns']:
                before = f"{c['원본 결측률(%)']}%"
                if '원본 평균' in c:
                    before += f"<br><span style='color:var(--mute);font-size:12.5px'>평균 {c['원본 평균']} · {c['원본 범위']}</span>"
                after = [dash, dash]
                for i, tag in enumerate(['기존', '개선']):
                    if f'{tag} 평균' in c:
                        after[i] = (f"{c[f'{tag} 결측률(%)']}%<br><span style='color:var(--mute);font-size:12.5px'>"
                                    f"평균 {c[f'{tag} 평균']} · {c[f'{tag} 범위']}</span>")
                rows.append([c['컬럼'], before, after[0], after[1], c['처리']])
            perf_table(['컬럼', '원본 (결측률 · 평균 · 범위)', '기존: 결측 행 삭제', '개선: 결측치 대체', '처리'], rows)
            html(f'<div class="note">원본 {prep["steps"][0]["행"]:,}행 기준 결측률과, 온도 예측에 실제로 쓰는 데이터의 결측률·평균·범위입니다. ',
                 '대체 후에도 평균·범위가 거의 같아 분포가 왜곡되지 않았습니다.</div>')
        else:
            st.info('python preprocess_report.py 를 실행하면 표시됩니다.')
    with tab1:
        rows = [[COL_KR[m['컬럼']], f"{m['결측(대체 전)']:,}행 ({m['결측률(대체 전)']}%)",
                 f"{m['보간으로 채움']:,}", f"{m['중앙값으로 채움']:,}",
                 f"{m['결측(대체 후)']:,}행 ({m['결측률(대체 후)']}%)"] for m in impute['missing_table']]
        perf_table(['컬럼', '결측 (대체 전)', '짧은 공백 보간', '농가 중앙값', '결측 (대체 후)'], rows)
        rows = [[u['단계'], f"{u['학습 가능 행']:,}행", f"{u['농가 수']}곳", f"{u['대체값이 들어간 행']:,}행"]
                for u in impute['usable_table']]
        perf_table(['단계', '학습에 쓸 수 있는 행', '농가', '대체값이 들어간 행'], rows)
        ri = impute['region_info']
        html(f'<div class="note">전처리 후 전체 {impute["total_rows"]:,}행 기준. D의 추가 데이터는 2025년 1~3월 타 지역 기록 ',
             f'{ri["raw_rows"]:,}행 중 오이·토마토 {ri["crop_rows"]:,}행에서 이상값을 뺀 {ri["clean_rows"]:,}행이며, ',
             f'외부 온도가 모두 {ri["min_outside_temp"]}℃ 이상이라 한파 구간은 보강하지 못합니다.</div>')

    with tab2:
        metric = st.segmented_control('지표', ['농가 5겹 교차검증 R²', '처음 보는 농가 R²', '평균 오차(℃)'],
                                      default='농가 5겹 교차검증 R²', key='impute_metric')
        metric = metric or '농가 5겹 교차검증 R²'
        pick = {'농가 5겹 교차검증 R²': lambda r: r['farm_cv5_r2_mean'],
                '처음 보는 농가 R²': lambda r: r['farm_split']['r2'],
                '평균 오차(℃)': lambda r: r['farm_split']['mae']}[metric]
        res = impute['results']
        rows = []
        for name in res['A']:
            base = pick(res['A'][name])
            cells = [f'{base:.3f}' if metric != '평균 오차(℃)' else f'{base:.2f}']
            for key in 'BCD':
                v = pick(res[key][name])
                fmt = '.2f' if metric == '평균 오차(℃)' else '.3f'
                cells.append(f'{v:{fmt}} <span style="color:var(--mute);font-size:12.5px">({v - base:+{fmt}})</span>')
            rows.append([name] + cells)
        perf_table(['모델'] + [f'{k}. {V[k]}' for k in 'ABCD'], rows)
        html('<div class="note">대체한 행은 학습에만 쓰고, 평가는 모두 <b>원래 결측이 없던 실제 행</b>으로 했습니다 ',
             '(대체값으로 채점하면 점수가 거짓으로 오름). 평가 농가 9곳과 5겹 묶음은 위 비교표와 같아 A열이 위 표와 일치합니다.</div>')
