"""실측 모니터링 페이지: 실제 농가 7일 기록 재생 + 이상 탐지 표시"""
import time
import streamlit as st
import plotly.graph_objects as go

from tools import CROPS
from ui_common import page_header, load_samples

page_header('Records', '실측 기록',
            '공공데이터에 저장된 실제 농가 센서 기록(1시간 간격, 날짜 미상)을 재생합니다. 실시간이 아닙니다. 빨간 표시는 이상 탐지 모델이 평소와 다르다고 본 시점이에요.')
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
                             marker=dict(color='#b23a2b', size=9, symbol='x')))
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

