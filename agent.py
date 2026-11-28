"""
Farm'ACO(팜파고) - AI 에이전트 (OpenAI Responses API + Function Calling)
수업 자료 'Function Calling 5단계 통신 루프' 그대로 구현
  1) 도구 명세 + 질문 전송 → 2) function_call 수신 → 3) json.loads 후 파이썬 함수 실행
  → 4) function_call_output + previous_response_id 전송 → 5) 최종 답변
"""
import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from tools import TOOL_SCHEMAS, run_tool

load_dotenv()  # .env 의 OPENAI_API_KEY, VECTOR_STORE_ID 를 환경변수로 주입
MODEL = os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
VECTOR_STORE_ID = os.getenv('VECTOR_STORE_ID')

INSTRUCTIONS = """
너는 Farm'ACO(팜파고)라는 스마트팜 환경 관리 AI 코치다. 사용자는 경기도에서 오이·방울토마토·완숙토마토를 키우는 농부다.

[일하는 순서]
1. 사용자가 지역과 '내일/오늘 날씨'를 말하면 web_search로 그 지역의 해당일 최저기온, 최고기온, 하늘 상태, 풍속 예보를 찾는다.
2. predict_inside_temp 를 두 번 호출한다.
   - 새벽: outside_temp=최저기온, solar_radiation=0
   - 한낮: outside_temp=최고기온, solar_radiation=하늘상태(맑음 600, 구름많음 300, 흐림·비 150)
3. 사용자가 현재 온실 습도·CO2를 알려주면 detect_anomaly 로 이상 여부를 확인한다.
4. 관리 방법(적정 온도, 저온·고온 피해 대응)은 file_search 로 재배 매뉴얼을 찾아 근거로 쓴다.

[답변 형식]
(이모지 없이, 아래 굵은 소제목을 그대로 쓴다. 해당 내용이 없는 항목은 생략)
- **예보 요약**: 사용한 예보 수치와 출처
- **온실 내부 예측**: 새벽/한낮 예측 온도와 위험 등급
- **지금 할 일**: 구체적 조치 3가지 이내 (매뉴얼 근거가 있으면 표시)
- **참고**: 예측은 경기도 실제 스마트팜 평균 기준이며 난방기 설정에 따라 달라질 수 있음
도구 결과에 없는 숫자를 지어내지 마라. 한국어로 간결하게 답한다.
"""


def get_tools():
    tools = list(TOOL_SCHEMAS)
    tools.append({'type': 'web_search'})
    if VECTOR_STORE_ID:  # build_vector_store.py 실행 후 .env 에 등록되어 있으면 사용
        tools.append({'type': 'file_search', 'vector_store_ids': [VECTOR_STORE_ID]})
    return tools


def _extract_sources(response):
    """답변 속 웹/파일 인용 출처 모으기"""
    sources = []
    for item in response.output:
        if getattr(item, 'type', '') != 'message':
            continue
        for content in getattr(item, 'content', []) or []:
            for ann in getattr(content, 'annotations', []) or []:
                if getattr(ann, 'type', '') == 'url_citation':
                    sources.append({'title': getattr(ann, 'title', ''), 'url': getattr(ann, 'url', '')})
                elif getattr(ann, 'type', '') == 'file_citation':
                    sources.append({'title': getattr(ann, 'filename', '재배 매뉴얼'), 'url': ''})
    unique = {(s['title'], s['url']): s for s in sources}
    return list(unique.values())


def run_agent(user_message, previous_response_id=None, max_rounds=6):
    """
    반환: {'text': 최종 답변, 'response_id': 다음 대화용 id,
           'tool_logs': [{'name', 'args', 'result'}], 'sources': [...]}
    """
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    tools = get_tools()
    tool_logs = []

    # STEP 1: 도구 명세 + 질문 전송
    response = client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=user_message,
        tools=tools,
        previous_response_id=previous_response_id,
    )

    for _ in range(max_rounds):
        # STEP 2: function_call 항목 수신
        calls = [item for item in response.output if getattr(item, 'type', '') == 'function_call']
        if not calls:
            break

        outputs = []
        for call in calls:
            # STEP 3: arguments(JSON 문자열) → json.loads → 로컬 파이썬 함수 실행
            result = run_tool(call.name, call.arguments)
            tool_logs.append({'name': call.name, 'args': json.loads(call.arguments), 'result': result})
            outputs.append({
                'type': 'function_call_output',
                'call_id': call.call_id,  # 1차 호출의 call_id 와 정확히 일치해야 함
                'output': json.dumps(result, ensure_ascii=False),
            })

        # STEP 4: 실행 결과 + previous_response_id 전송
        response = client.responses.create(
            model=MODEL,
            instructions=INSTRUCTIONS,
            input=outputs,
            tools=tools,
            previous_response_id=response.id,
        )

    # STEP 5: 최종 자연어 답변
    return {
        'text': response.output_text,
        'response_id': response.id,
        'tool_logs': tool_logs,
        'sources': _extract_sources(response),
    }


if __name__ == '__main__':
    out = run_agent('평택에서 오이 키우는데 내일 날씨 괜찮을까? 온실 안이 얼마나 추워질지 알려줘.')
    print(out['text'])
    for log in out['tool_logs']:
        print(log['name'], log['args'], '→', log['result'].get('predicted_inside_temp', log['result']))
