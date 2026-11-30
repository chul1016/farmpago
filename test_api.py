
"""OpenAI Responses API 연결 확인 스크립트."""
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=True)

api_key = os.getenv("OPENAI_API_KEY", "").strip()
if not api_key or api_key.startswith(("sk-your-", "sk-여기에")):
    raise SystemExit(".env 파일에 실제 OPENAI_API_KEY를 입력한 뒤 실행해 주세요.")

model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini"
client = OpenAI(api_key=api_key)

response = client.responses.create(
    model=model,
    input="API 연결 테스트입니다. 연결 성공이라고 답해주세요.",
)

print("사용 모델:", response.model)
print("응답:", response.output_text)
