
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

response = client.responses.create(
    model=os.getenv("OPENAI_MODEL"),
    input="API 연결 테스트입니다. 연결 성공이라고 답해주세요."
)

print("사용 모델:", response.model)
print("응답:", response.output_text)
