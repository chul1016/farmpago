"""
file_search 용 벡터스토어 만들기 (한 번만 실행)
1) docs/ 폴더에 재배 매뉴얼 PDF를 넣는다 (예: 농사로 오이·토마토 재배 매뉴얼)
2) python build_vector_store.py
3) 출력된 VECTOR_STORE_ID 를 .env 에 붙여 넣는다
"""
import os
import glob
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

pdf_paths = glob.glob('docs/*.pdf')
if not pdf_paths:
    raise SystemExit('docs/ 폴더에 PDF가 없습니다. 재배 매뉴얼을 먼저 넣어 주세요.')

# 1단계: 저장소 생성
vs = client.vector_stores.create(name='Farmaco_재배매뉴얼')

# 2단계: 파일 업로드 + 임베딩 완료까지 대기
streams = [open(p, 'rb') for p in pdf_paths]
batch = client.vector_stores.file_batches.upload_and_poll(vector_store_id=vs.id, files=streams)
for s in streams:
    s.close()

print('업로드 상태:', batch.status, '/ 파일 수:', batch.file_counts)
print(f'.env 에 추가하세요 →  VECTOR_STORE_ID={vs.id}')
