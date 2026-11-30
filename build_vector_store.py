"""
FarmPAGO(팜파고) - file_search 용 벡터스토어 구축 스크립트 (한 번만 실행)
담당 보강: 조운철 (프로젝트 계획서 명시 서비스명 FarmPAGO 기준 통일)

사용 방법:
1) docs/ 폴더에 농촌진흥청 재배 매뉴얼(.pdf, .md, .txt)을 넣는다
2) .env 파일에 실제 OPENAI_API_KEY 를 입력한다 (절대 커밋 금지)
3) python build_vector_store.py
4) 출력된 VECTOR_STORE_ID 를 .env 에 붙여 넣는다
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_ROOT / "docs"
SUPPORTED_EXTS = {".pdf", ".md", ".txt"}
EXCLUDED_FILENAMES = {"README.md"}


def collect_manual_files(docs_dir: Path = DOCS_DIR) -> list[Path]:
    """docs/ 폴더에서 file_search 대상 재배 매뉴얼 파일(.pdf, .md, .txt)을 수집합니다."""
    if not docs_dir.exists():
        return []
    return sorted(
        p
        for p in docs_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTS
        and p.name not in EXCLUDED_FILENAMES
    )


def build_vector_store(
    store_name: str = "FarmPAGO_재배매뉴얼",
    docs_dir: Path = DOCS_DIR,
    run_smoke_test: bool = True,
) -> str:
    """재배 매뉴얼을 업로드해 OpenAI file_search 벡터스토어를 구축합니다."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key.startswith(("sk-your-", "sk-여기에")):
        raise SystemExit(".env 파일에 실제 OPENAI_API_KEY를 입력한 뒤 실행해 주세요.")

    files = collect_manual_files(docs_dir)
    if not files:
        raise SystemExit(
            f"{docs_dir} 폴더에 업로드할 재배 매뉴얼 파일(.pdf, .md, .txt)이 없습니다."
        )

    client = OpenAI(api_key=api_key)

    # 1단계: 저장소 생성
    print(f"[1/3] Vector Store 생성 중: {store_name}")
    vs = client.vector_stores.create(name=store_name)
    print(f"      -> VECTOR_STORE_ID = {vs.id}")

    # 2단계: 파일 업로드 + 임베딩 완료까지 대기 (예외 시에도 파일 핸들 안전 닫기)
    print(f"[2/3] 재배 매뉴얼 {len(files)}개 업로드 및 인덱싱 중: {[f.name for f in files]}")
    streams = [open(p, "rb") for p in files]
    try:
        batch = client.vector_stores.file_batches.upload_and_poll(
            vector_store_id=vs.id,
            files=streams,
        )
    finally:
        for s in streams:
            s.close()

    print("      -> 업로드 상태:", batch.status, "/ 파일 수:", batch.file_counts)

    # 3단계: file_search 단독 검색 검증
    if run_smoke_test:
        print("[3/3] file_search 단독 검색 검증 중...")
        model_name = os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip() or "gpt-5.4-mini"
        resp = client.responses.create(
            model=model_name,
            input="방울토마토 온실이 내일 새벽 11도로 떨어질 예정이야. 매뉴얼 기준 적정 온도와 오늘 저녁 사전 대비 할 일을 알려줘.",
            tools=[{"type": "file_search", "vector_store_ids": [vs.id]}],
        )
        print("\n--- [file_search 검색 결과] ---")
        print(resp.output_text)
        print("-------------------------------")

    print(f"\n.env 에 추가하세요 →  VECTOR_STORE_ID={vs.id}")
    return vs.id


if __name__ == "__main__":
    build_vector_store()
