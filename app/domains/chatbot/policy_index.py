"""정책 문서 검색 (RAG 의 R = Retrieval, 찾아오기)

1) 색인 만들기 (문서가 바뀔 때만 한 번): docs/policy/*.md → "## 소제목" 단위로 자르기 → 벡터로 바꾸기 → json 저장
2) 검색 (질문마다): 질문 → 벡터 → 저장된 조각들과 코사인 유사도 계산 → 점수 높은 순 k개
"""
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from app.core.config import get_settings

DOCS_DIR = Path("docs/policy")                                        # 정책 문서 폴더 (ml-python 폴더에서 실행 기준)
INDEX_FILE = Path(__file__).parent / "data" / "policy_index.json"     # 색인 파일 (app 안에 둬서 도커 이미지에 같이 들어감)
DIM = 768                                                             # 벡터 길이 (숫자 768개)


# 정책 조각 하나
@dataclass
class Chunk:
    id: str      # 조각 번호 (예: "07_review#1" = 07_review.md 의 첫 번째 소제목)
    doc: str     # 문서 이름 (md 첫 줄 "# 리뷰" 의 "리뷰")
    title: str   # 소제목 ("## 리뷰를 쓸 수 있는 조건")
    text: str    # 소제목 아래 본문

    # 벡터로 바꿀 때는 문서 이름·소제목도 같이 넣음 (검색이 더 잘 맞음)
    def embed_text(self) -> str:
        return f"[{self.doc}] {self.title}\n{self.text}"

    # 답의 근거로 보여 줄 이름
    def label(self) -> str:
        return f"{self.doc} > {self.title}"


# md 파일들을 "## 소제목" 기준으로 잘라 조각 목록으로 만듦
def split_docs(docs_dir: Path = DOCS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):              # 파일 이름 순서대로 (07, 08, 09, 99)
        doc = path.stem                                      # "# 제목" 줄이 없을 때 대신 쓸 이름
        title: str | None = None                             # 지금 읽고 있는 소제목
        lines: list[str] = []                                # 지금 소제목 아래 본문 줄들
        n = 0                                                # 이 문서에서 몇 번째 조각인지

        def flush() -> None:                                 # 모아 둔 본문을 조각 하나로 확정
            nonlocal n
            body = "\n".join(lines).strip()
            if title and body:
                n += 1
                chunks.append(Chunk(f"{path.stem}#{n}", doc, title, body))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):                        # 문서 제목 줄
                doc = line[2:].strip()
            elif line.startswith("## "):                     # 새 소제목이 나오면 앞 조각 확정
                flush()
                title, lines = line[3:].strip(), []
            elif title is not None:                          # 소제목 아래 본문
                lines.append(line)
        flush()                                              # 파일 끝의 마지막 조각
    return chunks


# Gemini 연결은 하나만 만들어 계속 재사용
@lru_cache
def genai_client() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key)


# 문장 여러 개 → 벡터 여러 개 (길이를 1로 맞춰서 돌려줌)
# task_type: 문서는 "RETRIEVAL_DOCUMENT", 질문은 "RETRIEVAL_QUERY" (구글이 용도별로 조금 다르게 만들어 줌)
async def embed(texts: list[str], task_type: str) -> np.ndarray:
    settings = get_settings()
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 50):                       # 한 번에 너무 많이 보내지 않게 50개씩
        res = await genai_client().aio.models.embed_content(
            model=settings.gemini_embed_model,
            contents=texts[i:i + 50],
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIM),
        )
        vectors += [e.values for e in res.embeddings]
    arr = np.array(vectors, dtype=np.float32)               # 파이썬 리스트 → numpy 표 (행 = 문장, 열 = 숫자 768개)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True) # 각 행 길이를 1로 → 이후 곱하기만 해도 코사인 유사도


class PolicyIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks = chunks      # 조각 목록
        self.vectors = vectors    # 조각별 벡터 (chunks 와 같은 순서)

    # 질문 벡터와 모든 조각 벡터를 곱해서 점수 높은 순 k개
    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        scores = self.vectors @ query_vec                    # 조각마다 점수 1개 (1에 가까울수록 뜻이 비슷)
        order = np.argsort(-scores)[:k]                      # 점수 큰 순서의 위치 k개
        return [(self.chunks[i], float(scores[i])) for i in order]

    def save(self, path: Path = INDEX_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "model": get_settings().gemini_embed_model,      # 어떤 모델로 만든 벡터인지 (모델 바꾸면 다시 만들어야 함)
            "chunks": [asdict(c) for c in self.chunks],
            "vectors": self.vectors.round(6).tolist(),
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = INDEX_FILE) -> "PolicyIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(**c) for c in data["chunks"]]
        return cls(chunks, np.array(data["vectors"], dtype=np.float32))


# 서버가 켜진 뒤 처음 질문 때 한 번만 파일을 읽고 계속 재사용
@lru_cache
def get_index() -> PolicyIndex:
    return PolicyIndex.load()
