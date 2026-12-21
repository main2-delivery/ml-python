"""정책 문서 색인 만들기. 문서를 고칠 때마다 한 번 실행

실행 (ml-python 폴더에서): python -m app.domains.chatbot.build_index
"""
import asyncio

from app.domains.chatbot.policy_index import INDEX_FILE, PolicyIndex, embed, split_docs


async def main() -> None:
    chunks = split_docs()                                                          # md → 조각
    vectors = await embed([c.embed_text() for c in chunks], "RETRIEVAL_DOCUMENT")  # 조각 → 벡터
    PolicyIndex(chunks, vectors).save()                                            # json 저장
    print(f"조각 {len(chunks)}개 저장 → {INDEX_FILE}")
    for c in chunks:
        print(f"  {c.id}  {c.label()}")


if __name__ == "__main__":
    asyncio.run(main())
