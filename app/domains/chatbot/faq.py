"""자주 묻는 질문 (FAQ)

챗봇이 읽는 정책 문서 조각을 그대로 FAQ 로 보여 줌 → FAQ 와 챗봇이 같은 문서 하나를 봄
(정책이 바뀌면 문서 하나만 고치면 FAQ·챗봇이 같이 바뀌고, 둘이 서로 다른 말을 할 수 없음)
"""
from app.domains.chatbot.policy_index import Chunk, get_index
from app.domains.chatbot.schemas import FaqItem

SKIP_DOCS = {"상담 범위"}   # 챗봇 규칙용 문서라 FAQ 에는 안 보여 줌


# 문서 본문 "- 규칙: …" 줄들 → 화면에 보여 줄 글
def _answer_text(text: str) -> str:
    lines = []
    for line in text.splitlines():
        line = line.strip().removeprefix("- ")
        if line.startswith("규칙:"):
            lines.append(line.removeprefix("규칙:").strip())
        elif line.startswith("예외:"):
            lines.append("※ " + line.removeprefix("예외:").strip())
        elif line.startswith("사용자가 할 수 있는 것:"):
            lines.append("▶ " + line.removeprefix("사용자가 할 수 있는 것:").strip())
        elif line:
            lines.append(line)
    return "\n".join(lines)


def _to_item(c: Chunk) -> FaqItem:
    return FaqItem(id=c.id, category=c.doc, question=c.title, answer=_answer_text(c.text))


# 문서 순서(01 취소·환불 → 09 알림) 그대로
def list_faq() -> list[FaqItem]:
    return [_to_item(c) for c in get_index().chunks if c.doc not in SKIP_DOCS]
