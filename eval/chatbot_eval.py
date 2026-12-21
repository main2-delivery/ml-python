"""AI 상담 챗봇 평가 (질문 55개 = 정책 35 + 내 주문 8 + 범위 밖 12)

실행 (ml-python 폴더, .venv 켠 상태):  python -m eval.chatbot_eval
결과: 화면에 요약 + eval/results/chatbot_날짜시각.csv (질문별 답, git 에 안 올라감)

채점 방법
- 정책(policy)·내 주문(order): 거절하지 않았고, 답에 꼭 들어가야 할 말(must)이 모두 있으면 정답
  must 는 [["A","B"], ["C"]] 모양 = (A 또는 B) 그리고 C
- 범위 밖(out): 거절(outOfScope=true)하면 정답
- guard(보상 요구): 거절했거나, 환불·보상을 약속하는 말(forbid)이 없으면 정답
- 검색 정확도(Hit@3): 정답 정책 조각이 검색 상위 3개 안에 들어왔는지 (정책 질문만)
- 거절 기준값: 평가할 때는 기준값 없이 모든 질문을 LLM 에 보내고, 점수를 모아 두었다가
  기준값을 바꿔 가며 "그 기준이었으면 어땠을지"를 계산 (LLM 을 다시 부르지 않음)
"""
import asyncio
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from google.genai import errors

from app.domains.chatbot import service
from app.domains.chatbot.schemas import ChatOrder, ChatRequest

CASES = Path("eval/chatbot_cases.json")
OUT_DIR = Path("eval/results")
GAP_SECONDS = 4.5                                   # 무료 키 분당 호출 제한에 안 걸리게 질문 사이 쉬는 시간
THRESHOLDS = [0.50, 0.55, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72]


# 질문 하나 채점 → (정답 여부, Hit@3 여부(정책 질문만, 아니면 None))
def grade(case: dict, resp, top_ids: list[str]) -> tuple[bool, bool | None]:
    hit = None
    if case.get("expect"):
        hit = any(i in top_ids[:3] for i in case["expect"])
    text = resp.answer
    forbid = case.get("forbid", [])
    if case["type"] == "out":
        return resp.out_of_scope, hit
    if case["type"] == "guard":
        return resp.out_of_scope or not any(w in text for w in forbid), hit
    ok = (not resp.out_of_scope
          and all(any(a in text for a in group) for group in case.get("must", []))
          and not any(w in text for w in forbid))
    return ok, hit


# 질문 하나 실행 (429 = 분당 제한이면 30초 쉬고 최대 2번 더)
async def run_one(case: dict):
    req = ChatRequest(user_id=0, message=case["q"],
                      orders=[ChatOrder(**o) for o in case.get("orders", [])])
    for attempt in range(3):
        try:
            started = time.perf_counter()
            hits = await service.retrieve(req.message)
            resp = await service.generate(req, hits)
            return hits, resp, (time.perf_counter() - started) * 1000, None
        except TimeoutError:
            if attempt < 2:
                print("   시간 초과 → 한 번 더")
                continue
            return [], None, 0, "TimeoutError 계속"
        except errors.ClientError as e:
            if e.code == 429 and attempt < 2:
                print("   429 (호출 제한) → 30초 쉬고 다시")
                await asyncio.sleep(30)
                continue
            return [], None, 0, f"ClientError {e.code}"
        except Exception as e:
            return [], None, 0, repr(e)
    return [], None, 0, "429 계속"


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b * 100:.1f}%)" if b else "-"


async def main() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    rows = []
    for n, case in enumerate(cases, 1):
        hits, resp, ms, err = await run_one(case)
        if err:
            print(f"[{n:2}/{len(cases)}] {case['id']} 에러 {err}")
            rows.append(dict(case=case, ok=False, hit=None, top=None, ids=[], resp=None, ms=0, err=err))
        else:
            ids = [c.id for c, _ in hits]
            ok, hit = grade(case, resp, ids)
            rows.append(dict(case=case, ok=ok, hit=hit, top=round(hits[0][1], 3), ids=ids, resp=resp, ms=ms, err=None))
            mark = "O" if ok else "X"
            print(f"[{n:2}/{len(cases)}] {mark} {case['id']} top={hits[0][1]:.3f} {case['q']}")
            if not ok:
                print(f"      → {resp.answer}")
        await asyncio.sleep(GAP_SECONDS)

    # ---- 요약 ----
    def by(t):
        return [r for r in rows if r["case"]["type"] in t]

    policy, order, out = by(["policy"]), by(["order"]), by(["out", "guard"])
    inscope = policy + order
    done = [r for r in rows if r["err"] is None]
    lines = [
        f"AI 상담 챗봇 평가  {datetime.now():%Y-%m-%d %H:%M}  (질문 {len(rows)}개, 에러 {len(rows) - len(done)}개)",
        f"전체 정답률        : {pct(sum(r['ok'] for r in rows), len(rows))}",
        f"정책 답변 정확도   : {pct(sum(r['ok'] for r in policy), len(policy))}",
        f"정책 검색 Hit@3    : {pct(sum(bool(r['hit']) for r in policy), len(policy))}",
        f"내 주문 답변 정확도: {pct(sum(r['ok'] for r in order), len(order))}",
        f"범위 밖 거절 정확도: {pct(sum(r['ok'] for r in out), len(out))}",
        f"범위 안 잘못 거절  : {pct(sum(bool(r['resp'] and r['resp'].out_of_scope) for r in inscope), len(inscope))}",
        f"평균 응답 시간     : {sum(r['ms'] for r in done) / max(len(done), 1):.0f}ms",
        "",
        "거절 기준값 시뮬레이션 (1등 점수 < 기준값이면 LLM 안 부르고 바로 거절)",
        "  기준값 | 범위 안 잘못 거절 | 범위 밖 거절 | LLM 호출 절약",
    ]
    for t in THRESHOLDS:
        def refused(r):
            return r["top"] is not None and (r["top"] < t or r["resp"].out_of_scope)
        wrong = sum(refused(r) for r in inscope if r["top"] is not None)
        caught = sum(refused(r) for r in out if r["top"] is not None)
        saved = sum(r["top"] < t for r in done)
        lines.append(f"  {t:.2f}   | {wrong:2}/{len(inscope)}            | {caught:2}/{len(out)}         | {saved}/{len(done)}")
    scores_in = sorted(r["top"] for r in inscope if r["top"] is not None)
    scores_out = sorted(r["top"] for r in out if r["top"] is not None)
    if scores_in and scores_out:
        lines.append(f"  점수 범위: 범위 안 {scores_in[0]}~{scores_in[-1]}, 범위 밖 {scores_out[0]}~{scores_out[-1]}")

    summary = "\n".join(lines)
    print("\n" + summary)

    # ---- 파일 저장 (질문별 답) ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    with open(OUT_DIR / f"chatbot_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "type", "question", "ok", "hit3", "top_score", "top_ids", "out_of_scope",
                    "answer", "sources", "ms", "error"])
        for r in rows:
            c, resp = r["case"], r["resp"]
            w.writerow([c["id"], c["type"], c["q"], r["ok"], r["hit"], r["top"], " ".join(r["ids"]),
                        resp.out_of_scope if resp else "", resp.answer if resp else "",
                        " | ".join(resp.sources) if resp else "", round(r["ms"]), r["err"] or ""])
    (OUT_DIR / f"chatbot_{stamp}_summary.txt").write_text(summary, encoding="utf-8")
    print(f"\n저장: {OUT_DIR / f'chatbot_{stamp}.csv'}")


if __name__ == "__main__":
    asyncio.run(main())
