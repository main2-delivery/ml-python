"""음성 주문 평가: 같은 평가 문장(cases.csv)을 규칙 / 에이전트로 돌려 정확도와 시간을 비교

실행 (ml-python 폴더에서)
  python eval/run_eval.py                    규칙만 (LLM 호출 없음)
  python eval/run_eval.py --mode agent       에이전트 (Gemini 키 필요)
  python eval/run_eval.py --mode both        둘 다 → 비교표
  옵션: --limit 10 (앞 10문장만), --sleep 4 (에이전트 요청 사이 대기 초, 무료 키 분당 한도 대비)
결과: 콘솔 표 + eval/results/{rule|agent}_YYYYMMDD_HHMM.csv (틀린 문장 확인용)
"""
import argparse
import asyncio
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # 프로젝트 루트에서 app 을 찾게

from app.domains.voice import agent, rules
from app.domains.voice.normalize import clean

ROOT = Path(__file__).parent


def load() -> tuple[list[dict], list[dict]]:
    stores = json.loads((ROOT / "fixtures" / "stores.json").read_text(encoding="utf-8"))
    with open(ROOT / "cases.csv", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))
    return stores, cases


def expected_items(value: str) -> list[tuple[str, int]]:
    """"황금올리브치킨:1|콜라:2" → [("황금올리브치킨", 1), ("콜라", 2)]"""
    if not value:
        return []
    out = []
    for part in value.split("|"):
        name, qty = part.rsplit(":", 1)
        out.append((clean(name), int(qty)))
    return out


def judge(c: dict, r) -> tuple[bool, bool, bool]:
    exp_store = int(c["expected_store_id"]) if c["expected_store_id"] else None
    exp = expected_items(c["expected_menus"])
    got = [(clean(i.menu_name or ""), i.quantity) for i in r.items if i.menu_id is not None]
    if exp_store is None:
        # 모호한 말: 가게를 못 정하거나(되묻기) 애매하다고 표시하면 정답
        ok = r.store_id is None or r.store_ambiguous
        return ok, ok, ok
    store_ok = r.store_id == exp_store and not r.store_ambiguous
    menu_ok = store_ok and sorted(n for n, _ in got) == sorted(n for n, _ in exp)   # 순서는 상관없음
    all_ok = menu_ok and sorted(got) == sorted(exp)
    return store_ok, menu_ok, all_ok


async def run(mode: str, stores: list[dict], cases: list[dict], sleep: float) -> dict:
    by_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows, times, fallbacks = [], [], defaultdict(int)
    for n, c in enumerate(cases, 1):
        ctx = int(c["context_store_id"]) if c["context_store_id"] else None
        start = time.perf_counter()
        if mode == "rule":
            r = rules.parse(c["utterance"], stores, store_id=ctx)
            source, reason, calls, question = "rules", "", "", ""
        else:
            r = await agent.parse(c["utterance"], stores, store_id=ctx)
            source, reason = r.source, r.fallback_reason or ""
            calls, question = " / ".join(r.calls), r.question or ""
            if r.source != "agent":
                fallbacks[reason] += 1
                # 처음 3문장이 전부 LLM 오류면 설정 문제(모델 이름·키) → 60문장 다 돌리지 않고 멈춤
                if n == 3 and fallbacks.get(reason) == 3 and reason.startswith("LLM 오류"):
                    raise SystemExit(f"\n에이전트가 처음 3문장 모두 실패({reason}). 위 로그의 오류(모델 이름·키)를 먼저 고치세요.")
        times.append((time.perf_counter() - start) * 1000)

        store_ok, menu_ok, all_ok = judge(c, r)
        stat = by_cat[c["category"]]
        stat["n"] += 1
        stat["store"] += store_ok
        stat["menu"] += menu_ok
        stat["all"] += all_ok
        rows.append({
            "id": c["id"], "category": c["category"], "utterance": c["utterance"],
            "expected": c["expected_menus"], "got_store": r.store_name or "",
            "got": "|".join(f"{i.menu_name}:{i.quantity}" for i in r.items),
            "ok": "O" if all_ok else "X", "source": source, "fallback": reason,
            "question": question, "calls": calls, "ms": round(times[-1]),
        })
        if mode == "agent":
            print(f"  [{n}/{len(cases)}] {'O' if all_ok else 'X'} {c['utterance']} ({times[-1]:.0f}ms, {source})")
            if sleep:
                await asyncio.sleep(sleep)
    return {"by_cat": by_cat, "rows": rows, "times": sorted(times), "fallbacks": fallbacks}


def report(name: str, res: dict) -> dict:
    by_cat, times = res["by_cat"], res["times"]
    print(f"\n[{name}]")
    print(f"{'분류':<10}{'문장':>5}{'가게':>8}{'메뉴':>8}{'전체':>8}")
    total = defaultdict(int)
    for cat, s in by_cat.items():
        print(f"{cat:<10}{s['n']:>5}{s['store'] / s['n']:>8.0%}{s['menu'] / s['n']:>8.0%}{s['all'] / s['n']:>8.0%}")
        for k, v in s.items():
            total[k] += v
    print(f"{'합계':<10}{total['n']:>5}{total['store'] / total['n']:>8.0%}{total['menu'] / total['n']:>8.0%}{total['all'] / total['n']:>8.0%}")
    p95 = times[max(0, int(len(times) * 0.95) - 1)]
    avg = sum(times) / len(times)
    print(f"응답 시간: 평균 {avg:.1f}ms, p95 {p95:.1f}ms")
    if res["fallbacks"]:
        print("규칙으로 대체: " + ", ".join(f"{k} {v}건" for k, v in res["fallbacks"].items()))

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{name}_{datetime.now():%Y%m%d_%H%M}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
        w.writeheader()
        w.writerows(res["rows"])
    print(f"틀린 문장 확인: {out}")
    return {"all": total["all"] / total["n"], "store": total["store"] / total["n"],
            "menu": total["menu"] / total["n"], "avg": avg, "p95": p95}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["rule", "agent", "both"], default="rule")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sleep", type=float, default=4.0)
    args = p.parse_args()

    stores, cases = load()
    if args.limit:
        cases = cases[: args.limit]

    summary = {}
    if args.mode in ("rule", "both"):
        summary["rule"] = report("rule", asyncio.run(run("rule", stores, cases, 0)))
    if args.mode in ("agent", "both"):
        print(f"\n에이전트 실행 중 ({len(cases)}문장, 요청 사이 {args.sleep}초 대기)")
        summary["agent"] = report("agent", asyncio.run(run("agent", stores, cases, args.sleep)))

    if len(summary) == 2:
        r, a = summary["rule"], summary["agent"]
        print(f"\n{'':<8}{'가게':>8}{'메뉴':>8}{'전체':>8}{'평균':>10}{'p95':>10}")
        for k, s in (("규칙", r), ("에이전트", a)):
            print(f"{k:<8}{s['store']:>8.0%}{s['menu']:>8.0%}{s['all']:>8.0%}{s['avg']:>9.0f}ms{s['p95']:>9.0f}ms")


if __name__ == "__main__":
    main()
