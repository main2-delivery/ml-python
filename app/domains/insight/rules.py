from .schemas import InsightAction, InsightMetric, InsightRequest


# LLM 키가 없거나 실패했을 때 쓰는 규칙 기반 할 일 3개 (DUDU-131)
# 비교 값이 있는 숫자 중 "나빠진 정도"가 큰 순서로 → 그다음은 이탈 위험 → 그래도 모자라면 일반 점검
def _fmt(value: float, unit: str) -> str:
    text = f"{value:,.0f}" if abs(value) >= 100 or float(value).is_integer() else f"{value:,.1f}"
    return f"{text}{unit}"


def _worsening(m: InsightMetric) -> float:
    """나빠진 비율 (양수일수록 나쁨). 비교 값이 없거나 0이면 0"""
    if m.previous is None or m.previous == 0:
        return 0.0
    change = (m.value - m.previous) / abs(m.previous)
    return -change if m.higher_is_better else change


def build(request: InsightRequest) -> list[InsightAction]:
    actions: list[InsightAction] = []
    by_key = {m.key: m for m in request.metrics}

    for m in sorted(request.metrics, key=lambda m: -_worsening(m)):
        if len(actions) == 2:
            break
        bad = _worsening(m)
        if bad < 0.1:   # 10% 미만 변화는 넘어감
            break
        direction = "늘었어요" if m.value > (m.previous or 0) else "줄었어요"
        actions.append(InsightAction(
            title=f"{m.label} 확인",
            evidence=f"{m.label} {_fmt(m.previous or 0, m.unit)} → {_fmt(m.value, m.unit)} ({bad:.0%} 나빠짐)",
            action=f"{m.label}이(가) {direction}. 원인이 되는 가게·시간대를 확인해 보세요.",
        ))

    churn = by_key.get("churn_high_risk")
    if churn is not None and churn.value > 0:
        reason = f" 주요 이유: {request.notes[0]}" if request.notes else ""
        actions.append(InsightAction(
            title="이탈 위험 고객 챙기기",
            evidence=f"이탈 위험 높음 {_fmt(churn.value, churn.unit)}.{reason}",
            action="이탈 위험 목록 상위 고객에게 재주문 쿠폰이나 알림을 보내 보세요.",
        ))

    fillers = [
        InsightAction(title="배차 상태 점검", evidence="관제 화면 배차 대기·거절률",
                      action="배차 대기가 길면 배차 방식(헝가리안)과 충전 중 로봇 수를 확인하세요."),
        InsightAction(title="리뷰·불만 신호 확인", evidence="행동 로그 불만·이탈 신호 카드",
                      action="결제 실패·주문 거절이 몰린 가게가 있는지 확인하세요."),
        InsightAction(title="매출 흐름 확인", evidence="대시보드 거래액·주문 수",
                      action="주문이 적은 시간대에 맞춘 쿠폰을 검토하세요."),
    ]
    for filler in fillers:
        if len(actions) >= 3:
            break
        actions.append(filler)
    return actions[:3]
