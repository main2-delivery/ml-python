"""1년 서비스 흐름 채점 (DUDU-65). 메인 노트북 ⑤ 셀과 같은 규칙을 실험 노트북에서 다시 쓰려고 모듈로 뺀 것

서비스 흐름: 실사할 때마다 그 재료의 구간 전부로 다시 계산 → 제안 → 점주가 수락했다고 보고 레시피 수정 → 다음 실사는 새 레시피 기준
1년 끝 결과
  놓침 = 진짜 로스가 있는 메뉴인데 레시피가 허용 오차 밖으로 남음
  망침 = 멀쩡한 메뉴인데 레시피가 허용 오차 밖으로 바뀜
  왕복 = 같은 메뉴를 올렸다 내림(또는 반대)
  비용 = 놓침 + 망침 + w × 왕복 (기본 w = 0.5)
fit 함수를 바꿔 넣을 수 있다 (예전 모델·최소 구간 실험용)
"""
import pandas as pd

import datasets
from intervals import build_intervals, load, truth_map
from model import fit as default_fit
from model import tolerance

SCENARIOS = ["normal", "ingredient_loss", "menu_overuse", "stable_mix", "rare_count", "noisy_count", "drift"]
_ALL = {}


def dataset(name):
    """세트 → 시나리오 → (데이터, 재료별 구간). 한 번만 읽음"""
    if name not in _ALL:
        _ALL[name] = {}
        for s in SCENARIOS:
            dd = load(datasets.path_of(name) / s)
            ivs = build_intervals(dd)
            dd["ledger"] = dd["items"] = None
            _ALL[name][s] = (dd, ivs)
    return _ALL[name]


def online(dd, ivs, ing, hp, fit=default_fit, checkpoints=()):
    """재료 하나를 1년(또는 데이터 끝까지) 서비스처럼 돌림. checkpoints 날마다 그때 레시피를 기록"""
    base = dict(dd["recipe"][ing]); cur = dict(base)
    accepted, last_dir, trips, snaps = 0, {}, 0, {}
    pending = sorted(checkpoints)
    for i, iv in enumerate(ivs):
        while pending and iv["end_day"] > pending[0]:
            snaps[pending.pop(0)] = dict(cur)
        r = fit(ivs[:i + 1], cur, now_day=iv["end_day"], hp=hp)
        if r:
            for x in r["menus"]:
                if x["suggest"]:
                    m = x["menu_id"]; direction = 1 if x["new_qty"] > cur[m] else -1
                    trips += last_dir.get(m) == -direction
                    last_dir[m] = direction; cur[m] = x["new_qty"]; accepted += 1
    for c in pending:
        snaps[c] = dict(cur)
    tr = truth_map(dd)
    target = {m: q * tr.get((m, ing), 1.0) for m, q in base.items()}
    outside = [m for m in base if abs(cur[m] - target[m]) > tolerance(target[m], hp)]
    miss = sum(1 for m in outside if tr.get((m, ing), 1.0) != 1.0)
    return dict(제안=accepted, 왕복=trips, 놓침=miss, 망침=len(outside) - miss, final=cur, snaps=snaps, target=target)


def outcome(name, hp, fit=default_fit, weight=0.5):
    """세트 하나(시나리오 7개 × 재료 13개) 합계"""
    rows = []
    for s, (dd, ivs) in dataset(name).items():
        for ing in dd["recipe"]:
            o = online(dd, ivs.get(ing, []), ing, hp, fit=fit)
            rows.append(dict(제안=o["제안"], 왕복=o["왕복"], 놓침=o["놓침"], 망침=o["망침"]))
    t = pd.DataFrame(rows).sum()
    return dict(제안=int(t.제안), 왕복=int(t.왕복), 놓침=int(t.놓침), 망침=int(t.망침),
                비용=float(t.놓침 + t.망침 + weight * t.왕복))
