"""튜닝·검증·시험에 쓴 데이터 세트 정의 + 생성 (DUDU-65)

같은 시드면 몇 번을 만들어도 똑같은 데이터가 나온다 (원본 CSV 는 세트당 약 17MB 라 저장소에 넣지 않고 이걸로 다시 만든다).

세트 한 벌 = 시나리오 7개 × 1년. 시드가 다르면 같은 가게의 다른 1년, 실사 정확도는 가게 성격.
  보통 가게   : 실사 오차 1%,   손 차이 4%
  거친 가게   : 실사 오차 2%,   손 차이 6%
  꼼꼼한 가게 : 실사 오차 0.5%, 손 차이 2%

실행 (ml-python 폴더에서)
  python eval/stock_correction/datasets.py            모든 세트 (튜닝 5 + 검증 4 + 시험 2, 약 3분)
  python eval/stock_correction/datasets.py test       시험 세트만
결과: eval/results/stock_correction_<이름>/<시나리오>/  (git 에 올라가지 않음)
"""
import sys
from datetime import date
from pathlib import Path

import simulate as sim

NORMAL = {"count_sd": 0.01, "portion_sd": 0.04}
ROUGH = {"count_sd": 0.02, "portion_sd": 0.06}
CAREFUL = {"count_sd": 0.005, "portion_sd": 0.02}

# (이름, 시드, 실사 정확도)
SETS = {
    "tune": [("tune_s1", 1, NORMAL), ("tune_s2", 2, NORMAL), ("tune_s3", 3, NORMAL),
             ("tune_r4", 4, ROUGH), ("tune_c5", 5, CAREFUL)],
    "val": [("seed42", 42, NORMAL), ("seed7", 7, NORMAL), ("seed123", 123, NORMAL), ("rough99", 99, ROUGH)],
    "test": [("test_s2026", 2026, NORMAL), ("test_r2027", 2027, ROUGH)],
}
RESULTS = Path(__file__).resolve().parent.parent / "results"


def path_of(name: str) -> Path:
    return RESULTS / f"stock_correction_{name}"


def generate(name: str, seed: int, noise: dict, days: int = 365) -> Path:
    sim.OUT = path_of(name)
    sim.DEFAULTS.update(NORMAL)
    sim.DEFAULTS.update(noise)
    for scenario in sim.SCENARIOS:
        s = sim.Simulator(scenario, days, seed, date(2026, 1, 1))
        s.run()
        s.save()
    return sim.OUT


def main():
    groups = sys.argv[1:] or list(SETS)
    for group in groups:
        for name, seed, noise in SETS[group]:
            out = generate(name, seed, noise)
            print(f"[{group}] {name} (시드 {seed}, 실사 {noise['count_sd']:.1%}, 손 {noise['portion_sd']:.0%}) → {out}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
