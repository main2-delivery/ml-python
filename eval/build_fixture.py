"""평가용 가게·메뉴 데이터 만들기 (시드 CSV → eval/fixtures/stores.json)

실행: python eval/build_fixture.py ../backend/db_import
메뉴 CSV 에는 menu_id 가 없어서 평가용 id 를 가게id*100+순번 으로 붙임 (평가는 메뉴 이름으로 채점)
"""
import csv
import json
import sys
from pathlib import Path

# 메뉴가 있는 가게 9곳 (치킨·떡볶이·피자·분식·아이스크림·카페)
STORE_IDS = [
    "2054328658",   # BBQ치킨 을지로입구점
    "19931519",     # BHC치킨 은평이마트점
    "33586041",     # 동대문엽기떡볶이 본점
    "193857374",    # 굽네치킨 염창역점
    "1337850856",   # 피자헛 망우사거리점
    "1621228936",   # 김밥천국 회기점
    "13296339",     # 배스킨라빈스 쌍문
    "20386717",     # 스타벅스 경복궁사거리점
    "1100779962",   # 메가MGC커피 신창시장점
]


def main(src: Path) -> None:
    with open(src / "store.csv", encoding="utf-8-sig") as f:
        names = {r["store_id"]: r["store_name"] for r in csv.DictReader(f)}
    menus: dict[str, list[dict]] = {sid: [] for sid in STORE_IDS}
    with open(src / "menu.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["store_id"] in menus:
                menus[r["store_id"]].append(r)

    out = []
    for sid in STORE_IDS:
        out.append({
            "storeId": int(sid),
            "storeName": names[sid],
            "menus": [
                {"menuId": int(sid) * 100 + i, "menuName": r["menu_name"], "price": int(r["price"]) if r["price"] else None}
                for i, r in enumerate(menus[sid], start=1)
            ],
        })

    dst = Path(__file__).parent / "fixtures" / "stores.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{dst} 저장: 가게 {len(out)}곳, 메뉴 {sum(len(s['menus']) for s in out)}개")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "../backend/db_import"))
