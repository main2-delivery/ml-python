"""재학습으로 바뀐 모델을 파일로 남겨 ml-python 을 다시 켜도 이어 쓰게 한다.

models/versions/{version}.json(보정층 파일 목록) + {version}_r{n}_p50/p75.txt + active_{source}.txt(지금 버전 이름).
원본 모델(models/lightgbm_*.txt)은 건드리지 않는다. 저장 폴더는 COOKING_MODEL_STORE 로 바꿀 수 있다.
"""
import json
import os
from pathlib import Path

from .predictor import MODEL_DIR, ModelPair, load_model


def store_dir() -> Path:
    return Path(os.environ.get("COOKING_MODEL_STORE", MODEL_DIR / "versions"))


def save(pair: ModelPair, source: str, directory: Path | None = None):
    directory = directory or store_dir()
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for n, layer in enumerate(pair.residuals):
        names = []
        for name, model in zip(("p50", "p75"), layer):
            path = directory / f"{pair.version}_r{n}_{name}.txt"
            path.write_text(model.model_to_string(), encoding="utf-8")
            names.append(path.name)
        files.append(names)
    (directory / f"{pair.version}.json").write_text(json.dumps({"version": pair.version, "residuals": files}),
                                                    encoding="utf-8")
    # 파일을 다 쓴 뒤에 가리키는 이름을 바꾼다 (중간에 꺼져도 이전 버전을 읽음)
    pointer = directory / f"active_{source}.txt"
    temp = pointer.with_suffix(".tmp")
    temp.write_text(pair.version, encoding="utf-8")
    temp.replace(pointer)


def load_active(source: str, original: ModelPair, directory: Path | None = None) -> ModelPair:
    directory = directory or store_dir()
    pointer = directory / f"active_{source}.txt"
    if not pointer.is_file():
        return original
    try:
        version = pointer.read_text(encoding="utf-8").strip()
        meta = json.loads((directory / f"{version}.json").read_text(encoding="utf-8"))
        layers = tuple(tuple(load_model(directory / name)[0] for name in names) for names in meta["residuals"])
        return ModelPair(version, original.p50, original.p75, layers)
    except (OSError, ValueError, KeyError):
        # 저장본이 깨졌으면 원본으로 시작 (예측은 계속)
        return original
