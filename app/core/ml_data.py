from functools import lru_cache
from pathlib import Path
from typing import Protocol

from app.core.config import get_settings


# 서버끼리 주고받는 CSV 저장소 (DUDU-130)
# owner-server 가 매일 학습·예측용 CSV 를 올리고, 여기서 읽어 학습한 뒤 결과 CSV 를 다시 올림
# 배포 = S3 버킷 (EC2 IAM 역할로 접근, 키를 .env 에 두지 않음) / 개발 = 내 PC 폴더 (같은 키 경로)
class MlDataStore(Protocol):
    def read_text(self, key: str) -> str: ...

    def write_text(self, key: str, text: str) -> None: ...

    def write_bytes(self, key: str, data: bytes) -> None: ...


class LocalStore:
    def __init__(self, root: str):
        self.root = Path(root).expanduser().resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:   # "../" 같은 키로 폴더 밖을 못 읽게
            raise ValueError("BAD_KEY")
        return path

    def read_text(self, key: str) -> str:
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(key)
        return path.read_text(encoding="utf-8")

    def write_text(self, key: str, text: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def write_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


class S3Store:
    def __init__(self, bucket: str, region: str, client=None):
        if not bucket:
            raise ValueError("ML_DATA_BUCKET 이 비어 있음")
        if client is None:
            import boto3   # local 만 쓰는 개발 PC 에선 boto3 를 안 불러도 되게

            client = boto3.client("s3", region_name=region)
        self.bucket = bucket
        self.client = client

    def read_text(self, key: str) -> str:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()
        except self.client.exceptions.NoSuchKey as error:
            raise FileNotFoundError(key) from error
        return body.decode("utf-8")

    def write_text(self, key: str, text: str) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=text.encode("utf-8"),
                               ContentType="text/csv; charset=utf-8")

    def write_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="application/octet-stream")


@lru_cache
def get_store() -> MlDataStore:
    settings = get_settings()
    if settings.ml_data_store == "s3":
        return S3Store(settings.ml_data_bucket, settings.aws_region)
    return LocalStore(settings.ml_data_dir)
