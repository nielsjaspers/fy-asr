from hashlib import file_digest
from pathlib import Path

from decode import tests
from prepare import prep, read_manifest

root = Path("data/full-dutch")

models = {"published": root / "baseline", "dutch": root / "run/model"}


def datasets():
    return tests() | {"long": read_manifest(prep / "longform_test.jsonl")}


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()
