"""File contracts shared by the local stages. All paths are repository-relative."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

import yaml


PROJECT = Path("ml-pipeline-imdb-movies-review")
SOURCE = PROJECT / "data/imdb_dataset.csv"
DATA = PROJECT / "data/local"
RAW_TRAIN = DATA / "raw/train.csv"
RAW_TEST = DATA / "raw/test.csv"
CLEAN_TRAIN = DATA / "interim/train_processed.csv"
CLEAN_TEST = DATA / "interim/test_processed.csv"
SPLIT = DATA / "raw/split.json"
PREPROCESSING = DATA / "interim/preprocessing.json"
TRAIN = DATA / "processed/train_features.npz"
TEST = DATA / "processed/test_features.npz"
TRAIN_LABELS = DATA / "processed/train_labels.csv"
TEST_LABELS = DATA / "processed/test_labels.csv"
CLASS_MAP = {"negative": 0, "positive": 1}
MODELS = PROJECT / "models/local"
VECTORIZER = MODELS / "vectorizer.pkl"
FEATURES = MODELS / "features.json"
MODEL = MODELS / "model.pkl"
FIT = MODELS / "fit.json"
TRAINING = MODELS / "training.json"
REPORTS = PROJECT / "reports/local"
METRICS = REPORTS / "metrics.json"
MATRIX = REPORTS / "confusion_matrix.json"
CANDIDATE = REPORTS / "candidate.json"
TRAINING_INPUTS = (CLEAN_TRAIN, PREPROCESSING)
EXPORT_INPUTS = (TRAIN, TRAIN_LABELS, VECTORIZER, FEATURES)
EVALUATION_INPUTS = (MODEL, VECTORIZER, FEATURES, FIT, TRAINING, TEST, TEST_LABELS)
CANDIDATE_FILES = (*EVALUATION_INPUTS, METRICS, MATRIX)


class ContractError(ValueError):
    """An actionable diagnostic containing only known contract names."""


def require_files(*paths: Path) -> None:
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ContractError(f"Missing or empty required file: {path}")


def settings(stage: str, **types: type) -> dict:
    path = Path("params.yaml")
    require_files(path)
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeError) as exc:
        raise ContractError("Invalid YAML in params.yaml") from exc
    section = config.get(stage) if isinstance(config, dict) else None
    if not isinstance(section, dict) or set(section) != set(types):
        raise ContractError(f"Expected params.yaml {stage} keys: {', '.join(types)}")
    for key, expected in types.items():
        # A YAML boolean is a Python int subclass but is not a numeric setting.
        if type(section[key]) is not expected:
            raise ContractError(f"Invalid type for {stage}.{key} in params.yaml")
    return section


@contextmanager
def output(path: Path):
    """Only replace a destination after this invocation produced a nonempty file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        yield staged
        require_files(staged)
        staged.replace(path)
    require_files(path)


def write_json(path: Path, record: dict) -> None:
    with output(path) as temp:
        temp.write_text(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")


def read_json(path: Path) -> dict:
    require_files(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ContractError(f"Invalid JSON in {path}") from exc
    if not isinstance(record, dict):
        raise ContractError(f"Expected a JSON object in {path}")
    return record


def sha256(path: Path) -> str:
    require_files(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_digest(value, field: str) -> None:
    if (not isinstance(value, str) or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise ContractError(f"Invalid SHA-256 for {field}")


def hashes(*paths: Path) -> dict[str, str]:
    return {path.name: sha256(path) for path in paths}


def groups_digest(frame) -> str:
    data = json.dumps(sorted(set(frame.group_id)), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def normalization_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parent / "review_text"
    return hashes(*(package / name for name in (
        "__init__.py", "version.py", "adapters.py", "normalization.py", "resources.py"
    )))


def validate_tfidf(params: dict) -> None:
    bounds = params["ngram_range"]
    if (params["max_features"] < 1 or len(bounds) != 2
            or any(type(n) is not int for n in bounds) or not 1 <= bounds[0] <= bounds[1]):
        raise ContractError("Invalid feature_engineering.max_features or ngram_range")


def order_digest(rows, label="sentiment") -> str:
    """Bind source positions, duplicate groups and class IDs in persisted order."""
    required = ["row_id", "group_id", label]
    if rows.empty or not set(required).issubset(rows.columns):
        raise ContractError("Missing row identity or label columns")
    if (rows["row_id"].dtype.kind not in "iu" or (rows["row_id"] < 0).any()
            or not rows["row_id"].is_unique or not rows["row_id"].is_monotonic_increasing
            or rows[label].dtype.kind not in "iu" or set(rows[label]) != {0, 1}
            or not rows["group_id"].astype(str).str.fullmatch("[0-9a-f]{64}").all()):
        raise ContractError("Invalid row order, duplicate groups or binary class labels")
    digest = hashlib.sha256()
    for index, group, target in rows[required].itertuples(index=False, name=None):
        digest.update(f"{index},{group},{target}\n".encode("ascii"))
    return digest.hexdigest()


def read_reviews(path: Path, part: str, metadata: dict):
    """Empty normalized text is valid. Never parse literal reviews like NA as nulls."""
    import pandas as pd

    try:
        expected = metadata["partitions"][part]
        if sha256(path) != metadata["sha256"][path.name]:
            raise ContractError(f"Review checksum mismatch: {path}")
        frame = pd.read_csv(path, keep_default_na=False, skip_blank_lines=False,
                            dtype={"review": str, "group_id": str})
        if ("review" not in frame or len(frame) != expected["rows"]
                or order_digest(frame) != expected["order_sha256"]
                or expected["class_counts"] != {
                    str(i): int((frame.sentiment == i).sum()) for i in (0, 1)
                }):
            raise ContractError(f"Review alignment mismatch: {path}")
    except (KeyError, TypeError) as exc:
        raise ContractError(f"Missing split metadata for {part}") from exc
    return frame


def cli(main) -> None:
    """Keep stack locations, never print raw YAML, credentials or SDK payloads."""
    try:
        main()
    except Exception as exc:
        print("Traceback (most recent call last):", file=sys.stderr)
        for frame in traceback.extract_tb(exc.__traceback__):
            print(f"  {Path(frame.filename).name}:{frame.lineno} in {frame.name}", file=sys.stderr)
        detail = str(exc) if isinstance(exc, ContractError) else "stage failed"
        print(f"{type(exc).__name__}: {detail}", file=sys.stderr)
        raise SystemExit(1) from None
