"""Save and load trained models with their metadata.

Layout: ``artifacts/models/<name>/model.joblib`` + ``metadata.json``. The folder is gitignored;
rebuild it with ``scripts/train_models.py``. Only load model files this project created
(joblib/pickle can execute code).
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import joblib

from packrec.core.settings import REPO_ROOT

MODELS_DIR = REPO_ROOT / "artifacts" / "models"
REQUIRED_KEYS = ("name", "task", "data_origin", "is_validated", "features", "algorithm",
                 "training_data", "evaluation", "domain", "library_versions")


class ModelNotFoundError(FileNotFoundError):
    pass


def library_versions() -> dict[str, str]:
    import numpy
    import pandas
    import sklearn
    import xgboost
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "pandas": pandas.__version__,
            "numpy": numpy.__version__, "joblib": joblib.__version__}


def save_model(pipeline, metadata: dict, models_dir: Path = MODELS_DIR) -> Path:
    missing = [k for k in REQUIRED_KEYS if k not in metadata]
    if missing:
        raise ValueError(f"metadata lacks {missing}")
    if metadata["data_origin"] != "real" and metadata["is_validated"]:
        raise ValueError("a model trained on non-real data can never be marked validated")
    if metadata["data_origin"] == "synthetic" and not metadata["name"].startswith("DEMO-"):
        raise ValueError("synthetic-trained model names must start with 'DEMO-'")
    d = models_dir / metadata["name"]
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, d / "model.joblib")
    (d / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n",
                                     encoding="utf-8")
    return d


def load_model(name: str, models_dir: Path = MODELS_DIR) -> tuple[object, dict]:
    d = models_dir / name
    if not (d / "model.joblib").exists():
        raise ModelNotFoundError(
            f"model {name!r} not found in {models_dir}; run scripts/train_models.py "
            "--mode demo-synthetic")
    metadata = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("name") != name:
        raise ValueError(f"metadata name mismatch in {d}")
    return joblib.load(d / "model.joblib"), metadata
