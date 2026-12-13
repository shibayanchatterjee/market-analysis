"""Save and load trained models with their metadata.

Layout: ``models/<asset_class>/h<horizon>/<model>.joblib`` + ``<model>.json``, and
``champion.json`` naming the model that won the out-of-sample comparison.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from market_analysis.models.baseline import TrendMomentumBaseline
from market_analysis.models.gbm import GBMModel

MODELS = {"baseline": TrendMomentumBaseline, "gbm": GBMModel}


class Registry:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _dir(self, asset_class: str, horizon: int) -> Path:
        return self.root / asset_class / f"h{horizon}"

    def save(self, model, asset_class: str, horizon: int, meta: dict) -> Path:
        d = self._dir(asset_class, horizon)
        d.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, d / f"{model.name}.joblib")
        meta = {"model": model.name, "asset_class": asset_class, "horizon": horizon,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **meta}
        (d / f"{model.name}.json").write_text(json.dumps(meta, indent=2, default=str), "utf-8")
        return d / f"{model.name}.joblib"

    def load(self, asset_class: str, horizon: int, name: str | None = None):
        name = name or self.champion(asset_class, horizon)
        path = self._dir(asset_class, horizon) / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"no trained {name!r} model for {asset_class} h{horizon}; run `ma train`")
        return joblib.load(path)

    def meta(self, asset_class: str, horizon: int, name: str) -> dict:
        path = self._dir(asset_class, horizon) / f"{name}.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else {}

    def set_champion(self, asset_class: str, horizon: int, name: str, reason: dict) -> None:
        d = self._dir(asset_class, horizon)
        d.mkdir(parents=True, exist_ok=True)
        (d / "champion.json").write_text(json.dumps({"model": name, **reason}, indent=2, default=str), "utf-8")

    def champion(self, asset_class: str, horizon: int) -> str:
        path = self._dir(asset_class, horizon) / "champion.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))["model"]
        return "baseline"

    def champion_info(self, asset_class: str, horizon: int) -> dict:
        path = self._dir(asset_class, horizon) / "champion.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else {"model": "baseline"}
