"""LightGBM classifier pooled across an asset class, with calibrated probabilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold

DEFAULT_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    n_jobs=-1,
)


class GBMModel:
    """Gradient-boosted trees on the technical features plus a symbol category.

    Probabilities are sigmoid-calibrated on out-of-fold predictions (contiguous,
    unshuffled folds), so a 0.6 Buy means roughly 60% of such calls were Buys.
    """

    name = "gbm"

    def __init__(self, calibrate: bool = True, use_symbol: bool = True, **params):
        self.calibrate = calibrate
        self.use_symbol = use_symbol
        self.params = {**DEFAULT_PARAMS, **params}
        self.symbols_: list[str] = []
        self.features_: list[str] = []
        self.model_ = None

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=[c for c in self.features_ if c != "symbol_id"])
        if self.use_symbol:
            sym = X.index.get_level_values("symbol") if "symbol" in X.index.names else None
            if sym is not None:
                known = pd.Index(sym).where(pd.Index(sym).isin(self.symbols_))  # unseen -> NaN
                X["symbol_id"] = pd.Categorical(known, categories=self.symbols_)
            else:
                X["symbol_id"] = pd.Categorical([np.nan] * len(X), categories=self.symbols_)
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBMModel":
        self.features_ = list(X.columns) + (["symbol_id"] if self.use_symbol else [])
        if self.use_symbol and "symbol" in X.index.names:
            self.symbols_ = sorted(X.index.get_level_values("symbol").unique())
        Xp = self._prepare(X)
        base = LGBMClassifier(**self.params)
        if self.calibrate and len(Xp) >= 3000:
            self.model_ = CalibratedClassifierCV(base, method="sigmoid", cv=KFold(3), ensemble=False)
        else:
            self.model_ = base
        self.model_.fit(Xp, np.asarray(y))
        return self

    @property
    def booster(self) -> LGBMClassifier:
        if isinstance(self.model_, CalibratedClassifierCV):
            return self.model_.calibrated_classifiers_[0].estimator
        return self.model_

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.model_.predict_proba(self._prepare(X))
        # Ensure 3 columns even if a class was absent in training.
        out = np.zeros((len(X), 3))
        out[:, self.model_.classes_.astype(int)] = proba
        return out

    def contributions(self, X: pd.DataFrame, cls: int) -> pd.DataFrame:
        """Per-feature contribution (log-odds, uncalibrated) toward class ``cls``."""
        Xp = self._prepare(X)
        raw = self.booster.predict(Xp, pred_contrib=True)
        n_feat = Xp.shape[1]
        classes = list(self.booster.classes_.astype(int))
        k = classes.index(cls)
        block = np.asarray(raw)[:, k * (n_feat + 1) : (k + 1) * (n_feat + 1) - 1]
        return pd.DataFrame(block, index=X.index, columns=Xp.columns)
