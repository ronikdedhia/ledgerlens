"""Probability calibration with one interface for both methods.

- ``isotonic``: non-parametric, needs a few hundred positives to be smooth.
- ``sigmoid`` (Platt scaling on the logit): two parameters, the safer
  choice for small datasets such as Berka (~80 defaults).

Both maps are monotone increasing, so a monotone-constrained model stays
monotone after calibration.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class ProbabilityCalibrator:
    def __init__(self, method: str = "isotonic"):
        if method not in ("isotonic", "sigmoid"):
            raise ValueError(f"unknown calibration method {method!r}")
        self.method = method
        self._model = None

    def fit(self, raw_proba, y) -> "ProbabilityCalibrator":
        if self.method == "isotonic":
            self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self._model.fit(np.asarray(raw_proba, dtype=float), np.asarray(y))
        else:
            # Large C ≈ unregularised Platt scaling.
            self._model = LogisticRegression(C=1e4)
            self._model.fit(_logit(raw_proba), np.asarray(y))
            if self._model.coef_[0, 0] <= 0:
                raise ValueError("sigmoid calibration fitted a non-increasing map")
        return self

    def predict(self, raw_proba) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("calibrator is not fitted")
        if self.method == "isotonic":
            out = self._model.predict(np.asarray(raw_proba, dtype=float))
        else:
            out = self._model.predict_proba(_logit(raw_proba))[:, 1]
        return np.clip(out, 0.0, 1.0)
