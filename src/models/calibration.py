"""Multiclass probability calibration (isotonic, sigmoid, multiclass Platt, temperature) and metrics."""

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss


def compute_multiclass_brier(y_true: np.ndarray, probs: np.ndarray, num_classes: int = 3) -> float:
    """Compute multiclass Brier score (mean squared error across probability vector)."""
    one_hot = np.eye(num_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute top-label Expected Calibration Error (ECE) and per-class ECE."""
    y_int = y_true.astype(int)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_int).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_int)
    for idx in range(n_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        mask = (confidences >= lo) & (confidences <= hi if idx == n_bins - 1 else confidences < hi)
        if np.any(mask):
            acc_bin = float(np.mean(accuracies[mask]))
            conf_bin = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(acc_bin - conf_bin)

    per_class_ece: dict[int, float] = {}
    for cls_idx in range(probs.shape[1]):
        cls_probs = probs[:, cls_idx]
        cls_true = (y_int == cls_idx).astype(float)
        c_ece = 0.0
        for idx in range(n_bins):
            lo, hi = bin_edges[idx], bin_edges[idx + 1]
            mask = (cls_probs >= lo) & (cls_probs <= hi if idx == n_bins - 1 else cls_probs < hi)
            if np.any(mask):
                c_ece += (np.sum(mask) / n) * abs(float(np.mean(cls_true[mask])) - float(np.mean(cls_probs[mask])))
        per_class_ece[cls_idx] = round(float(c_ece), 5)

    return {
        "ece": round(float(ece), 5),
        "per_class_ece": per_class_ece,
    }


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    """Convert simplex probabilities to centered log-probabilities (logits)."""
    clipped = np.clip(probs, 1e-6, 1.0)
    log_p = np.log(clipped)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


class MulticlassProbabilityCalibrator:
    """Multiclass probability calibrator supporting isotonic, sigmoid, platt_multiclass, and temperature."""

    SUPPORTED_METHODS = ("sigmoid", "isotonic", "platt_multiclass", "temperature")

    def __init__(self, method: str = "sigmoid") -> None:
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(f"Unsupported calibration method: {method}")
        self.method = method
        self.calibrators: list[Any] = []
        self.multiclass_lr: LogisticRegression | None = None
        self.temperature: float = 1.0
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "MulticlassProbabilityCalibrator":
        """Fit calibrator on a chronological calibration set."""
        self.calibrators = []
        self.multiclass_lr = None
        self.temperature = 1.0
        y_int = y_true.astype(int)

        if self.method == "temperature":
            logits = _probs_to_logits(probs)

            def _nll(temp: float) -> float:
                scaled = softmax(logits / temp, axis=1)
                return float(log_loss(y_int, scaled, labels=[0, 1, 2]))

            opt = minimize_scalar(_nll, bounds=(0.1, 10.0), method="bounded")
            self.temperature = float(opt.x)
            self.is_fitted = True
            return self

        if self.method == "platt_multiclass":
            logits = _probs_to_logits(probs)
            if len(np.unique(y_int)) >= 2:
                lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
                lr.fit(logits, y_int)
                self.multiclass_lr = lr
            self.is_fitted = True
            return self

        for cls_idx in range(probs.shape[1]):
            y_bin = (y_int == cls_idx).astype(int)
            p_cls = probs[:, cls_idx]
            if len(np.unique(y_bin)) < 2:
                self.calibrators.append(None)
                continue
            if self.method == "sigmoid":
                lr = LogisticRegression(C=1.0, solver="lbfgs")
                lr.fit(p_cls.reshape(-1, 1), y_bin)
                self.calibrators.append(lr)
            else:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                iso.fit(p_cls, y_bin)
                self.calibrators.append(iso)
        self.is_fitted = True
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        """Apply fitted calibrator and return valid simplex probabilities."""
        if not self.is_fitted:
            return probs

        if self.method == "temperature":
            logits = _probs_to_logits(probs)
            return softmax(logits / self.temperature, axis=1)

        if self.method == "platt_multiclass":
            if self.multiclass_lr is None:
                return probs
            logits = _probs_to_logits(probs)
            raw_cal = self.multiclass_lr.predict_proba(logits)
            # Align columns if a class was absent in calibration fit
            if raw_cal.shape[1] == probs.shape[1]:
                return raw_cal
            out = np.full_like(probs, 1e-6, dtype=float)
            for idx, cls_val in enumerate(self.multiclass_lr.classes_):
                out[:, int(cls_val)] = raw_cal[:, idx]
            return out / out.sum(axis=1, keepdims=True)

        calibrated = np.zeros_like(probs, dtype=float)
        for cls_idx, cal in enumerate(self.calibrators):
            if cal is None:
                calibrated[:, cls_idx] = probs[:, cls_idx]
            elif self.method == "sigmoid":
                calibrated[:, cls_idx] = cal.predict_proba(probs[:, cls_idx].reshape(-1, 1))[:, 1]
            else:
                calibrated[:, cls_idx] = cal.transform(probs[:, cls_idx])

        calibrated = np.clip(calibrated, 1e-6, 1.0)
        row_sums = calibrated.sum(axis=1, keepdims=True)
        return calibrated / row_sums


def evaluate_calibration(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    """Return multiclass log loss, Brier score, and ECE metrics."""
    ece_stats = compute_ece(y_true, probs)
    return {
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1, 2])), 5),
        "brier_score": round(compute_multiclass_brier(y_true, probs), 5),
        "ece": ece_stats["ece"],
        "per_class_ece": ece_stats["per_class_ece"],
    }
