"""Validation-only Temperature Scaling (R01), reliability bins, and multiplicity helpers."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return (exps / np.sum(exps, axis=1, keepdims=True)).astype(np.float64)


class TemperatureScaler:
    """Post-hoc single-scalar temperature scaling fitted strictly on permitted validation logits."""

    def __init__(self, min_temp: float = 0.05, max_temp: float = 10.0) -> None:
        self.min_temp = float(min_temp)
        self.max_temp = float(max_temp)
        self.temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        """Fit T > 0 via L-BFGS minimizing unweighted cross-entropy NLL on validation logits."""
        logits_arr = np.asarray(val_logits, dtype=np.float32)
        labels_arr = np.asarray(val_labels, dtype=np.int64)
        if logits_arr.ndim != 2 or len(logits_arr) != len(labels_arr) or len(logits_arr) < 2:
            raise ValueError("Invalid validation logits/labels for TemperatureScaler.fit")
        if not np.isfinite(logits_arr).all():
            raise ValueError("Validation logits contain NaN or Inf.")

        logits_t = torch.from_numpy(np.ascontiguousarray(logits_arr))
        labels_t = torch.from_numpy(np.ascontiguousarray(labels_arr))
        log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

        def closure():
            optimizer.zero_grad()
            temp = torch.clamp(torch.exp(log_t), min=self.min_temp, max=self.max_temp)
            loss = F.cross_entropy(logits_t / temp, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        fitted = float(torch.clamp(torch.exp(log_t.detach()), min=self.min_temp, max=self.max_temp).item())
        if not np.isfinite(fitted) or fitted <= 0.0:
            raise RuntimeError(f"Invalid fitted temperature: {fitted}")
        self.temperature = fitted
        return fitted

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Scale logits by fitted temperature and return softmax probabilities."""
        return _softmax_np(np.asarray(logits, dtype=np.float64) / float(self.temperature))


def compute_reliability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> dict[str, list[float | int]]:
    """Compute per-bin confidence, empirical accuracy, and counts for reliability diagrams."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    conf = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)

    centers: list[float] = []
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    bin_counts: list[int] = []
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        centers.append(float((lo + hi) / 2.0))
        bin_counts.append(cnt)
        if cnt > 0:
            bin_accs.append(float(correct[mask].mean()))
            bin_confs.append(float(conf[mask].mean()))
        else:
            bin_accs.append(float("nan"))
            bin_confs.append(float("nan"))
    return {
        "bin_centers": centers,
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_counts": bin_counts,
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down procedure preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: float(pair[1]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = float(p_val) * float(m - rank)
        running_max = max(running_max, min(1.0, scaled))
        adjusted[orig_idx] = running_max
    return adjusted
