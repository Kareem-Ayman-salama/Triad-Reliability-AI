"""Phase 8 baseline classification models for frozen Triad-SwinB-SimMIM features."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

CLASS_NAMES: tuple[str, ...] = ("NOR", "DCM", "HCM")
LABEL_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
STAGE_DIMS: tuple[int, ...] = (48, 96, 192, 384, 768)


class LayerNormLinear(nn.Module):
    """Single-vector LayerNorm followed by linear classification head (B01, B02, B03)."""

    def __init__(self, in_dim: int, num_classes: int = 3) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.head = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.norm(x))


class MultiScalePhaseLinear(nn.Module):
    """Shared-across-phase per-stage LayerNorm + [ED, ES, ES-ED] linear head (B04)."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = STAGE_DIMS,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.phase_dim = sum(self.stage_dims)
        self.stage_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.stage_dims])
        self.head = nn.Linear(3 * self.phase_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x has shape (B, 2 * 1488) = [ed_stage_0..4, es_stage_0..4].
        ed_all = x[:, : self.phase_dim]
        es_all = x[:, self.phase_dim :]
        tri_parts: list[torch.Tensor] = []
        offset = 0
        for dim, norm in zip(self.stage_dims, self.stage_norms):
            ed_s = norm(ed_all[:, offset : offset + dim])
            es_s = norm(es_all[:, offset : offset + dim])
            diff_s = es_s - ed_s
            tri_parts.extend([ed_s, es_s, diff_s])
            offset += dim
        fused = torch.cat(tri_parts, dim=1)
        return self.head(fused)


class ConventionalMLPClassifier(nn.Module):
    """Parameter-matched 2-hidden-layer GELU MLP baseline without phase gating (B05)."""

    def __init__(
        self,
        in_dim: int = 4464,
        hidden_dim: int = 80,
        num_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_model_features(archive: dict[str, np.ndarray], model_id: str) -> np.ndarray:
    """Select and format exact frozen input representation for a given baseline ID."""
    if model_id == "B01":
        feats = np.asarray(archive["ed_stage_4"], dtype=np.float32)
    elif model_id == "B02":
        feats = np.asarray(archive["es_stage_4"], dtype=np.float32)
    elif model_id == "B03":
        feats = np.concatenate(
            [
                np.asarray(archive["ed_stage_4"], dtype=np.float32),
                np.asarray(archive["es_stage_4"], dtype=np.float32),
            ],
            axis=1,
        )
    elif model_id == "B04":
        feats = np.concatenate(
            [
                np.asarray(archive["ed_concat_1488"], dtype=np.float32),
                np.asarray(archive["es_concat_1488"], dtype=np.float32),
            ],
            axis=1,
        )
    elif model_id == "B05":
        feats = np.asarray(archive["paired_4464"], dtype=np.float32)
    else:
        raise ValueError(f"Unknown baseline model_id: {model_id!r}")
    return np.ascontiguousarray(feats, dtype=np.float32)


def count_trainable_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def build_baseline_model(model_id: str, config: dict[str, Any]) -> nn.Module:
    """Construct baseline classifier and verify its trainable parameter count."""
    models_cfg = config["models"]
    if model_id not in models_cfg:
        raise ValueError(f"Model {model_id!r} missing from Phase 8 config.")
    spec = models_cfg[model_id]
    num_classes = len(config["experiment"]["class_names"])

    if model_id in ("B01", "B02", "B03"):
        model: nn.Module = LayerNormLinear(int(spec["input_dim"]), num_classes=num_classes)
    elif model_id == "B04":
        stage_dims = tuple(int(d) for d in config["inputs"]["stage_dims"])
        model = MultiScalePhaseLinear(stage_dims=stage_dims, num_classes=num_classes)
    elif model_id == "B05":
        model = ConventionalMLPClassifier(
            in_dim=int(spec["input_dim"]),
            hidden_dim=int(spec["hidden_dim"]),
            num_classes=num_classes,
            dropout=float(spec["dropout"]),
        )
    else:
        raise ValueError(f"Unsupported baseline model_id: {model_id!r}")

    actual_params = count_trainable_parameters(model)
    expected_params = int(spec["expected_trainable_params"])
    if actual_params != expected_params:
        raise ValueError(
            f"Model {model_id} trainable param mismatch: expected {expected_params}, got {actual_params}"
        )
    return model
