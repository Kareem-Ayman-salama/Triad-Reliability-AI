"""Controlled ablations (A01–A03) and unified Phase 9 model factory."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.baselines import count_trainable_parameters
from src.models.phase_aware_adapter import STAGE_DIMS, PhaseAwareMultiScaleAdapter


class A01NoGatingAdapter(nn.Module):
    """Ablation A01: Identical to P01 with learned phase & stage gates fixed uniform."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = STAGE_DIMS,
        token_dim: int = 64,
        bottleneck_dim: int = 120,
        num_classes: int = 3,
        dropout: float = 0.25,
        init_gamma: float = 0.1,
    ) -> None:
        super().__init__()
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.n_stages = len(self.stage_dims)
        self.phase_dim = sum(self.stage_dims)
        self.token_dim = int(token_dim)

        self.stage_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.stage_dims])
        self.ed_projs = nn.ModuleList([nn.Linear(d, self.token_dim) for d in self.stage_dims])
        self.es_projs = nn.ModuleList([nn.Linear(d, self.token_dim) for d in self.stage_dims])
        self.diff_projs = nn.ModuleList([nn.Linear(d, self.token_dim) for d in self.stage_dims])

        fused_dim = self.n_stages * self.token_dim
        self.post_ln = nn.LayerNorm(fused_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(fused_dim, int(bottleneck_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(bottleneck_dim), fused_dim),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.classifier = nn.Linear(fused_dim, int(num_classes))

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ed_all = x[:, : self.phase_dim]
        es_all = x[:, self.phase_dim :]
        stage_tokens: list[torch.Tensor] = []
        offset = 0
        for s_idx, dim in enumerate(self.stage_dims):
            ed_s = self.stage_norms[s_idx](ed_all[:, offset : offset + dim])
            es_s = self.stage_norms[s_idx](es_all[:, offset : offset + dim])
            diff_s = es_s - ed_s
            tok_s = self.ed_projs[s_idx](ed_s) + self.es_projs[s_idx](es_s) + self.diff_projs[s_idx](diff_s)
            stage_tokens.append(tok_s)
            offset += dim

        z = torch.cat(stage_tokens, dim=1)
        h = z + self.gamma * self.bottleneck(self.post_ln(z))
        logits = self.classifier(h)
        if not return_gates:
            return logits
        bsz = x.shape[0]
        return logits, {
            "phase_gates": torch.full((bsz, self.n_stages, 3), 1.0 / 3.0, device=x.device),
            "stage_gates": torch.full((bsz, self.n_stages), 1.0 / self.n_stages, device=x.device),
            "fused_emb": h,
        }


class A02NoDiffAdapter(nn.Module):
    """Ablation A02: Removes explicit ES-ED difference branch (2-way phase gate on ED, ES)."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = STAGE_DIMS,
        token_dim: int = 64,
        bottleneck_dim: int = 120,
        num_classes: int = 3,
        dropout: float = 0.25,
        init_gamma: float = 0.1,
    ) -> None:
        super().__init__()
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.n_stages = len(self.stage_dims)
        self.phase_dim = sum(self.stage_dims)
        self.token_dim = int(token_dim)

        self.stage_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.stage_dims])
        self.ed_projs = nn.ModuleList([nn.Linear(d, self.token_dim) for d in self.stage_dims])
        self.es_projs = nn.ModuleList([nn.Linear(d, self.token_dim) for d in self.stage_dims])
        self.phase_gates = nn.ModuleList([nn.Linear(2 * self.token_dim, 2) for _ in self.stage_dims])

        fused_dim = self.n_stages * self.token_dim
        self.stage_gate = nn.Linear(fused_dim, self.n_stages)
        self.post_ln = nn.LayerNorm(fused_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(fused_dim, int(bottleneck_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(bottleneck_dim), fused_dim),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.classifier = nn.Linear(fused_dim, int(num_classes))

        for gate in self.phase_gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        nn.init.zeros_(self.stage_gate.weight)
        nn.init.zeros_(self.stage_gate.bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ed_all = x[:, : self.phase_dim]
        es_all = x[:, self.phase_dim :]
        stage_tokens: list[torch.Tensor] = []
        phase_gate_list: list[torch.Tensor] = []
        offset = 0
        for s_idx, dim in enumerate(self.stage_dims):
            ed_s = self.stage_norms[s_idx](ed_all[:, offset : offset + dim])
            es_s = self.stage_norms[s_idx](es_all[:, offset : offset + dim])
            p_ed = self.ed_projs[s_idx](ed_s)
            p_es = self.es_projs[s_idx](es_s)
            w_phase = torch.softmax(self.phase_gates[s_idx](torch.cat([p_ed, p_es], dim=1)), dim=1)
            phase_gate_list.append(w_phase)
            tok_s = 2.0 * (w_phase[:, 0:1] * p_ed + w_phase[:, 1:2] * p_es)
            stage_tokens.append(tok_s)
            offset += dim

        tokens_cat = torch.cat(stage_tokens, dim=1)
        w_stage = torch.softmax(self.stage_gate(tokens_cat), dim=1)
        z = torch.cat(
            [(float(self.n_stages) * w_stage[:, i : i + 1]) * stage_tokens[i] for i in range(self.n_stages)],
            dim=1,
        )
        h = z + self.gamma * self.bottleneck(self.post_ln(z))
        logits = self.classifier(h)
        if not return_gates:
            return logits
        return logits, {
            "phase_gates": torch.stack(phase_gate_list, dim=1),
            "stage_gates": w_stage,
            "fused_emb": h,
        }


class A03LastStageOnlyAdapter(nn.Module):
    """Ablation A03: Uses deepest Triad stage (768-d) with 3-way phase gating only."""

    def __init__(
        self,
        stage_dim: int = 768,
        token_dim: int = 64,
        bottleneck_dim: int = 120,
        num_classes: int = 3,
        dropout: float = 0.25,
        init_gamma: float = 0.1,
    ) -> None:
        super().__init__()
        self.stage_dim = int(stage_dim)
        self.token_dim = int(token_dim)
        self.norm = nn.LayerNorm(self.stage_dim)
        self.ed_proj = nn.Linear(self.stage_dim, self.token_dim)
        self.es_proj = nn.Linear(self.stage_dim, self.token_dim)
        self.diff_proj = nn.Linear(self.stage_dim, self.token_dim)
        self.phase_gate = nn.Linear(3 * self.token_dim, 3)

        self.post_ln = nn.LayerNorm(self.token_dim)
        self.bottleneck = nn.Sequential(
            nn.Linear(self.token_dim, int(bottleneck_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(bottleneck_dim), self.token_dim),
        )
        self.gamma = nn.Parameter(torch.tensor(float(init_gamma), dtype=torch.float32))
        self.classifier = nn.Linear(self.token_dim, int(num_classes))

        nn.init.zeros_(self.phase_gate.weight)
        nn.init.zeros_(self.phase_gate.bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_gates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ed_raw = self.norm(x[:, : self.stage_dim])
        es_raw = self.norm(x[:, self.stage_dim :])
        diff_raw = es_raw - ed_raw

        p_ed = self.ed_proj(ed_raw)
        p_es = self.es_proj(es_raw)
        p_diff = self.diff_proj(diff_raw)
        w_phase = torch.softmax(self.phase_gate(torch.cat([p_ed, p_es, p_diff], dim=1)), dim=1)
        z = 3.0 * (w_phase[:, 0:1] * p_ed + w_phase[:, 1:2] * p_es + w_phase[:, 2:3] * p_diff)
        h = z + self.gamma * self.bottleneck(self.post_ln(z))
        logits = self.classifier(h)
        if not return_gates:
            return logits
        return logits, {
            "phase_gates": w_phase.unsqueeze(1),
            "stage_gates": torch.ones((x.shape[0], 1), device=x.device),
            "fused_emb": h,
        }


def extract_phase9_features(archive: dict[str, np.ndarray], model_id: str) -> np.ndarray:
    """Return frozen input tensor aligned to Phase 9 model specification."""
    if model_id in ("P01", "A01", "A02"):
        arr = np.concatenate(
            [
                np.asarray(archive["ed_concat_1488"], dtype=np.float32),
                np.asarray(archive["es_concat_1488"], dtype=np.float32),
            ],
            axis=1,
        )
    elif model_id == "A03":
        arr = np.concatenate(
            [
                np.asarray(archive["ed_stage_4"], dtype=np.float32),
                np.asarray(archive["es_stage_4"], dtype=np.float32),
            ],
            axis=1,
        )
    else:
        raise ValueError(f"Unknown Phase 9 model_id: {model_id!r}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def build_phase9_model(model_id: str, config: dict[str, Any]) -> nn.Module:
    """Construct P01 or ablation A01–A03 and assert exact parameter lock."""
    spec = config["models"][model_id]
    stage_dims = tuple(int(d) for d in config["inputs"]["stage_dims"])
    num_classes = len(config["experiment"]["class_names"])
    token_dim = int(spec["token_dim"])
    bottleneck_dim = int(spec["bottleneck_dim"])
    dropout = float(spec["dropout"])
    init_gamma = float(spec["init_gamma"])

    if model_id == "P01":
        model: nn.Module = PhaseAwareMultiScaleAdapter(
            stage_dims=stage_dims,
            token_dim=token_dim,
            bottleneck_dim=bottleneck_dim,
            num_classes=num_classes,
            dropout=dropout,
            init_gamma=init_gamma,
        )
    elif model_id == "A01":
        model = A01NoGatingAdapter(
            stage_dims=stage_dims,
            token_dim=token_dim,
            bottleneck_dim=bottleneck_dim,
            num_classes=num_classes,
            dropout=dropout,
            init_gamma=init_gamma,
        )
    elif model_id == "A02":
        model = A02NoDiffAdapter(
            stage_dims=stage_dims,
            token_dim=token_dim,
            bottleneck_dim=bottleneck_dim,
            num_classes=num_classes,
            dropout=dropout,
            init_gamma=init_gamma,
        )
    elif model_id == "A03":
        model = A03LastStageOnlyAdapter(
            stage_dim=stage_dims[-1],
            token_dim=token_dim,
            bottleneck_dim=bottleneck_dim,
            num_classes=num_classes,
            dropout=dropout,
            init_gamma=init_gamma,
        )
    else:
        raise ValueError(f"Unsupported Phase 9 model_id: {model_id!r}")

    actual = count_trainable_parameters(model)
    expected = int(spec["expected_trainable_params"])
    if actual != expected:
        raise ValueError(
            f"Phase 9 param count mismatch for {model_id}: expected {expected}, got {actual}"
        )
    return model
