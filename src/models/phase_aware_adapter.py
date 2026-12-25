"""Proposed Phase-Aware Multi-Scale Gated Residual Adapter (P01) for frozen Triad features."""

from __future__ import annotations

import torch
from torch import nn

STAGE_DIMS: tuple[int, ...] = (48, 96, 192, 384, 768)


class PhaseAwareMultiScaleAdapter(nn.Module):
    """Explicit phase-specific projections, input-conditioned phase/stage gates, and residual bottleneck."""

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
        self.phase_gates = nn.ModuleList(
            [nn.Linear(3 * self.token_dim, 3) for _ in self.stage_dims]
        )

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

        self._init_gates()

    def _init_gates(self) -> None:
        """Zero-initialize gate layers so training begins cleanly at uniform weights."""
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
        """Forward pass over concatenated [ed_stage_0..4, es_stage_0..4] (B, 2976)."""
        ed_all = x[:, : self.phase_dim]
        es_all = x[:, self.phase_dim :]

        stage_tokens: list[torch.Tensor] = []
        phase_gate_list: list[torch.Tensor] = []
        offset = 0
        for s_idx, dim in enumerate(self.stage_dims):
            ed_s = self.stage_norms[s_idx](ed_all[:, offset : offset + dim])
            es_s = self.stage_norms[s_idx](es_all[:, offset : offset + dim])
            diff_s = es_s - ed_s

            p_ed = self.ed_projs[s_idx](ed_s)
            p_es = self.es_projs[s_idx](es_s)
            p_diff = self.diff_projs[s_idx](diff_s)

            g_logits = self.phase_gates[s_idx](torch.cat([p_ed, p_es, p_diff], dim=1))
            w_phase = torch.softmax(g_logits, dim=1)  # (B, 3)
            phase_gate_list.append(w_phase)

            tok_s = 3.0 * (
                w_phase[:, 0:1] * p_ed + w_phase[:, 1:2] * p_es + w_phase[:, 2:3] * p_diff
            )
            stage_tokens.append(tok_s)
            offset += dim

        tokens_cat = torch.cat(stage_tokens, dim=1)
        w_stage = torch.softmax(self.stage_gate(tokens_cat), dim=1)  # (B, 5)

        gated_stages = [
            (float(self.n_stages) * w_stage[:, s_idx : s_idx + 1]) * stage_tokens[s_idx]
            for s_idx in range(self.n_stages)
        ]
        z = torch.cat(gated_stages, dim=1)
        h = z + self.gamma * self.bottleneck(self.post_ln(z))
        logits = self.classifier(h)

        if not return_gates:
            return logits

        gate_info = {
            "phase_gates": torch.stack(phase_gate_list, dim=1),  # (B, 5, 3)
            "stage_gates": w_stage,  # (B, 5)
            "fused_emb": h,
        }
        return logits, gate_info
