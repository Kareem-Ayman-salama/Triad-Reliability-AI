"""Stage E — Evidence-Driven Controlled Proposed Architectures (P02, P03) and Matched Controls.

P02: Shared-Projection Low-Rank Symmetric/Antisymmetric Phase Adapter (C01 4464-d input).
  - Enforces exact weight sharing between ED and ES per-stage projectors W_s: R^{d_s} -> R^{r_s}.
  - Decomposes cardiac state into orthogonal static anatomy m = 0.5*(z_ED + z_ES),
    systolic motion d = z_ES - z_ED, and scale-invariant per-stage cosine + relative norm change.
  - Compact parameter footprint (~55K params) to combat small-N (N_tr <= 117) overfitting.
  - Paired with matched-capacity C01 Low-Rank MLP control (B05_Matched_P02).

P03: Multi-Statistic Shared-Phase Cardiac-ROI Adapter (evaluated on best Stage C representation).
  - Applies shared-phase stage projection across GAP (+ optional GMP/SpatialStd) statistics
    extracted from the mask-free 160 mm cardiac ROI (C04/C05) or C02, followed by symmetric/
    antisymmetric phase fusion + residual bottleneck.
  - Paired with matched-input, matched-capacity MLP control (Control_MLP_StageC) on the exact
    same Stage C feature tensor.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.evaluation.calibration import TemperatureScaler
from src.evaluation.metrics import CLASS_NAMES, compute_classification_and_calibration_metrics
from src.features.cache import STAGE_DIMS

STAGE_OFFSETS = (0, 48, 144, 336, 720, 1488)
P02_STAGE_BOTTLENECKS = (8, 12, 16, 24, 32)  # sum = 92 per phase


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


class P02SharedPhaseLowRankAdapter(nn.Module):
    """P02: Shared-weight per-stage ED/ES projector + symmetric/antisymmetric + invariant contraction head."""

    def __init__(
        self,
        stage_dims: tuple[int, ...] = STAGE_DIMS,
        bottlenecks: tuple[int, ...] = P02_STAGE_BOTTLENECKS,
        hidden_dim: int = 64,
        dropout: float = 0.45,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.stage_dims = tuple(int(d) for d in stage_dims)
        self.bottlenecks = tuple(int(b) for b in bottlenecks)
        self.stage_norms = nn.ModuleList([nn.LayerNorm(d) for d in self.stage_dims])
        self.stage_projs = nn.ModuleList([nn.Linear(d, b) for d, b in zip(self.stage_dims, self.bottlenecks)])
        z_dim = sum(self.bottlenecks)
        # Inputs: mean anatomy m (z_dim) + contraction diff d (z_dim) + 2*5 stage invariants (10)
        fused_in = 2 * z_dim + 2 * len(self.stage_dims)
        self.in_norm = nn.LayerNorm(fused_in)
        self.fc1 = nn.Linear(fused_in, hidden_dim)
        self.res_proj = nn.Linear(fused_in, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def _split_ed_es(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Accepts either 2976-d [ED, ES] or 4464-d [ED, ES, ES-ED]
        ed = x[:, :1488]
        es = x[:, 1488:2976]
        return ed, es

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ed, es = self._split_ed_es(x)
        z_ed_list, z_es_list, inv_list = [], [], []
        offset = 0
        for d, norm, proj in zip(self.stage_dims, self.stage_norms, self.stage_projs):
            e_d = norm(ed[:, offset : offset + d])
            e_s = norm(es[:, offset : offset + d])
            z_d = F.gelu(proj(e_d))
            z_s = F.gelu(proj(e_s))
            z_ed_list.append(z_d)
            z_es_list.append(z_s)
            cos = F.cosine_similarity(z_d, z_s, dim=1, eps=1e-6).unsqueeze(1)
            rel_diff = (torch.norm(z_s - z_d, dim=1, keepdim=True) / (torch.norm(z_d, dim=1, keepdim=True) + 1e-6))
            inv_list.append(cos)
            inv_list.append(rel_diff)
            offset += d

        z_ed = torch.cat(z_ed_list, dim=1)
        z_es = torch.cat(z_es_list, dim=1)
        sym = 0.5 * (z_ed + z_es)
        anti = z_es - z_ed
        fused = self.in_norm(torch.cat([sym, anti] + inv_list, dim=1))
        h = self.drop(F.gelu(self.fc1(fused))) + 0.25 * self.res_proj(fused)
        return self.classifier(self.out_norm(h))


class MatchedCapacityMLP(nn.Module):
    """Capacity-matched conventional 2-layer MLP control without phase weight sharing or decomposition."""

    def __init__(self, in_dim: int, hidden1: int, hidden2: int = 32, dropout: float = 0.45, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class P03MultiStatSharedPhaseAdapter(nn.Module):
    """P03: Multi-Statistic (GAP + GMP + optional Std) Shared-Phase Adapter for Cardiac-ROI Stage C features.

    Expects concatenated blocks of 4464-d per statistic ([ED_1488, ES_1488, Diff_1488] * n_stats).
    Applies per-statistic shared-phase low-rank projection + learned scalar statistic weights
    (only n_stats scalars — low variance!) + symmetric/antisymmetric residual classifier.
    """

    def __init__(
        self,
        n_stats: int = 2,
        bottlenecks: tuple[int, ...] = (6, 8, 12, 16, 24),
        hidden_dim: int = 64,
        dropout: float = 0.50,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.n_stats = int(n_stats)
        self.stage_dims = STAGE_DIMS
        self.bottlenecks = tuple(int(b) for b in bottlenecks)
        self.stat_norms = nn.ModuleList(
            [nn.ModuleList([nn.LayerNorm(d) for d in self.stage_dims]) for _ in range(self.n_stats)]
        )
        self.stat_projs = nn.ModuleList(
            [nn.ModuleList([nn.Linear(d, b) for d, b in zip(self.stage_dims, self.bottlenecks)]) for _ in range(self.n_stats)]
        )
        # Learnable global importance weight over pooling statistics (softmax-normalized, n_stats params)
        self.stat_logits = nn.Parameter(torch.zeros(self.n_stats, dtype=torch.float32))
        z_dim = sum(self.bottlenecks)
        fused_in = self.n_stats * (2 * z_dim + 2 * len(self.stage_dims))
        self.in_norm = nn.LayerNorm(fused_in)
        self.fc1 = nn.Linear(fused_in, hidden_dim)
        self.res_proj = nn.Linear(fused_in, hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.stat_logits, dim=0) * float(self.n_stats)
        blocks = []
        for s_idx in range(self.n_stats):
            base = s_idx * 4464
            ed = x[:, base : base + 1488]
            es = x[:, base + 1488 : base + 2976]
            z_ed_l, z_es_l, inv_l = [], [], []
            off = 0
            for d, norm, proj in zip(self.stage_dims, self.stat_norms[s_idx], self.stat_projs[s_idx]):
                e_d = norm(ed[:, off : off + d])
                e_s = norm(es[:, off : off + d])
                z_d = F.gelu(proj(e_d))
                z_s = F.gelu(proj(e_s))
                z_ed_l.append(z_d)
                z_es_l.append(z_s)
                inv_l.append(F.cosine_similarity(z_d, z_s, dim=1, eps=1e-6).unsqueeze(1))
                inv_l.append(torch.norm(z_s - z_d, dim=1, keepdim=True) / (torch.norm(z_d, dim=1, keepdim=True) + 1e-6))
                off += d
            z_ed = torch.cat(z_ed_l, dim=1)
            z_es = torch.cat(z_es_l, dim=1)
            blk = torch.cat([0.5 * (z_ed + z_es), z_es - z_ed] + inv_l, dim=1) * w[s_idx]
            blocks.append(blk)

        fused = self.in_norm(torch.cat(blocks, dim=1))
        h = self.drop(F.gelu(self.fc1(fused))) + 0.25 * self.res_proj(fused)
        return self.classifier(self.out_norm(h))


def _fit_torch_model(
    model_factory,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray | None,
    *,
    lr: float,
    weight_decay: float,
    dropout: float,
    label_smoothing: float,
    seed: int,
    max_epochs: int = 100,
    patience: int = 15,
) -> tuple[nn.Module, np.ndarray, int]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = model_factory(dropout=dropout)
    counts = np.bincount(y_tr, minlength=3).astype(np.float32)
    cls_w = torch.tensor(len(y_tr) / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=cls_w, label_smoothing=label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64))
    xv = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32))

    best_loss = float("inf")
    best_ep = max_epochs
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        opt.zero_grad()
        loss = crit(model(xt), yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        if y_va is not None:
            model.eval()
            with torch.no_grad():
                v_loss = float(crit(model(xv), torch.from_numpy(y_va.astype(np.int64))).item())
            if v_loss < best_loss - 1e-4:
                best_loss = v_loss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(xv).cpu().numpy().astype(np.float64)
    return model, logits, best_ep


def run_controlled_nested_cv_model(
    model_id: str,
    model_factory,
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    pids: np.ndarray,
    *,
    hp_grid: list[dict[str, Any]],
    seeds: tuple[int, ...] = (42, 101, 2026),
    ckpt_dir: Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Run leak-free 4-outer-fold x 3-seed nested CV with inner-OOF TemperatureScaler & checkpoint saving."""
    n = len(y)
    t0 = time.perf_counter()
    sample_m = model_factory(dropout=hp_grid[0]["dropout"])
    n_params = count_trainable_parameters(sample_m)

    seed_raw_probs: list[np.ndarray] = []
    seed_cal_probs: list[np.ndarray] = []
    seed_logits: list[np.ndarray] = []
    oof_rows: list[dict[str, Any]] = []
    all_temps: list[float] = []

    if ckpt_dir is not None:
        (ckpt_dir / model_id).mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        oof_lg = np.zeros((n, 3), dtype=np.float64)
        oof_pr = np.zeros((n, 3), dtype=np.float64)
        oof_pc = np.zeros((n, 3), dtype=np.float64)

        for f in range(4):
            tr = folds != f
            va = folds == f
            X_tr, y_tr, X_va = X[tr], y[tr], X[va]
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + f)

            best_hp, best_bacc, best_ep, best_in_lg = hp_grid[0], -1.0, 40, None
            for hp in hp_grid:
                in_lg = np.zeros((len(y_tr), 3), dtype=np.float64)
                eps = []
                for itr, iva in skf.split(X_tr, y_tr):
                    sc = StandardScaler()
                    _, lg_i, ep_i = _fit_torch_model(
                        model_factory,
                        sc.fit_transform(X_tr[itr]),
                        y_tr[itr],
                        sc.transform(X_tr[iva]),
                        y_tr[iva],
                        lr=float(hp["lr"]),
                        weight_decay=float(hp["weight_decay"]),
                        dropout=float(hp["dropout"]),
                        label_smoothing=float(hp.get("label_smoothing", 0.0)),
                        seed=seed + f * 17,
                    )
                    in_lg[iva] = lg_i
                    eps.append(ep_i)
                sc_b = float(balanced_accuracy_score(y_tr, np.argmax(in_lg, axis=1)))
                if sc_b > best_bacc:
                    best_bacc = sc_b
                    best_hp = hp
                    best_ep = max(12, int(round(float(np.mean(eps)))))
                    best_in_lg = in_lg

            ts = TemperatureScaler(min_temp=0.05, max_temp=10.0)
            t_star = float(ts.fit(best_in_lg, y_tr))
            all_temps.append(t_star)

            sc_o = StandardScaler()
            X_tr_s = sc_o.fit_transform(X_tr)
            X_va_s = sc_o.transform(X_va)
            model_o, lg_va, _ = _fit_torch_model(
                model_factory,
                X_tr_s,
                y_tr,
                X_va_s,
                None,
                lr=float(best_hp["lr"]),
                weight_decay=float(best_hp["weight_decay"]),
                dropout=float(best_hp["dropout"]),
                label_smoothing=float(best_hp.get("label_smoothing", 0.0)),
                seed=seed + f * 17,
                max_epochs=best_ep,
            )
            e = np.exp(lg_va - np.max(lg_va, axis=1, keepdims=True))
            pr_va = e / np.sum(e, axis=1, keepdims=True)
            pc_va = ts.predict_proba(lg_va)

            oof_lg[va] = lg_va
            oof_pr[va] = pr_va
            oof_pc[va] = pc_va

            if ckpt_dir is not None:
                torch.save(
                    {
                        "model_id": model_id,
                        "fold_id": f,
                        "seed": seed,
                        "n_params": n_params,
                        "best_hp": best_hp,
                        "best_ep": best_ep,
                        "temperature": t_star,
                        "scaler_mean": sc_o.mean_.astype(np.float32),
                        "scaler_scale": sc_o.scale_.astype(np.float32),
                        "state_dict": model_o.state_dict(),
                    },
                    ckpt_dir / model_id / f"fold{f}_seed{seed}.pt",
                )

        seed_logits.append(oof_lg)
        seed_raw_probs.append(oof_pr)
        seed_cal_probs.append(oof_pc)
        for i in range(n):
            oof_rows.append(
                {
                    "patient_id": str(pids[i]),
                    "fold_id": int(folds[i]),
                    "seed": int(seed),
                    "model_id": model_id,
                    "true_label": CLASS_NAMES[int(y[i])],
                    "predicted_label": CLASS_NAMES[int(np.argmax(oof_pr[i]))],
                    "logit_NOR": float(oof_lg[i, 0]),
                    "logit_DCM": float(oof_lg[i, 1]),
                    "logit_HCM": float(oof_lg[i, 2]),
                    "probability_NOR": float(oof_pr[i, 0]),
                    "probability_DCM": float(oof_pr[i, 1]),
                    "probability_HCM": float(oof_pr[i, 2]),
                    "probability_cal_NOR": float(oof_pc[i, 0]),
                    "probability_cal_DCM": float(oof_pc[i, 1]),
                    "probability_cal_HCM": float(oof_pc[i, 2]),
                }
            )

    ens_raw = np.mean(seed_raw_probs, axis=0)
    ens_cal = np.mean(seed_cal_probs, axis=0)
    per_seed_m = [compute_classification_and_calibration_metrics(y, p) for p in seed_raw_probs]
    m_ens_raw = compute_classification_and_calibration_metrics(y, ens_raw)
    m_ens_cal = compute_classification_and_calibration_metrics(y, ens_cal)

    summary = {
        "model_id": model_id,
        "input_dim": int(X.shape[1]),
        "trainable_params": int(n_params),
        "n_seeds": len(seeds),
        "mean_seed_bacc": round(float(np.mean([m["balanced_accuracy"] for m in per_seed_m])), 6),
        "std_seed_bacc": round(float(np.std([m["balanced_accuracy"] for m in per_seed_m])), 6),
        "mean_seed_macro_f1": round(float(np.mean([m["macro_f1"] for m in per_seed_m])), 6),
        "mean_seed_auroc": round(float(np.mean([m["macro_auroc"] for m in per_seed_m])), 6),
        "ens_balanced_accuracy": round(float(m_ens_raw["balanced_accuracy"]), 6),
        "ens_macro_f1": round(float(m_ens_raw["macro_f1"]), 6),
        "ens_macro_auroc": round(float(m_ens_raw["macro_auroc"]), 6),
        "ens_nll_uncal": round(float(m_ens_raw["nll"]), 6),
        "ens_brier_uncal": round(float(m_ens_raw["brier_score"]), 6),
        "ens_ece_uncal": round(float(m_ens_raw["ece"]), 6),
        "ens_nll_cal": round(float(m_ens_cal["nll"]), 6),
        "ens_brier_cal": round(float(m_ens_cal["brier_score"]), 6),
        "ens_ece_cal": round(float(m_ens_cal["ece"]), 6),
        "mean_temperature": round(float(np.mean(all_temps)), 5),
        "f1_NOR": round(float(m_ens_raw["per_class"]["NOR"]["f1_score"]), 6),
        "f1_DCM": round(float(m_ens_raw["per_class"]["DCM"]["f1_score"]), 6),
        "f1_HCM": round(float(m_ens_raw["per_class"]["HCM"]["f1_score"]), 6),
        "runtime_sec": round(time.perf_counter() - t0, 2),
    }
    return summary, oof_rows, ens_raw, ens_cal
