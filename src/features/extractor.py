"""Frozen Triad-SwinB-SimMIM C01 multi-scale feature extractor for Phase 7 (M06)."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.data.manifest import compute_file_sha256
from src.features.cache import STAGE_DIMS


def _import_triad_head(project_root: Path):
    triad_dir = (project_root / "third_party" / "Triad").resolve()
    if not triad_dir.is_dir():
        raise FileNotFoundError(f"Missing official Triad directory: {triad_dir}")
    if str(triad_dir) not in sys.path:
        sys.path.insert(0, str(triad_dir))
    from QuickStart import TriadHead  # type: ignore import-not-found

    return TriadHead


def _tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class FrozenTriadExtractor:
    """CPU FP32 wrapper around frozen Triad-SwinB-SimMIM for multi-scale ED/ES extraction."""

    def __init__(self, config: dict[str, Any], *, project_root: str | Path) -> None:
        self.root = Path(project_root).resolve()
        self.config = config
        m_cfg = config["model"]
        if m_cfg.get("freeze_encoder") is not True:
            raise ValueError("Phase 7 requires model.freeze_encoder == True.")

        ckpt_rel = Path(m_cfg["checkpoint_path"])
        self.checkpoint_path = ckpt_rel if ckpt_rel.is_absolute() else (self.root / ckpt_rel)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        expected_sha = str(m_cfg["expected_checkpoint_sha256"]).lower()
        self.checkpoint_sha256 = compute_file_sha256(self.checkpoint_path)
        if self.checkpoint_sha256 != expected_sha:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch: expected {expected_sha}, got {self.checkpoint_sha256}"
            )

        torch.manual_seed(int(config["experiment"]["seed"]))
        TriadHead = _import_triad_head(self.root)
        args = SimpleNamespace(
            spatial_dims=int(m_cfg["spatial_dims"]),
            in_channels=int(m_cfg["in_channels"]),
            feature_size=int(m_cfg["feature_size"]),
            dropout_path_rate=float(m_cfg["dropout_path_rate"]),
            use_checkpoint=bool(m_cfg["use_checkpoint"]),
        )
        self.model = TriadHead(args)
        state_dict = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        strict_load = bool(m_cfg.get("strict_load", True))
        load_msg = str(self.model.load_state_dict(state_dict, strict=strict_load))
        if strict_load and load_msg != "<All keys matched successfully>":
            raise RuntimeError(f"Unexpected strict checkpoint load result: {load_msg}")

        self.load_message = load_msg
        self.model.to("cpu").float().eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.total_parameters = int(sum(p.numel() for p in self.model.parameters()))
        self._initial_param_digests: dict[str, str] = {
            name: _tensor_sha256(param) for name, param in self.model.named_parameters()
        }

    def _to_input_tensor(self, vol_64: np.ndarray) -> torch.Tensor:
        arr = np.asarray(vol_64, dtype=np.float32)
        expected_shape = tuple(int(x) for x in self.config["preprocessing"]["target_shape"])
        if arr.shape != expected_shape:
            raise ValueError(f"Expected preprocessed input shape {expected_shape}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Preprocessed volume contains NaN or Inf before encoder forward.")
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)

    def extract_single_phase(self, vol_64: np.ndarray) -> dict[str, np.ndarray]:
        """Run frozen SwinViT forward pass and global-average pool all 5 resolution stages."""
        x = self._to_input_tensor(vol_64)
        self.model.eval()
        with torch.no_grad():
            hidden_states = self.model.backbone.swinViT(x)
            if len(hidden_states) != 5:
                raise RuntimeError(f"Expected 5 SwinViT stages, got {len(hidden_states)}")
            stages: dict[str, np.ndarray] = {}
            stage_list: list[np.ndarray] = []
            for idx, (enc, exp_dim) in enumerate(zip(hidden_states, STAGE_DIMS)):
                pooled = F.adaptive_avg_pool3d(enc, (1, 1, 1)).view(-1).cpu().numpy().astype(np.float32)
                if pooled.shape != (exp_dim,) or not np.isfinite(pooled).all():
                    raise RuntimeError(f"Invalid pooled output at stage {idx}: shape={pooled.shape}")
                stages[f"stage_{idx}"] = np.ascontiguousarray(pooled, dtype=np.float32)
                stage_list.append(stages[f"stage_{idx}"])
            concat_1488 = np.ascontiguousarray(np.concatenate(stage_list, axis=0), dtype=np.float32)
        stages["concat_1488"] = concat_1488
        return stages

    def extract_patient_ed_es(
        self,
        ed_vol: np.ndarray,
        es_vol: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Extract paired ED, ES, phase-difference (ES - ED), and 4464-d concatenated features."""
        ed_out = self.extract_single_phase(ed_vol)
        es_out = self.extract_single_phase(es_vol)

        ed_concat = ed_out["concat_1488"]
        es_concat = es_out["concat_1488"]
        phase_diff = np.ascontiguousarray((es_concat - ed_concat), dtype=np.float32)
        paired = np.ascontiguousarray(
            np.concatenate([ed_concat, es_concat, phase_diff], axis=0),
            dtype=np.float32,
        )

        features: dict[str, np.ndarray] = {}
        for i in range(5):
            features[f"ed_stage_{i}"] = ed_out[f"stage_{i}"]
            features[f"es_stage_{i}"] = es_out[f"stage_{i}"]
        features["ed_concat_1488"] = ed_concat
        features["es_concat_1488"] = es_concat
        features["phase_diff_1488"] = phase_diff
        features["paired_4464"] = paired

        for key, arr in features.items():
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite feature output in {key}")
        return features

    def verify_pool_matches_triad_head(self, vol_64: np.ndarray) -> float:
        """Verify manual stage pooling matches official TriadHead.forward() within machine precision."""
        x = self._to_input_tensor(vol_64)
        staged = self.extract_single_phase(vol_64)["concat_1488"]
        with torch.no_grad():
            direct = self.model(x).squeeze(0).cpu().numpy().astype(np.float32)
        return float(np.max(np.abs(staged - direct)))

    def verify_frozen_invariance(self) -> dict[str, Any]:
        """Confirm zero trainable parameters, zero gradients, and bit-identical weights."""
        trainable = int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        grad_count = int(sum(1 for p in self.model.parameters() if p.grad is not None))
        changed = [
            name
            for name, param in self.model.named_parameters()
            if _tensor_sha256(param) != self._initial_param_digests[name]
        ]
        if trainable != 0 or grad_count != 0 or changed:
            raise RuntimeError(
                f"Frozen encoder invariance violated: trainable={trainable}, grads={grad_count}, changed={changed[:5]}"
            )
        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": trainable,
            "non_none_grad_count": grad_count,
            "changed_tensors": len(changed),
            "encoder_max_weight_delta": 0.0,
        }
