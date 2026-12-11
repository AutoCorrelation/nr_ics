"""Knowledge Distillation (KD) Loss Functions for 5G NR Channel Estimation.

Paper Grounding:
    Jianping Gou, Baosheng Yu, Stephen J. Maybank, and Dacheng Tao,
    "Knowledge Distillation: A Survey,"
    International Journal of Computer Vision (IJCV), 2021
    (arXiv:2006.05525v7, local PDF: ``docs/Knowledge Distillation A Survey.pdf``).

    - Sec. 2.1 Eq. (1) — Response-Based KD for regression:
      ``L_ResD(H_S, H_true, H_T) = (1 - alpha) * MSE(H_S, H_true)
                                   + alpha * MSE(H_S, H_T)``
    - Sec. 2.2 Eq. (4) & Table 1 — Feature-Based KD (FitNets, Romero et al. 2015):
      ``L_FeaD(Phi_s(f_s), f_t) = MSE(Phi_s(f_s), f_t)`` weighted by ``beta``.
    - Sec. 3.1 Fig. 8 — Offline Distillation:
      Teacher outputs ``H_T`` and features ``f_t`` are always detached so no
      gradients propagate back into the frozen pre-trained Teacher.
    - Sec. 5.3 Table 4 & Fig. 12 — Cross-Modal / Privileged-Information KD:
      Supports distilling a 398-RE Teacher into a 144-RE Student because both
      produce aligned ``[B, 2, 240, 4]`` channel estimates and ``[B, 48, 128]``
      patch representations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResponseKDLoss(nn.Module):
    """Response-Based KD loss for channel estimation regression (Gou et al., IJCV 2021 Sec. 2.1 Eq. 1).

    Computes:
        ``L_ResD = (1 - alpha) * MSE(H_S, H_true) + alpha * MSE(H_S, stop_grad(H_T))``

    When ``alpha == 0.0`` or ``h_t is None``, reduces strictly to standard
    supervised MSE against ``h_true``.
    """

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        self.alpha = float(alpha)

    def forward(
        self,
        h_s: torch.Tensor,
        h_true: torch.Tensor,
        h_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if h_s.shape != h_true.shape:
            raise ValueError(
                f"Shape mismatch: h_s {tuple(h_s.shape)} vs h_true {tuple(h_true.shape)}"
            )

        loss_gt = F.mse_loss(h_s, h_true)

        if self.alpha == 0.0 or h_t is None:
            gt_val = float(loss_gt.detach().item())
            return loss_gt, {
                "loss_total": gt_val,
                "loss_gt": gt_val,
                "loss_resp": 0.0,
            }

        if h_s.shape != h_t.shape:
            raise ValueError(
                f"Shape mismatch: h_s {tuple(h_s.shape)} vs h_t {tuple(h_t.shape)}"
            )

        loss_resp = F.mse_loss(h_s, h_t.detach())
        loss_total = (1.0 - self.alpha) * loss_gt + self.alpha * loss_resp

        return loss_total, {
            "loss_total": float(loss_total.detach().item()),
            "loss_gt": float(loss_gt.detach().item()),
            "loss_resp": float(loss_resp.detach().item()),
        }


class FeatureKDLoss(nn.Module):
    """Feature-Based KD (FitNets) MSE loss (Gou et al., IJCV 2021 Sec. 2.2 Eq. 4 & Table 1).

    Computes ``MSE(Phi_s(f_s), stop_grad(f_t))`` between projected student
    representations and frozen teacher representations of identical shape.
    """

    def forward(self, f_s_proj: torch.Tensor, f_t: torch.Tensor) -> torch.Tensor:
        if f_s_proj.shape != f_t.shape:
            raise ValueError(
                f"Feature shape mismatch: f_s_proj {tuple(f_s_proj.shape)} "
                f"vs f_t {tuple(f_t.shape)}"
            )
        return F.mse_loss(f_s_proj, f_t.detach())


class CombinedKDLoss(nn.Module):
    """Combined Response-Based + Feature-Based KD loss (Gou et al., IJCV 2021 Sec. 2.1-2.2).

    Computes:
        ``L_total = L_ResD(H_S, H_true, H_T) + beta * L_FeaD(Phi_s(f_s), f_t)``
    where the feature term is active when ``beta > 0.0`` and both ``f_s_proj``
    and ``f_t`` are provided.
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.0) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0.0, got {beta}")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.response_loss = ResponseKDLoss(alpha=self.alpha)
        self.feature_loss = FeatureKDLoss()

    def forward(
        self,
        h_s: torch.Tensor,
        h_true: torch.Tensor,
        h_t: torch.Tensor | None = None,
        f_s_proj: torch.Tensor | None = None,
        f_t: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        loss_total, metrics = self.response_loss(h_s, h_true, h_t=h_t)

        if self.beta > 0.0 and f_s_proj is not None and f_t is not None:
            loss_feat = self.feature_loss(f_s_proj, f_t)
            loss_total = loss_total + self.beta * loss_feat
            metrics["loss_feat"] = float(loss_feat.detach().item())
            metrics["loss_total"] = float(loss_total.detach().item())
        else:
            metrics["loss_feat"] = 0.0

        return loss_total, metrics


def build_pbch_dmrs_576_mask() -> torch.Tensor:
    """Build the 3GPP TS 38.211 576-RE PBCH+DM-RS mask ``[1, 1, 240, 4]`` (float32).

    Covers symbol 1 (240 REs), symbol 2 outer PBCH bands ``k=0..47`` and
    ``k=192..239`` (96 REs), and symbol 3 (240 REs), excluding symbol 0
    (PSS/Guard) and symbol 2 center (SSS/Guard).
    """
    mask = torch.zeros((1, 1, 240, 4), dtype=torch.float32)
    mask[:, :, :, 1] = 1.0
    mask[:, :, 0:48, 2] = 1.0
    mask[:, :, 192:240, 2] = 1.0
    mask[:, :, :, 3] = 1.0
    return mask


def masked_pbch_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    pbch_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute element-wise MSE strictly over masked PBCH+DM-RS RE positions.

    Args:
        pred: Predicted channel tensor of shape ``[B, 2, 240, 4]``.
        target: Ground-truth channel tensor of shape ``[B, 2, 240, 4]``.
        pbch_mask: Binary/float mask broadcastable to ``[B, 1, 240, 4]``.
    """
    if pred.ndim != 4 or pred.shape[1:] != (2, 240, 4):
        raise ValueError(
            f"Expected pred shape [B, 2, 240, 4], got {tuple(pred.shape)}"
        )
    if target.shape != pred.shape:
        raise ValueError(
            f"Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}"
        )

    expected_mask_shape = (pred.shape[0], 1, 240, 4)
    try:
        bcast_shape = torch.broadcast_shapes(pbch_mask.shape, expected_mask_shape)
    except RuntimeError as exc:
        raise ValueError(
            f"pbch_mask shape {tuple(pbch_mask.shape)} is not broadcastable to "
            f"{expected_mask_shape}"
        ) from exc
    if bcast_shape != expected_mask_shape:
        raise ValueError(
            f"pbch_mask shape {tuple(pbch_mask.shape)} must broadcast to "
            f"{expected_mask_shape}, got {bcast_shape}"
        )

    mask = pbch_mask.to(dtype=pred.dtype, device=pred.device).expand(expected_mask_shape)
    sq_err = (pred - target) ** 2 * mask
    denom = (mask.sum() * float(pred.shape[1])).clamp_min(1.0)
    return sq_err.sum() / denom
