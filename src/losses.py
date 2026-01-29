"""Loss functions and metrics for CSIRO Biomass competition."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import numpy as np

from configs.default import TARGET_WEIGHTS, TARGET_NAMES


class CompetitionLoss(nn.Module):
    """
    Competition-aligned loss function.

    Uses log1p transform and weighted MSE matching the competition metric.
    Predicts 3 primitives, derives 2 totals, evaluates on all 5.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        use_huber: bool = False,
        huber_delta: float = 1.0,
    ):
        super().__init__()

        if weights is None:
            weights = TARGET_WEIGHTS

        # Convert to tensor in correct order
        self.register_buffer(
            "weights",
            torch.tensor([weights[name] for name in TARGET_NAMES]),
        )
        self.use_huber = use_huber
        self.huber_delta = huber_delta

    def forward(
        self,
        pred_primitives: torch.Tensor,
        target_primitives: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute competition-aligned loss.

        Args:
            pred_primitives: Predicted (B, 3) [Green, Dead, Clover] - already softplus'd
            target_primitives: Ground truth (B, 3) [Green, Dead, Clover]

        Returns:
            Dict with 'loss' and per-target losses
        """
        # Derive totals from primitives
        pred_green, pred_dead, pred_clover = pred_primitives.unbind(dim=1)
        true_green, true_dead, true_clover = target_primitives.unbind(dim=1)

        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover

        # Stack all 5 targets
        pred_all = torch.stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total], dim=1)
        true_all = torch.stack([true_green, true_dead, true_clover, true_gdm, true_total], dim=1)

        # Apply log1p transform (matches competition metric)
        pred_log = torch.log1p(pred_all)
        true_log = torch.log1p(true_all)

        # Compute per-target loss
        if self.use_huber:
            per_target_loss = F.huber_loss(
                pred_log, true_log, reduction="none", delta=self.huber_delta
            ).mean(dim=0)
        else:
            per_target_loss = F.mse_loss(pred_log, true_log, reduction="none").mean(dim=0)

        # Weighted sum
        weighted_loss = (per_target_loss * self.weights).sum()

        return {
            "loss": weighted_loss,
            "loss_green": per_target_loss[0],
            "loss_dead": per_target_loss[1],
            "loss_clover": per_target_loss[2],
            "loss_gdm": per_target_loss[3],
            "loss_total": per_target_loss[4],
        }


def weighted_r2_score(
    pred_primitives: torch.Tensor,
    target_primitives: torch.Tensor,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """
    Compute weighted R² score matching competition metric.

    Args:
        pred_primitives: Predicted (N, 3) [Green, Dead, Clover]
        target_primitives: Ground truth (N, 3) [Green, Dead, Clover]
        weights: Per-target weights (default: competition weights)

    Returns:
        Dict with 'weighted_r2' and per-target R² scores
    """
    if weights is None:
        weights = TARGET_WEIGHTS

    # Convert to numpy if needed
    if isinstance(pred_primitives, torch.Tensor):
        pred_primitives = pred_primitives.detach().cpu().numpy()
    if isinstance(target_primitives, torch.Tensor):
        target_primitives = target_primitives.detach().cpu().numpy()

    # Derive totals
    pred_green, pred_dead, pred_clover = pred_primitives[:, 0], pred_primitives[:, 1], pred_primitives[:, 2]
    true_green, true_dead, true_clover = target_primitives[:, 0], target_primitives[:, 1], target_primitives[:, 2]

    pred_gdm = pred_green + pred_clover
    pred_total = pred_green + pred_dead + pred_clover

    true_gdm = true_green + true_clover
    true_total = true_green + true_dead + true_clover

    # Stack all 5
    pred_all = np.stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total], axis=1)
    true_all = np.stack([true_green, true_dead, true_clover, true_gdm, true_total], axis=1)

    # Apply log1p
    pred_log = np.log1p(pred_all)
    true_log = np.log1p(true_all)

    # Compute R² for each target
    r2_scores = {}
    weight_list = [weights[name] for name in TARGET_NAMES]

    for i, name in enumerate(TARGET_NAMES):
        y_true = true_log[:, i]
        y_pred = pred_log[:, i]

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

        if ss_tot == 0:
            r2 = 0.0
        else:
            r2 = 1 - (ss_res / ss_tot)

        r2_scores[f"r2_{name}"] = float(r2)

    # Weighted R²
    weighted_r2 = sum(
        weight_list[i] * r2_scores[f"r2_{name}"]
        for i, name in enumerate(TARGET_NAMES)
    )
    r2_scores["weighted_r2"] = float(weighted_r2)

    return r2_scores


class DistillationLoss(nn.Module):
    """
    Knowledge distillation loss for teacher-student training.

    Teacher uses image + metadata, student uses image only.
    """

    def __init__(
        self,
        temperature: float = 2.0,
        alpha: float = 0.5,
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.base_loss = CompetitionLoss()

    def forward(
        self,
        student_pred: torch.Tensor,
        teacher_pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined distillation + ground truth loss.

        Args:
            student_pred: Student predictions (B, 3)
            teacher_pred: Teacher predictions (B, 3) - detached
            target: Ground truth (B, 3)

        Returns:
            Dict with losses
        """
        # Ground truth loss
        gt_loss = self.base_loss(student_pred, target)["loss"]

        # Distillation loss (MSE on log1p space)
        student_log = torch.log1p(student_pred)
        teacher_log = torch.log1p(teacher_pred)
        distill_loss = F.mse_loss(student_log, teacher_log)

        # Combined loss
        total_loss = (1 - self.alpha) * gt_loss + self.alpha * distill_loss

        return {
            "loss": total_loss,
            "gt_loss": gt_loss,
            "distill_loss": distill_loss,
        }
