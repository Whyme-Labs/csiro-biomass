"""Training loop for CSIRO Biomass competition."""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import CompetitionLoss, weighted_r2_score


class Trainer:
    """Training loop with mixed precision, scheduling, and early stopping."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        lr: float = 1e-4,
        backbone_lr_mult: float = 0.1,
        weight_decay: float = 0.01,
        epochs: int = 50,
        warmup_epochs: int = 3,
        min_lr: float = 1e-6,
        patience: int = 10,
        use_amp: bool = True,
        output_dir: str = "./outputs",
        experiment_name: str = "biomass",
        use_wandb: bool = False,
        wandb_project: str = "csiro-biomass",
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = epochs
        self.patience = patience
        self.use_amp = use_amp
        self.device = device
        self.output_dir = Path(output_dir)
        self.experiment_name = experiment_name
        self.use_wandb = use_wandb

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Loss function (move to device)
        self.criterion = CompetitionLoss().to(device)

        # Optimizer with different LR for backbone
        param_groups = model.get_trainable_params(lr, backbone_lr_mult)
        self.optimizer = AdamW(param_groups, weight_decay=weight_decay)

        # Scheduler
        total_steps = len(train_loader) * epochs
        warmup_steps = len(train_loader) * warmup_epochs

        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=[lr * backbone_lr_mult, lr],
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy="cos",
            div_factor=25,
            final_div_factor=1e4,
        )

        # Mixed precision
        self.scaler = GradScaler() if use_amp else None

        # Tracking
        self.best_score = -float("inf")
        self.epochs_without_improvement = 0

        # Wandb
        if use_wandb:
            import wandb
            wandb.init(project=wandb_project, name=experiment_name)
            wandb.watch(model, log="all", log_freq=100)

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        total_loss = 0.0
        all_preds = []
        all_targets = []

        pbar = tqdm(self.train_loader, desc="Training")
        for batch in pbar:
            images = batch["image"].to(self.device)
            targets = batch["targets"].to(self.device)

            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.use_amp:
                with autocast():
                    output = self.model(images)
                    loss_dict = self.criterion(output["primitives"], targets)
                    loss = loss_dict["loss"]

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(images)
                loss_dict = self.criterion(output["primitives"], targets)
                loss = loss_dict["loss"]

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            self.scheduler.step()

            total_loss += loss.item()
            all_preds.append(output["primitives"].detach().cpu())
            all_targets.append(targets.detach().cpu())

            pbar.set_postfix({"loss": loss.item()})

        # Compute metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = weighted_r2_score(all_preds, all_targets)
        metrics["loss"] = total_loss / len(self.train_loader)

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Validate on validation set."""
        self.model.eval()

        total_loss = 0.0
        all_preds = []
        all_targets = []

        for batch in tqdm(self.val_loader, desc="Validation"):
            images = batch["image"].to(self.device)
            targets = batch["targets"].to(self.device)

            if self.use_amp:
                with autocast():
                    output = self.model(images)
                    loss_dict = self.criterion(output["primitives"], targets)
            else:
                output = self.model(images)
                loss_dict = self.criterion(output["primitives"], targets)

            total_loss += loss_dict["loss"].item()
            all_preds.append(output["primitives"].cpu())
            all_targets.append(targets.cpu())

        # Compute metrics
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        metrics = weighted_r2_score(all_preds, all_targets)
        metrics["loss"] = total_loss / len(self.val_loader)

        return metrics

    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "best_score": self.best_score,
        }

        # Save latest
        torch.save(checkpoint, self.output_dir / f"{self.experiment_name}_latest.pth")

        # Save best
        if is_best:
            torch.save(checkpoint, self.output_dir / f"{self.experiment_name}_best.pth")

    def train(self) -> Dict[str, float]:
        """Full training loop."""
        print(f"Starting training for {self.epochs} epochs")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")

        for epoch in range(self.epochs):
            print(f"\nEpoch {epoch + 1}/{self.epochs}")

            # Train
            train_metrics = self.train_epoch()
            print(f"Train - Loss: {train_metrics['loss']:.4f}, R²: {train_metrics['weighted_r2']:.4f}")

            # Validate
            val_metrics = self.validate()
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, R²: {val_metrics['weighted_r2']:.4f}")

            # Check for improvement
            current_score = val_metrics["weighted_r2"]
            is_best = current_score > self.best_score

            if is_best:
                self.best_score = current_score
                self.epochs_without_improvement = 0
                print(f"New best score: {self.best_score:.4f}")
            else:
                self.epochs_without_improvement += 1

            # Save checkpoint
            self.save_checkpoint(epoch, val_metrics, is_best)

            # Log to wandb
            if self.use_wandb:
                import wandb
                wandb.log({
                    "epoch": epoch,
                    "train/loss": train_metrics["loss"],
                    "train/r2": train_metrics["weighted_r2"],
                    "val/loss": val_metrics["loss"],
                    "val/r2": val_metrics["weighted_r2"],
                    "lr": self.optimizer.param_groups[0]["lr"],
                })

            # Early stopping
            if self.epochs_without_improvement >= self.patience:
                print(f"\nEarly stopping after {epoch + 1} epochs")
                break

        print(f"\nTraining complete. Best R²: {self.best_score:.4f}")

        if self.use_wandb:
            import wandb
            wandb.finish()

        return {"best_r2": self.best_score}
