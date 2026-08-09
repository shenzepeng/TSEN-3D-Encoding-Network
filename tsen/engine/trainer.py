"""Training loop."""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from ..utils.misc import AverageMeter
from .checkpoints import save_checkpoint
from .evaluator import evaluate, split_stereo


class Trainer:
    """Standard supervised trainer with AMP and best-model checkpointing.

    Args:
        model: the network (may be wrapped in DistributedDataParallel).
        train_loader: training dataloader.
        val_loader: optional validation dataloader.
        criterion: loss function.
        optimizer: optimizer.
        scheduler: optional LR scheduler (stepped once per epoch).
        device: training device.
        output_dir: where checkpoints and ``history.csv`` are written.
        amp: enable automatic mixed precision on CUDA.
        logger: logger instance.
        is_main: ``False`` on non-zero DDP ranks (they train but do not
            log or checkpoint). Validation runs on every rank on the full
            (non-sharded) validation loader to keep DDP collectives in sync.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader=None,
        criterion: Optional[nn.Module] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None,
        device: torch.device = torch.device("cpu"),
        output_dir: str = "runs/exp",
        amp: bool = True,
        logger: Optional[logging.Logger] = None,
        is_main: bool = True,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.output_dir = output_dir
        self.amp = amp and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self.logger = logger or logging.getLogger("tsen.trainer")
        self.is_main = is_main

    # ------------------------------------------------------------------ #

    def fit(self, epochs: int, start_epoch: int = 0, best: float = float("-inf"), monitor: str = "auc") -> float:
        """Train for ``epochs`` epochs; returns the best monitored score."""
        history = []
        for epoch in range(start_epoch, epochs):
            sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            train_loss, train_acc = self.train_one_epoch(epoch)
            stats: Dict[str, float] = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "lr": self.optimizer.param_groups[0]["lr"],
            }

            if self.val_loader is not None:
                val_stats = evaluate(self.model, self.val_loader, self.device, self.criterion)
                stats.update({f"val_{k}": v for k, v in val_stats.items()})
                if self.is_main:
                    score = val_stats.get(monitor, float("nan"))
                    is_best = score == score and score > best  # NaN-safe
                    if is_best:
                        best = score
                    self._save(epoch, best, "last.pth")
                    if is_best:
                        self._save(epoch, best, "best.pth")

            history.append(stats)
            if self.is_main:
                msg = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in stats.items())
                self.logger.info(msg)
                pd.DataFrame(history).to_csv(os.path.join(self.output_dir, "history.csv"), index=False)

            if self.scheduler is not None:
                self.scheduler.step()

        return best

    def train_one_epoch(self, epoch: int):
        self.model.train()
        loss_meter, acc_meter = AverageMeter(), AverageMeter()
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}", disable=not self.is_main)
        for images, targets in pbar:
            view_a, view_b = split_stereo(images)
            view_a = view_a.to(self.device, non_blocking=True)
            view_b = view_b.to(self.device, non_blocking=True) if view_b is not None else None
            targets = targets.to(self.device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=self.amp):
                logits = self.model(view_a, view_b)
                loss = self.criterion(logits, targets)

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            acc = (logits.argmax(dim=1) == targets).float().mean().item()
            loss_meter.update(loss.item(), targets.size(0))
            acc_meter.update(acc, targets.size(0))
            if self.is_main:
                pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.4f}")

        return loss_meter.avg, acc_meter.avg

    # ------------------------------------------------------------------ #

    def _save(self, epoch: int, best: float, name: str) -> None:
        model = self.model.module if hasattr(self.model, "module") else self.model
        save_checkpoint(
            {
                "epoch": epoch,
                "best": best,
                "model": model.state_dict(),
                "optimizer": self.optimizer.state_dict() if self.optimizer is not None else None,
            },
            os.path.join(self.output_dir, name),
        )
