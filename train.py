"""Training entry point for TSEN.

Single GPU::

    python train.py --config configs/tsen_base.yaml --data_path /path/to/dataset

Multi-GPU (see scripts/dist_train.sh)::

    torchrun --nproc_per_node=4 train.py --config configs/tsen_base.yaml --distributed
"""

from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from tsen.datasets import CervicalDataset, build_transforms
from tsen.engine import Trainer, load_checkpoint
from tsen.losses import build_loss
from tsen.models import TSEN
from tsen.utils import count_parameters, get_logger, load_config, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train TSEN")
    parser.add_argument("--config", default="configs/tsen_base.yaml", help="path to the YAML config")
    parser.add_argument("--data_path", default=None, help="dataset root, prepended to manifest paths (overrides data.root)")
    parser.add_argument("--output_dir", default=None, help="overrides train.output_dir")
    parser.add_argument("--resume", default=None, help="checkpoint to resume training from")
    parser.add_argument("--distributed", action="store_true", help="enable DDP (launch with torchrun)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]

    # ---------------- distributed setup ---------------- #
    is_main = True
    if args.distributed:
        torch.distributed.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        is_main = torch.distributed.get_rank() == 0
    else:
        device = torch.device(args.device)

    seed_everything(int(train_cfg.get("seed", 42)))

    output_dir = args.output_dir or train_cfg.get("output_dir", "runs/tsen_base")
    os.makedirs(output_dir, exist_ok=True)
    logger = get_logger("tsen.train", os.path.join(output_dir, "train.log") if is_main else None)

    # ---------------- data ---------------- #
    root = args.data_path if args.data_path is not None else data_cfg.get("root", "")
    image_size = int(data_cfg.get("image_size", 224))
    train_set = CervicalDataset(data_cfg["train_manifest"], root=root, transform=build_transforms("train", image_size))
    val_set = CervicalDataset(data_cfg["val_manifest"], root=root, transform=build_transforms("val", image_size))

    num_workers = int(data_cfg.get("num_workers", 4))
    train_sampler = DistributedSampler(train_set) if args.distributed else None
    train_loader = DataLoader(
        train_set,
        batch_size=int(data_cfg.get("batch_size", 32)),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    # Not sharded: every rank validates on the full set to keep DDP collectives in sync.
    val_loader = DataLoader(
        val_set,
        batch_size=int(data_cfg.get("eval_batch_size", data_cfg.get("batch_size", 32))),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    # ---------------- model / optimization ---------------- #
    model = TSEN(**cfg["model"]).to(device)
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device])
    if is_main:
        logger.info("Model parameters: %.2fM", count_parameters(model) / 1e6)

    criterion = build_loss(
        train_cfg.get("loss", "cross_entropy"),
        label_smoothing=train_cfg.get("label_smoothing", 0.0),
        gamma=train_cfg.get("gamma", 2.0),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.05)),
    )
    epochs = int(train_cfg.get("epochs", 100))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ---------------- resume ---------------- #
    start_epoch, best = 0, float("-inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, map_location="cpu")
        state = ckpt.get("model", ckpt)
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        (model.module if hasattr(model, "module") else model).load_state_dict(state)
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best = float(ckpt.get("best", best))
        logger.info("Resumed from %s (epoch %d, best %.4f)", args.resume, start_epoch, best)

    # ---------------- train ---------------- #
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        output_dir=output_dir,
        amp=bool(train_cfg.get("amp", True)),
        logger=logger,
        is_main=is_main,
    )
    best = trainer.fit(epochs=epochs, start_epoch=start_epoch, best=best, monitor=train_cfg.get("monitor", "auc"))
    if is_main:
        logger.info("Training finished. Best %s: %.4f", train_cfg.get("monitor", "auc"), best)

    if args.distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
