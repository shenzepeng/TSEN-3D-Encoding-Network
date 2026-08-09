"""Evaluate a TSEN checkpoint on a labeled manifest.

Example::

    python evaluate.py --data_path data/test.csv --checkpoint checkpoints/tsen_best.pth
"""

from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from tsen.datasets import CervicalDataset, build_transforms
from tsen.engine import evaluate, load_weights
from tsen.models import TSEN
from tsen.utils import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate TSEN on a labeled manifest")
    parser.add_argument("--data_path", required=True, help="CSV manifest with columns: image,label[,image_b]")
    parser.add_argument("--checkpoint", default="checkpoints/tsen_best.pth", help="path to model weights")
    parser.add_argument("--config", default="configs/tsen_inference.yaml", help="path to the YAML config")
    parser.add_argument("--root", default="", help="root dir for relative manifest paths")
    parser.add_argument("--output", default=None, help="optional path to save metrics as JSON")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})

    transform = build_transforms("val", int(data_cfg.get("image_size", 224)))
    dataset = CervicalDataset(args.data_path, root=args.root, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=int(data_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = TSEN(**cfg["model"]).to(device)
    load_weights(model, args.checkpoint)

    metrics = evaluate(model, loader, device)
    print(json.dumps(metrics, indent=2))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Metrics saved to {args.output}")


if __name__ == "__main__":
    main()
