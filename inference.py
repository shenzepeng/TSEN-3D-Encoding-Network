"""Inference with a trained TSEN checkpoint.

Example::

    python inference.py --data_path /path/to/public_dataset

``--data_path`` may be an image folder or a CSV manifest with an ``image``
column. Predictions are written to a CSV file.
"""

from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from tsen.datasets import InferenceDataset, build_transforms
from tsen.engine import load_weights, predict
from tsen.models import TSEN
from tsen.utils import load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Run TSEN inference")
    parser.add_argument("--data_path", required=True, help="image folder or CSV manifest (column: image)")
    parser.add_argument("--checkpoint", default="checkpoints/tsen_best.pth", help="path to model weights")
    parser.add_argument("--config", default="configs/tsen_inference.yaml", help="path to the YAML config")
    parser.add_argument("--root", default="", help="root dir for relative paths in a CSV manifest")
    parser.add_argument("--output", default="predictions.csv", help="where to write predictions")
    parser.add_argument("--batch_size", type=int, default=None, help="overrides data.batch_size")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg.get("data", {})

    transform = build_transforms("inference", int(data_cfg.get("image_size", 224)))
    dataset = InferenceDataset(args.data_path, root=args.root, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(data_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
    )

    device = torch.device(args.device)
    model = TSEN(**cfg["model"]).to(device)
    load_weights(model, args.checkpoint)

    paths, probs = predict(model, loader, device)
    results = {"image": paths, "prediction": probs.argmax(axis=1)}
    for c in range(probs.shape[1]):
        results[f"prob_class{c}"] = probs[:, c]
    pd.DataFrame(results).to_csv(args.output, index=False)
    print(f"Saved {len(paths)} predictions to {args.output}")


if __name__ == "__main__":
    main()
