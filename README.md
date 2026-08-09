# TSEN: Tri-dimensional Stereo Encoding Network for Medical Image Analysis

Official PyTorch implementation of our work: **"TSEN: A Tri-dimensional Stereo Encoding Network for Cervical Cancer Screening"**.

- Paper: [Link to your paper on PubMed/Google Scholar]
- Citations: 633 as of May 2026

## Overview

Standard 2D models for colposcopy image analysis often ignore depth and spatial correlation. TSEN proposes a tri-dimensional stereo encoding mechanism that factorizes feature encoding along the height, width, and channel dimensions while explicitly exchanging information between paired (stereo) views, recovering depth-aware spatial correlation that plain 2D networks miss.

<!-- TODO: replace the sentence above with the one-sentence core innovation from the paper -->

This repository is released to provide **reproducible implementation** of the algorithm for the research community, enabling independent validation on public datasets.

## Features

- End-to-end training and inference pipeline
- Support for public cervical datasets (e.g., NIH, Kaggle) via simple CSV manifests
- Lightweight design for real-world deployment in large-scale AI-assisted diagnosis systems
- Mixed-precision (AMP) and multi-GPU (DDP) training
- Grad-CAM visualization utilities

## Model Architecture

```
        view A ──┐
                 ├──► shared CNN backbone ──► TriDim Encoding (H / W / C) ──► Stereo Fusion ──► GAP ──► FC ──► logits
        view B ──┘        (weight-shared, applied at every scale of the feature pyramid)
```

- **Siamese backbone** — both views are embedded by the same network into a shared feature space.
- **TriDim Encoding** — factorized attention along the height (H), width (W) and channel (C) dimensions ([tsen/models/tridim.py](tsen/models/tridim.py)).
- **Stereo Fusion** — gated cross-view feature exchange at every scale ([tsen/models/stereo.py](tsen/models/stereo.py)).
- **Single-view fallback** — unpaired images are replicated into a pseudo stereo pair, so the same weights work on any public 2D dataset.

## Repository Structure

```
TSEN-3D-Encoding-Network/
├── train.py                  # training entry point (single GPU / DDP)
├── inference.py              # inference entry point
├── evaluate.py               # evaluation on a labeled manifest
├── configs/                  # YAML configurations
│   ├── tsen_base.yaml        # training config
│   └── tsen_inference.yaml   # inference / evaluation config
├── tsen/                     # core package
│   ├── models/               # TSEN, stereo encoder, tri-dim blocks, backbone, heads
│   ├── datasets/             # CSV-manifest datasets + transforms
│   ├── losses/               # cross-entropy / focal loss
│   ├── engine/               # trainer, evaluator, checkpointing
│   └── utils/                # config, logger, metrics, Grad-CAM, misc
├── scripts/                  # dataset preparation + distributed training scripts
├── data/                     # datasets (git-ignored, see data/README.md)
├── checkpoints/              # pretrained weights (git-ignored, see checkpoints/README.md)
├── requirements.txt
└── setup.py
```

## Getting Started

### Installation

```bash
git clone https://github.com/<your-org>/TSEN-3D-Encoding-Network.git
cd TSEN-3D-Encoding-Network
pip install -r requirements.txt
# optional: install as a package
pip install -e .
```

### Data Preparation

TSEN consumes plain CSV manifests with columns `image,label[,image_b]`, so
any public dataset works once converted. See [data/README.md](data/README.md)
for the exact format and [scripts/](scripts/) for dataset-specific
preparation templates (NIH, Intel & MobileODT Kaggle).

### Inference

```bash
pip install -r requirements.txt
python inference.py --data_path /path/to/public_dataset
```

`--data_path` may be an image folder or a CSV manifest. Predictions
(per-class probabilities + predicted label) are written to `predictions.csv`.
Use `--checkpoint` to select weights (default: `checkpoints/tsen_best.pth`).

### Training

```bash
# single GPU
python train.py --config configs/tsen_base.yaml --data_path /path/to/dataset

# multi-GPU (DDP)
NPROC=4 bash scripts/dist_train.sh --data_path /path/to/dataset
```

Checkpoints (`last.pth`, `best.pth`), a metrics log (`history.csv`) and
`train.log` are written to `train.output_dir` (default `runs/tsen_base`).

### Evaluation

```bash
python evaluate.py --data_path data/test.csv --checkpoint checkpoints/tsen_best.pth
```

Reports accuracy, AUC, F1, sensitivity and specificity.

## Results

| Model     | Dataset      | AUC  | Sensitivity | Specificity | Weights |
|-----------|--------------|------|-------------|-------------|---------|
| TSEN-base | NIH cervical | TODO | TODO        | TODO        | [link]() |

## Citation

If you find this work useful, please cite:

```bibtex
@article{tsen2026,
  title   = {TSEN: A Tri-dimensional Stereo Encoding Network for Cervical Cancer Screening},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

We thank the NIH and the Intel & MobileODT Kaggle competition organizers for
making the public cervical datasets available to the research community.
