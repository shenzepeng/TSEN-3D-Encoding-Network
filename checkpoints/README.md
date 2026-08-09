# Checkpoints

Model weights are **not** tracked by git (see `.gitignore`).

## Pretrained weights

| Model     | Training data | Image size | AUC  | Download |
|-----------|---------------|------------|------|----------|
| TSEN-base | NIH cervical  | 224        | TODO | [link]() |

Download the weights into this directory, then run:

```bash
python inference.py --data_path /path/to/public_dataset --checkpoint checkpoints/tsen_best.pth
```
