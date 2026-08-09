# Data

Datasets are **not** tracked by git (see `.gitignore`). Place them here.

## Manifest format

TSEN consumes plain CSV manifests, so any public dataset (NIH, Intel &
MobileODT Kaggle, ...) works once converted. See `scripts/prepare_*.sh`.

Training / evaluation manifests:

| column    | required      | description |
|-----------|---------------|-------------|
| `image`   | yes           | path to the (first) view; absolute, or relative to `--data_path` / `data.root` |
| `label`   | yes           | integer class label |
| `image_b` | optional      | path to the second view of the stereo pair (e.g. post-acetic-acid image) |

Example `train.csv`:

```csv
image,label,image_b
images/0001.jpg,0,images/0001_post.jpg
images/0002.jpg,1,images/0002_post.jpg
images/0003.jpg,0,
```

Rows without a valid `image_b` are trained in single-view mode (the view is
replicated into a pseudo stereo pair internally).

Inference accepts either an image folder or a CSV with an `image` column.

## Suggested layout

```
data/
├── train.csv
├── val.csv
├── test.csv
└── images/
    ├── 0001.jpg
    └── ...
```
