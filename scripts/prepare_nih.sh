#!/usr/bin/env bash
# Prepare CSV manifests for the NIH cervical dataset.
#
# TSEN does not depend on any specific dataset layout -- it consumes CSV
# manifests with columns: image,label[,image_b]  (see data/README.md).
# Adapt the paths / label mapping below to your local copy of the dataset.
#
# Usage:
#   bash scripts/prepare_nih.sh /path/to/nih_dataset

set -euo pipefail

RAW_DIR="${1:?Usage: bash scripts/prepare_nih.sh /path/to/nih_dataset}"
OUT_DIR="${OUT_DIR:-data}"

echo "TODO: convert the NIH metadata in ${RAW_DIR} into manifests:"
echo "  ${OUT_DIR}/train.csv"
echo "  ${OUT_DIR}/val.csv"
echo "  ${OUT_DIR}/test.csv"
echo "Each manifest needs columns: image,label[,image_b] (see data/README.md)."
