#!/usr/bin/env bash
# Prepare CSV manifests for the Intel & MobileODT Cervical Cancer Screening
# Kaggle dataset (https://www.kaggle.com/c/intel-mobileodt-cervical-cancer-screening).
#
# TSEN does not depend on any specific dataset layout -- it consumes CSV
# manifests with columns: image,label[,image_b]  (see data/README.md).
#
# Usage:
#   bash scripts/prepare_kaggle.sh /path/to/kaggle_dataset

set -euo pipefail

RAW_DIR="${1:?Usage: bash scripts/prepare_kaggle.sh /path/to/kaggle_dataset}"
OUT_DIR="${OUT_DIR:-data}"

echo "TODO: convert the Kaggle train/test folders in ${RAW_DIR} into manifests:"
echo "  ${OUT_DIR}/train.csv"
echo "  ${OUT_DIR}/val.csv"
echo "  ${OUT_DIR}/test.csv"
echo "Each manifest needs columns: image,label[,image_b] (see data/README.md)."
echo "Label mapping for the Kaggle dataset: Type_1->0, Type_2->1, Type_3->2 (set model.num_classes=3)."
