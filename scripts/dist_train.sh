#!/usr/bin/env bash
# Multi-GPU distributed training launch script.
#
# Usage:
#   NPROC=4 bash scripts/dist_train.sh --config configs/tsen_base.yaml --data_path /path/to/dataset

set -euo pipefail

NPROC="${NPROC:-4}"
CONFIG="${CONFIG:-configs/tsen_base.yaml}"

torchrun --nproc_per_node="${NPROC}" train.py --config "${CONFIG}" --distributed "$@"
