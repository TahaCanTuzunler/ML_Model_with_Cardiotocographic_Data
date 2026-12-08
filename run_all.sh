#!/usr/bin/env bash
# Reproduce the whole pipeline from data/raw/CTG.xls (about 3-5 minutes on 4 CPU cores).
set -euo pipefail
cd "$(dirname "$0")"
for s in 01_explore_data 02_prepare_dataset 03_make_split 04_compare_models 05_evaluate_test \
         06_train_final_and_export 07_verify_onnx 08_write_model_info 09_make_figures; do
  echo "=== $s ==="; python "src/$s.py"
done
