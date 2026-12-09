#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
mkdir -p logs results

: "${MVTEC3D_PATH:?Set MVTEC3D_PATH to the MVTec 3D-AD dataset root.}"

if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda-12.8 ]]; then
  export CUDA_HOME=/usr/local/cuda-12.8
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
CONDA_BIN="${CONDA_BIN:-conda}"
CONDA_ENV="${CONDA_ENV:-}"
POINTMAE_CKPT="${POINTMAE_CKPT:-checkpoints/pointmae_pretrain.pth}"
RUN_NOTE="${RUN_NOTE:-hdfr_bjsb_bagel_smoke_392}"

if [[ -n "${CONDA_ENV}" ]]; then
  RUNNER=("${CONDA_BIN}" run --no-capture-output -n "${CONDA_ENV}" "${PYTHON_BIN}" -u main.py)
else
  RUNNER=("${PYTHON_BIN}" -u main.py)
fi

"${RUNNER[@]}" \
  --method_name 'HDFR+BJSB' \
  --dataset_type mvtec3d \
  --dataset_path "${MVTEC3D_PATH}" \
  --class_name bagel \
  --backbone dinov2 \
  --dinov2_variant vit_b14 \
  --dinov2_multi_layer \
  --dinov2_fetch_layers 8 10 11 \
  --dinov2_layer_weights 0.25 0.35 0.40 \
  --xyz_backbone_name Point_MAE \
  --xyz_checkpoint_path "${POINTMAE_CKPT}" \
  --rgb_size 392 \
  --xyz_size 224 \
  --gt_size 392 \
  --max_sample 500 \
  --f_coreset 0.15 \
  --coreset_dtype FP16 \
  --num_workers 0 \
  --rgb_s_lambda 0.20 \
  --rgb_smap_lambda 0.25 \
  --xyz_s_lambda 1.0 \
  --xyz_smap_lambda 1.0 \
  --ocsvm_nu 0.18 \
  --cache_features_mode auto \
  --fusion_rule bjsb_v2 \
  --pixel_fusion zcal_mean \
  --fix_norm_stats \
  --xyz_no_droppath \
  --xyz_torch_knn \
  --use_gpu_dist \
  --experiment_note "${RUN_NOTE}"
