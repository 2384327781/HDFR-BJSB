#!/usr/bin/env bash
# Real-IAD D3 (20 classes). Convert the data once with tools/prepare_realiad_d3.py, then:
# step 1 dumps per-class train / leave-one-out / test scores and anomaly maps (Real-IAD D3 has no normal validation
# split, so the held-out normals are leave-one-out training scores); step 2 evaluates BJSB (image row max|zmax|ho)
# and zcal_mean (pixel row pix:zsum|ho).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

: "${REALIAD_PATH:?Set REALIAD_PATH to the converted Real-IAD D3 root (output of tools/prepare_realiad_d3.py).}"

if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda-12.8 ]]; then
  export CUDA_HOME=/usr/local/cuda-12.8
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
POINTMAE_CKPT="${POINTMAE_CKPT:-checkpoints/pointmae_pretrain.pth}"
SEED="${SEED:-0}"
OUT_DIR="${OUT_DIR:-results/realiad_d3_s${SEED}}"
mapfile -t CLASSES < <(find "${REALIAD_PATH}" -mindepth 1 -maxdepth 1 -type d ! -name '_*' -printf '%f\n' | sort)

mkdir -p "${OUT_DIR}/dumps" "${OUT_DIR}/eval"

for cls in "${CLASSES[@]}"; do
  if [[ ! -f "${OUT_DIR}/dumps/${cls}_meta.json" ]]; then
    "${PYTHON_BIN}" -u tools/dump_scores.py \
      --method_name 'HDFR+BJSB' \
      --dataset_type mvtec3d \
      --dataset_path "${REALIAD_PATH}" \
      --class_name "${cls}" \
      --dump_dir "${OUT_DIR}/dumps" \
      --dump_gpu_dist --dump_build_bank --dump_loo \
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
      --num_workers 4 \
      --rgb_s_lambda 0.20 \
      --rgb_smap_lambda 0.25 \
      --xyz_s_lambda 1.0 \
      --xyz_smap_lambda 1.0 \
      --ocsvm_nu 0.18 \
      --fix_norm_stats \
      --xyz_no_droppath \
      --xyz_torch_knn \
      --use_gpu_dist \
      --seed "${SEED}"
  fi
  # held-out normals = leave-one-out training scores
  ln -sf "${cls}_train_loo.npz" "${OUT_DIR}/dumps/${cls}_heldout.npz"
done

"${PYTHON_BIN}" -u tools/fusion_offline.py \
  --dump_dir "${OUT_DIR}/dumps" \
  --out_dir "${OUT_DIR}/eval" \
  --classes "${CLASSES[@]}"
