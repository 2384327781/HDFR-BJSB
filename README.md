# Representation-Centric Multimodal Fusion with Hierarchical Dense Features and Joint Score Boundaries for RGB-3D Industrial Anomaly Detection

**HDFR + BJSB**

<p align="center">
  <img src="figures/fig1.png" alt="HDFR + BJSB framework" width="900">
</p>

A training-free RGB + 3D industrial anomaly detector. Both encoders stay frozen (DINOv2 ViT-B/14 for RGB, Point-MAE for
geometry); each modality has its own normal-feature memory bank with coreset compression, and the two modalities are
fused at the decision level.

- **HDFR (Hierarchical Dense Feature Representation).** Intermediate DINOv2 layers 8, 10 and 11 are combined with a
  dimension-preserving weighted sum (0.25 / 0.35 / 0.40), and patches are sampled at a higher input resolution
  (392 px). The memory bank receives multi-level, denser RGB evidence without a larger feature dimension.
- **BJSB (Bimodal Joint Score Boundary).** Each modality's anomaly score `a_m` (the maximum of its anomaly map) is
  standardised with statistics of held-out normal samples, `z_m = (a_m - mu_m) / sigma_m`, and the image score is the
  L-infinity joint boundary `a_img = max(z_geo, z_rgb)`. The pixel map is the mean of the per-modality anomaly maps
  standardised the same way with held-out normal pixel statistics (`zcal_mean`).

Held-out normals never enter the memory bank: MVTec 3D-AD uses `validation/good`, Eyecandies uses the training images
after the first `max_sample + 1`, and Real-IAD D3 (no normal validation split) uses leave-one-out training scores.

## Project structure

```
.
├── main.py                     # entry point + CLI (MVTec 3D-AD, Eyecandies)
├── score_pipeline.py           # memory bank, train / held-out / test scoring, BJSB image + pixel fusion
├── hdfr_bjsb_runner.py         # model construction, memory-bank fitting
├── dataset.py                  # MVTec 3D-AD / Eyecandies datasets and loaders
├── datasets/                   # dataset registry + adapter (mvtec3d)
├── feature_extractors/
│   ├── features.py             # memory bank, coreset, anomaly maps, metrics
│   └── multiple_features.py    # RGB / geometry / joint feature extractors
├── models/
│   ├── models.py               # DINOv2 (HDFR multi-layer) and Point-MAE backbones
│   └── pointnet2_utils.py
├── tools/
│   ├── fusion_offline.py       # fusion rules (BJSB = max|zmax|ho, zcal_mean = pix:zsum|ho) and baselines
│   ├── dump_scores.py          # per-class score dumps (used for Real-IAD D3)
│   └── prepare_realiad_d3.py   # Real-IAD D3 -> MVTec 3D-AD layout
├── utils/                      # preprocessing, metrics (AU-PRO), perturbations, helpers
├── scripts/                    # run scripts for the three datasets
└── figures/                    # framework figure (png + pdf)
```

## Installation

```bash
conda env create -f environment.yml
conda activate hdfr-bjsb
```

The reference environment is Python 3.11, PyTorch 2.9.1 + CUDA 12.8, torchvision 0.24.1 and CuPy 13.6. With a
different CUDA / PyTorch stack, install PyTorch for your driver first and then the remaining packages:

```bash
conda create -n hdfr-bjsb python=3.11
conda activate hdfr-bjsb
pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Point-MAE needs two CUDA extensions:

```bash
pip install https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
pip install -e "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git@b5ceb6d9ca0467ea34beb81023f96ee82228f626#egg=pointnet2_ops&subdirectory=pointnet2_ops_lib"
```

If `nvcc` lives under `/usr/local/cuda-12.8`, set `export CUDA_HOME=/usr/local/cuda-12.8` before building them.

**Checkpoints.** DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`) is downloaded by `timm` on first use. Download the
Point-MAE pre-trained weights ([pretrain.pth](https://github.com/Pang-Yatian/Point-MAE/releases/download/main/pretrain.pth))
to `checkpoints/pointmae_pretrain.pth`, or pass another path with `--xyz_checkpoint_path`.

## Data

- **MVTec 3D-AD** ([download](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad)). Remove the background
  plane once (in place, as in M3DM): `python utils/preprocessing.py --dataset_path /path/to/mvtec_3d_anomaly_detection`.
- **Eyecandies** ([download](https://eyecan-ai.github.io/eyecandies/)). Convert to the MVTec 3D-AD layout:
  `python utils/preprocessing_eyecandies.py --dataset_path /path/to/eyecandies --target_dir /path/to/eyecandies_preprocessed`.
- **Real-IAD D3** (official release). Convert the raw class zips and the official
  split jsons to the MVTec 3D-AD layout:
  `python tools/prepare_realiad_d3.py --raw_dir /path/to/realiad_d3_zips --json_dir /path/to/realiad_d3_jsons --out /path/to/realiad_d3_hdfr`.
  The converter cuts XYZ and masks to the RGB window, crops the uncropped full-frame test normals like the training
  crops, and re-references each height map to its median; see the docstring of `tools/prepare_realiad_d3.py`.

## Final configuration

| component | setting |
|---|---|
| RGB backbone | DINOv2 ViT-B/14, layers 8 / 10 / 11, weights 0.25 / 0.35 / 0.40, input 392 |
| geometry backbone | Point-MAE, input 224, DropPath off, exact kNN grouping (`--xyz_no_droppath --xyz_torch_knn`) |
| memory bank | coreset fraction 0.15 (FP16 during coreset selection), per-modality standardisation (`--fix_norm_stats`) |
| image fusion | BJSB, `--fusion_rule bjsb_v2` |
| pixel fusion | `--pixel_fusion zcal_mean` |
| evaluation | anomaly maps and masks at 392, Gaussian smoothing sigma 4 |

## Reproducing MVTec 3D-AD (I-AUROC 0.981)

1. Install the environment and the Point-MAE checkpoint as above.
2. Preprocess MVTec 3D-AD once with `utils/preprocessing.py`.
3. Run all ten classes:

```bash
python main.py \
  --method_name HDFR+BJSB \
  --dataset_type mvtec3d \
  --dataset_path /path/to/mvtec_3d_anomaly_detection \
  --class_name all \
  --backbone dinov2 --dinov2_variant vit_b14 \
  --dinov2_multi_layer --dinov2_fetch_layers 8 10 11 --dinov2_layer_weights 0.25 0.35 0.40 \
  --xyz_backbone_name Point_MAE --xyz_checkpoint_path checkpoints/pointmae_pretrain.pth \
  --rgb_size 392 --xyz_size 224 --gt_size 392 \
  --max_sample 500 --f_coreset 0.15 --coreset_dtype FP16 --num_workers 0 \
  --rgb_s_lambda 0.20 --rgb_smap_lambda 0.25 --xyz_s_lambda 1.0 --xyz_smap_lambda 1.0 --ocsvm_nu 0.18 \
  --fusion_rule bjsb_v2 --pixel_fusion zcal_mean \
  --fix_norm_stats --xyz_no_droppath --xyz_torch_knn --use_gpu_dist \
  --cache_features_mode auto --seed 0
```

or, equivalently,

```bash
MVTEC3D_PATH=/path/to/mvtec_3d_anomaly_detection POINTMAE_CKPT=checkpoints/pointmae_pretrain.pth \
bash scripts/run_mvtec3d_all.sh
```

4. The mean row of the printed tables (also written to `results/`) gives the class-averaged metrics. Reported results
   (mean ± standard deviation over seeds 0-4):

| dataset | I-AUROC | P-AUROC | AUPRO@30% | AUPRO@1% |
|---|---|---|---|---|
| MVTec 3D-AD | 0.981 ± 0.000 | 0.995 ± 0.000 | 0.974 ± 0.000 | 0.469 ± 0.000 |
| Eyecandies | 0.920 ± 0.001 | 0.985 ± 0.000 | 0.933 ± 0.001 | 0.393 ± 0.001 |

A single run with `--seed 0` gives I-AUROC 0.981 on MVTec 3D-AD and 0.922 on Eyecandies. `--seed` only drives the
coreset random projection. Reference hardware: one NVIDIA A100 80GB, PyTorch 2.9.1 + CUDA 12.8; small differences can
appear with other GPUs or library versions. A single class is run with `--class_name bagel`
(`scripts/run_mvtec3d_bagel_smoke.sh`).

## Other datasets

Eyecandies:

```bash
EYECANDIES_PATH=/path/to/eyecandies_preprocessed POINTMAE_CKPT=checkpoints/pointmae_pretrain.pth \
bash scripts/run_eyecandies_all.sh
```

Real-IAD D3 (after conversion; the image score is the `max|zmax|ho` row and the pixel map the `pix:zsum|ho` row of
`results/realiad_d3_s0/eval/mean.csv`):

```bash
REALIAD_PATH=/path/to/realiad_d3_hdfr POINTMAE_CKPT=checkpoints/pointmae_pretrain.pth \
bash scripts/run_realiad_d3_all.sh
```

## Offline fusion evaluation

`--dump_scores <dir>` saves per-class train / held-out / test scores and anomaly maps. `tools/fusion_offline.py`
re-evaluates BJSB and the fusion baselines (weighted sum, OC-SVM boundary, rank and density rules) from these dumps
without recomputing features:

```bash
python tools/fusion_offline.py --dump_dir <dir> --out_dir <out> --classes bagel cable_gland ...
```

## Robustness evaluation (optional)

RGB / point-cloud corruptions and modality misalignment are available with `--robust_eval` and
`--robust_eval_mode {standard,extended,misalignment,full}`.

## License

MIT License (see `LICENSE`).
