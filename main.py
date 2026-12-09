import argparse
import os
import sys
from pathlib import Path
from urllib.parse import urlparse


def _sanitize_proxy_env():
    """
    Remove SOCKS-style ALL_PROXY entries before importing download-heavy modules.

    timm / huggingface_hub may pass ALL_PROXY into HTTP clients that only accept
    http:// or https:// proxy URLs, which raises:
      ValueError: Unknown scheme for proxy URL URL('socks://...')
    """
    unsupported_schemes = {"socks", "socks4", "socks4a", "socks5", "socks5h"}
    for env_name in ("all_proxy", "ALL_PROXY"):
        proxy_url = os.environ.get(env_name, "").strip()
        if not proxy_url:
            continue

        scheme = urlparse(proxy_url).scheme.lower()
        if scheme not in unsupported_schemes:
            continue

        os.environ.pop(env_name, None)
        print(
            f"[proxy] Ignoring {env_name}={proxy_url!r} because this entry point "
            f"does not support {scheme}:// proxy URLs there. "
            "Use http_proxy/https_proxy with an http:// URL if downloads need a proxy.",
            file=sys.stderr,
        )


_sanitize_proxy_env()


def _print_run_summary(args):
    print(f"[RUN] method={args.method_name}, dataset={args.dataset_type}, "
          f"rgb_backbone={args.rgb_backbone_name}, xyz_backbone={args.xyz_backbone_name}")
    note = getattr(args, 'experiment_note', '') or ''
    if note:
        print(f"[RUN] experiment_note={note}")
    if getattr(args, 'xyz_pretrained', False) and getattr(args, 'xyz_checkpoint_path', ''):
        xyz_ckpt = Path(args.xyz_checkpoint_path).expanduser()
        if not xyz_ckpt.exists():
            print(f"[RUN][WARN] XYZ checkpoint does not exist: {xyz_ckpt}")


def run_3d_ads(args):
    import pandas as pd

    from dataset import eyecandies_classes, mvtec3d_classes
    from hdfr_bjsb_runner import HDFRBJSBRunner

    if args.dataset_type == 'eyecandies':
        classes = eyecandies_classes()
    elif args.dataset_type == 'mvtec3d':
        classes = mvtec3d_classes()

    if args.class_name:
        if args.class_name.lower() == "all":
            pass
        elif args.class_name not in classes:
            raise ValueError(f"Unknown class_name: {args.class_name}. Available: {classes}")
        else:
            classes = [args.class_name]

    METHOD_NAMES = [args.method_name]

    image_rocaucs_df = pd.DataFrame(METHOD_NAMES, columns=['Method'])
    pixel_rocaucs_df = pd.DataFrame(METHOD_NAMES, columns=['Method'])
    au_pros_df = pd.DataFrame(METHOD_NAMES, columns=['Method'])
    au_pros_001_df = pd.DataFrame(METHOD_NAMES, columns=['Method'])
    au_pros_100_df = pd.DataFrame(METHOD_NAMES, columns=['Method'])

    for cls in classes:
        if args.fusion_rule != 'bjsb':
            from score_pipeline import run_class
            image_rocaucs, pixel_rocaucs, au_pros, au_pros_001, au_pros_100 = run_class(args, cls)
        else:
            model = HDFRBJSBRunner(args)
            model.fit(cls)
            image_rocaucs, pixel_rocaucs, au_pros, au_pros_001, au_pros_100 = model.evaluate(cls)

        image_rocaucs_df[cls.title()] = image_rocaucs_df['Method'].map(image_rocaucs)
        pixel_rocaucs_df[cls.title()] = pixel_rocaucs_df['Method'].map(pixel_rocaucs)
        au_pros_df[cls.title()] = au_pros_df['Method'].map(au_pros)
        au_pros_001_df[cls.title()] = au_pros_001_df['Method'].map(au_pros_001)
        au_pros_100_df[cls.title()] = au_pros_100_df['Method'].map(au_pros_100)

        print(f"\nFinished running on class {cls}")
        print("################################################################################\n\n")

    image_rocaucs_df['Mean'] = round(image_rocaucs_df.iloc[:, 1:].mean(axis=1), 3)
    pixel_rocaucs_df['Mean'] = round(pixel_rocaucs_df.iloc[:, 1:].mean(axis=1), 3)
    au_pros_df['Mean'] = round(au_pros_df.iloc[:, 1:].mean(axis=1), 3)
    au_pros_001_df['Mean'] = round(au_pros_001_df.iloc[:, 1:].mean(axis=1), 3)
    au_pros_100_df['Mean'] = round(au_pros_100_df.iloc[:, 1:].mean(axis=1), 3)

    print("\n\n################################################################################")
    print("############################ I-AUROC Results ####################################")
    print("################################################################################\n")
    print(image_rocaucs_df.to_markdown(index=False))

    print("\n\n################################################################################")
    print("############################ P-AUROC Results ####################################")
    print("################################################################################\n")
    print(pixel_rocaucs_df.to_markdown(index=False))

    print("\n\n##########################################################################")
    print("############################ AUPRO Results ##############################")
    print("##########################################################################\n")
    print(au_pros_100_df.to_markdown(index=False))

    print("\n\n##########################################################################")
    print("######################### AUPRO @30% Results ###########################")
    print("##########################################################################\n")
    print(au_pros_df.to_markdown(index=False))

    print("\n\n##########################################################################")
    print("######################### AUPRO @1% Results ############################")
    print("##########################################################################\n")
    print(au_pros_001_df.to_markdown(index=False))

    if args.save_results:
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)

        def _ensure_file_path(path):
            if os.path.isdir(path):
                import shutil
                shutil.rmtree(path)
                open(path, "a").close()
            return path

        image_path = _ensure_file_path(os.path.join(results_dir, "image_rocauc_results.md"))
        pixel_path = _ensure_file_path(os.path.join(results_dir, "pixel_rocauc_results.md"))
        aupro_path = _ensure_file_path(os.path.join(results_dir, "aupro_results.md"))
        aupro001_path = _ensure_file_path(os.path.join(results_dir, "aupro_001_results.md"))
        aupro100_path = _ensure_file_path(os.path.join(results_dir, "aupro_100_results.md"))

        with open(image_path, "a") as tf:
            tf.write('\n\n' + args.experiment_note + '\n')
            tf.write(image_rocaucs_df.to_markdown(index=False))
        with open(pixel_path, "a") as tf:
            tf.write('\n\n' + args.experiment_note + '\n')
            tf.write(pixel_rocaucs_df.to_markdown(index=False))
        with open(aupro100_path, "a") as tf:
            tf.write('\n\n' + args.experiment_note + '\n')
            tf.write(au_pros_100_df.to_markdown(index=False))
        with open(aupro_path, "a") as tf:
            tf.write('\n\n' + args.experiment_note + '\n')
            tf.write(au_pros_df.to_markdown(index=False))
        with open(aupro001_path, "a") as tf:
            tf.write('\n\n' + args.experiment_note + '\n')
            tf.write(au_pros_001_df.to_markdown(index=False))


def build_parser():
    parser = argparse.ArgumentParser(
        description='HDFR + BJSB: frozen RGB/geometry anomaly detection with memory-bank retrieval and one-class score-boundary fusion.'
    )

    parser.add_argument('--method_name', default='HDFR+BJSB', type=str,
                        choices=['DINO', 'Point_MAE', 'HDFR+BJSB', 'DINO+Point_MAE'],
                        help='Anomaly detection method. DINO+Point_MAE is kept as the legacy alias for HDFR+BJSB.')
    parser.add_argument('--max_sample', default=500, type=int,
                        help='Maximum number of normal training samples per class.')
    parser.add_argument('--memory_bank', default='multiple', type=str,
                        choices=["multiple"],
                        help='Memory-bank mode.')

    parser.add_argument('--rgb_backbone_name', default='vit_base_patch8_224_dino', type=str,
                        choices=['vit_base_patch8_224_dino', 'vit_base_patch8_224', 'vit_base_patch8_224_in21k',
                                 'vit_small_patch8_224_dino', 'vit_base_patch14_dinov2.lvd142m',
                                 'vit_small_patch14_dinov2.lvd142m'],
                        help='RGB backbone name from timm.')
    parser.add_argument('--xyz_backbone_name', default='Point_MAE', type=str,
                        help='Geometry backbone name.')
    parser.add_argument('--rgb_pretrained', dest='rgb_pretrained', action='store_true',
                        help='Enable pretrained RGB backbone weights (may download)')
    parser.add_argument('--no_rgb_pretrained', dest='rgb_pretrained', action='store_false',
                        help='Disable pretrained RGB backbone weights')
    parser.set_defaults(rgb_pretrained=True)
    parser.add_argument('--rgb_checkpoint_path', default='', type=str,
                        help='Local checkpoint path for RGB backbone (optional)')
    parser.add_argument('--xyz_pretrained', dest='xyz_pretrained', action='store_true',
                        help='Enable pretrained XYZ backbone weights (Point-MAE/BERT)')
    parser.add_argument('--no_xyz_pretrained', dest='xyz_pretrained', action='store_false',
                        help='Disable pretrained XYZ backbone weights')
    parser.set_defaults(xyz_pretrained=True)
    parser.add_argument('--xyz_checkpoint_path', default='checkpoints/pointmae_pretrain.pth', type=str,
                        help='Checkpoint path for Point-MAE (optional)')
    parser.add_argument('--xyz_checkpoint_path_pb', default='checkpoints/Point-BERT.pth', type=str,
                        help='Checkpoint path for Point-BERT (optional)')

    parser.add_argument('--group_size', default=128, type=int,
                        help='Point group size of Point Transformer.')
    parser.add_argument('--num_group', default=1024, type=int,
                        help='Point groups number of Point Transformer.')
    parser.add_argument('--random_state', default=None, type=int,
                        help='Random seed for coreset projection and reproducible sampling.')
    parser.add_argument('--dataset_type', default='mvtec3d', type=str,
                        choices=['mvtec3d', 'eyecandies'],
                        help='Dataset type for training or testing')
    parser.add_argument('--dataset', default=None, type=str,
                        choices=['mvtec3d', 'eyecandies'],
                        help='Alias for --dataset_type')
    parser.add_argument('--class_name', default=None, type=str,
                        help='Run a single class only (default: all classes)')
    parser.add_argument('--dataset_path', default='datasets/mvtec_3d', type=str,
                        help='Dataset root path.')
    parser.add_argument('--dataset_root', default=None, type=str,
                        help='Dataset root path for registry datasets (defaults to dataset_path)')
    parser.add_argument('--xyz_s_lambda', default=1.0, type=float,
                        help='Image-level score scale for the geometry branch.')
    parser.add_argument('--xyz_smap_lambda', default=1.0, type=float,
                        help='Pixel-level score-map scale for the geometry branch.')
    parser.add_argument('--rgb_s_lambda', default=0.20, type=float,
                        help='Image-level score scale for the RGB branch.')
    parser.add_argument('--rgb_smap_lambda', default=0.25, type=float,
                        help='Pixel-level score-map scale for the RGB branch.')

    parser.add_argument('--coreset_eps', default=0.9, type=float,
                        help='Random-projection distortion tolerance used during coreset selection.')
    parser.add_argument('--f_coreset', default=0.15, type=float,
                        help='Fraction of patch features kept in the coreset memory bank.')
    parser.add_argument('--ocsvm_nu', default=0.18, type=float,
                        help='Nu parameter for the one-class SVM score boundary.')
    parser.add_argument('--ocsvm_maxiter', default=1000, type=int,
                        help='Maximum iterations for the one-class SVM solver.')
    parser.add_argument('--fusion_rule', default='bjsb', type=str,
                        choices=['bjsb', 'bjsb_v1', 'ws', 'bjsb_v2'],
                        help='Image-level fusion. bjsb: original pipeline (OCSVM fitted in-sample, unchanged). '
                             'bjsb_v1 / ws / bjsb_v2 run the score-export pipeline (score_pipeline.py): v1 = the '
                             'same OCSVM on reweighted scores, ws = lambda-weighted sum, v2 = max over modalities of '
                             'the anomaly-map maximum z-scored with held-out normal statistics.')
    parser.add_argument('--pixel_fusion', default='ws', type=str,
                        choices=['bjsb_v1', 'ws', 'ws_labelfree', 'zcal_max', 'zcal_mean'],
                        help='Pixel-level fusion for the score-export pipeline: bjsb_v1 (OCSVM on all training '
                             'pixels), ws (lambda-weighted sum), ws_labelfree (weights 1/std of held-out normal '
                             'pixels), zcal_max / zcal_mean (held-out z-scored maps, max / mean).')
    parser.add_argument('--seed', default=0, type=int,
                        help='Global seed (drives the coreset random projection). 0 reproduces the original runs.')
    parser.add_argument('--fix_norm_stats', default=False, action='store_true',
                        help='Standardise each modality with its own scalar mean/std (the original code uses '
                             'mean(xyz_lib) for RGB and std(rgb_lib) for XYZ).')
    parser.add_argument('--dump_scores', default='', type=str,
                        help='Score-export pipeline: directory for per-class score/anomaly-map dumps.')
    parser.add_argument('--rgb_layer_agg', default='wsum', type=str,
                        choices=['wsum', 'mean', 'concat', 'concat_rp', 'max'],
                        help='HDFR layer aggregation. wsum is the paper setting.')
    parser.add_argument('--rgb_pool_to', default=0, type=int,
                        help='Average-pool the RGB patch grid to N x N (pooling control). 0 = off.')
    parser.add_argument('--dino_multi_layer', default=False, action='store_true',
                        help='Apply HDFR multi-layer aggregation to the DINO ViT-B/8 backbone too.')
    parser.add_argument('--xyz_layer_agg', default='concat', type=str, choices=['concat', 'wsum'],
                        help='Point-MAE layer aggregation. concat is the paper setting.')
    parser.add_argument('--xyz_layer_weights', default=None, type=float, nargs='+',
                        help='Weights for --xyz_layer_agg wsum (default uniform).')
    parser.add_argument('--memory_backend', default='knn', type=str, choices=['knn', 'pca_residual'],
                        help='Score-export pipeline: knn = coreset memory bank (the method); pca_residual = '
                             'control, patch score = residual norm to the principal subspace of the standardised '
                             'training patches (both modalities).')
    parser.add_argument('--pca_var', default=0.95, type=float,
                        help='Explained-variance fraction kept by --memory_backend pca_residual.')
    parser.add_argument('--pca_k', default=0, type=int,
                        help='Number of principal components for --memory_backend pca_residual (0 = use --pca_var).')
    parser.add_argument('--blur_sigma', default=4.0, type=float,
                        help='Gaussian smoothing radius of the anomaly maps (4 = paper setting; 0 = none). Does not '
                             'change the memory bank.')
    parser.add_argument('--train_drop_frac', default=0.0, type=float,
                        help='Score-export pipeline: randomly drop this fraction of the training images before the '
                             'memory bank is built (training-subset resampling).')
    parser.add_argument('--train_drop_seed', default=0, type=int,
                        help='Seed of the --train_drop_frac subset.')

    parser.add_argument('--img_process_method', default='cpu_v1', type=str,
                        help='Image preprocessing backend.')
    parser.add_argument('--cpu_core_num', default=6, type=int,
                        help='Number of CPU threads used by PyTorch.')
    parser.add_argument('--batch_size', default=1, type=int,
                        help='DataLoader batch size (mvtec3d/eyecandies)')
    parser.add_argument('--num_workers', default=6, type=int,
                        help='DataLoader worker count')
    parser.add_argument('--prefetch_factor', default=6, type=int,
                        help='DataLoader prefetch_factor (num_workers>0)')
    parser.add_argument('--pin_memory', dest='pin_memory', action='store_true',
                        help='Enable DataLoader pinned memory.')
    parser.add_argument('--no_pin_memory', dest='pin_memory', action='store_false',
                        help='Disable DataLoader pinned memory.')
    parser.set_defaults(pin_memory=True)
    parser.add_argument('--cache_features_dir', type=str, default=None,
                        help='Feature cache directory used by --cache_features_mode.')
    parser.add_argument('--cache_features_mode', type=str, default='auto',
                        choices=['off', 'load', 'save', 'auto'],
                        help='Feature cache mode: off/load/save/auto. auto loads when present, otherwise saves.')
    parser.add_argument('--cache_features_ignore_meta', default=False, action='store_true',
                        help='Load the latest class cache even if metadata differs. Use only for reproduction audits.')
    parser.add_argument('--experiment_note', default='', type=str,
                        help='Optional note appended to result tables.')
    parser.add_argument('--coreset_dtype', default='FP16', type=str,
                        help='Internal dtype used for coreset selection.')
    parser.add_argument('--train_with_validation', default=False, action='store_true',
                        help='Use a validation split when supported by the dataset.')
    parser.add_argument('--dist_method_s', default='l2', type=str, choices=['l1', 'l2', 'cos_dist'],
                        help='Distance metric used for anomaly scoring.')
    parser.add_argument('--dist_method_coreset', default='l2', type=str, choices=['l1', 'l2', 'cos_dist'],
                        help='Distance metric used during coreset selection.')

    parser.add_argument('--use_depth', default=False, action='store_true',
                        help='Use the depth/XYZ tensor as RGB input for depth-only ablations.')
    parser.add_argument('--use_gpu_dist', default=False, action='store_true',
                        help='Use GPU distance computation when available.')
    parser.add_argument('--xyz_eval_mode', default=False, action='store_true',
                        help='Run Point-MAE in eval mode (disables its DropPath, rate 0.1) so geometry features are '
                             'deterministic. Off by default to reproduce the original results.')
    parser.add_argument('--xyz_no_droppath', default=False, action='store_true',
                        help='Disable only the DropPath modules of Point-MAE (deterministic geometry features) while '
                             'keeping its BatchNorm in per-sample training mode as in the original pipeline. '
                             '--xyz_eval_mode also switches BatchNorm to the pre-training running statistics.')
    parser.add_argument('--xyz_torch_knn', default=False, action='store_true',
                        help='Use exact torch KNN for Point-MAE grouping instead of knn_cuda (much faster; only '
                             'tie-breaking between equidistant points can differ).')

    # Modality controls
    parser.add_argument('--modality_available', default='both', type=str,
                        choices=['both', 'rgb_only', 'xyz_only'],
                        help='Available modality at inference time.')
    parser.add_argument('--use_multimodal_fusion', default=False, action='store_true',
                        help='Use dict-sample multimodal dataset adapters for RGB/XYZ/IR/Depth inputs.')

    parser.add_argument('--modalities', default='rgb,xyz', type=str,
                        help='Comma-separated modality list, e.g. rgb,xyz,ir,depth.')
    parser.add_argument('--missing_prob', default=0.0, type=float,
                        help='Probability of randomly dropping a modality during training.')
    parser.add_argument('--missing_policy', default='zero', type=str,
                        choices=['drop', 'zero', 'noise'],
                        help='Input policy for a missing modality.')
    parser.add_argument('--pc_num_points', default=2048, type=int,
                        help='Number of points sampled from each point cloud.')
    parser.add_argument('--pc_norm', default='unit_sphere', type=str,
                        choices=['unit_sphere', 'unit_bbox', 'none'],
                        help='Point-cloud normalization strategy.')

    parser.add_argument('--robust_eval', default=False, action='store_true',
                        help='Enable robustness evaluation.')
    parser.add_argument('--robust_trials', default=3, type=int,
                        help='Number of robustness evaluation trials.')
    parser.add_argument('--rgb_noise_type', default='none', type=str,
                        choices=['none', 'gaussian', 'blur', 'jpeg'],
                        help='RGB corruption type.')
    parser.add_argument('--rgb_noise_level', default=0.1, type=float,
                        help='RGB corruption strength.')
    parser.add_argument('--pc_corrupt_type', default='none', type=str,
                        choices=['none', 'jitter', 'dropout', 'occlusion'],
                        help='Point-cloud corruption type.')
    parser.add_argument('--pc_corrupt_level', default=0.1, type=float,
                        help='Point-cloud corruption strength.')

    parser.add_argument('--ir_corrupt_type', default='none', type=str,
                        choices=['none', 'thermal_noise', 'blur', 'drift', 'dead_pixel', 'saturation'],
                        help='IR modality corruption type.')
    parser.add_argument('--ir_corrupt_level', default=0.1, type=float,
                        help='IR modality corruption strength.')
    parser.add_argument('--depth_corrupt_type', default='none', type=str,
                        choices=['none', 'noise', 'dropout', 'quantize', 'edge_blur', 'flying_pixel'],
                        help='Depth modality corruption type.')
    parser.add_argument('--depth_corrupt_level', default=0.1, type=float,
                        help='Depth modality corruption strength.')

    parser.add_argument('--misalign_type', default='none', type=str,
                        choices=['none', 'shift', 'rotation', 'scale'],
                        help='Cross-modal misalignment type.')
    parser.add_argument('--misalign_level', default=0.1, type=float,
                        help='Cross-modal misalignment strength in [0, 1].')
    parser.add_argument('--misalign_reference', default='rgb', type=str,
                        help='Reference modality for misalignment tests.')
    parser.add_argument('--misalign_target', default='xyz', type=str,
                        help='Target modality for misalignment tests.')

    parser.add_argument('--robust_eval_mode', default='standard', type=str,
                        choices=['standard', 'extended', 'misalignment', 'full'],
                        help='Robustness protocol: standard (RGB+XYZ), extended (+IR/Depth), misalignment, or full.')

    parser.add_argument('--rgb_size', default=392, type=int,
                        help='Images size for model')
    parser.add_argument('--xyz_size', default=224, type=int,
                        help='XYZ size for model')
    parser.add_argument('--gt_size', default=392, type=int,
                        help='gt size for model')

    parser.add_argument('--save_feature_for_fusion', default=False, action='store_true')
    parser.add_argument('--save_path', type=str)
    parser.add_argument('--save_path_frgb_xyz', type=str)
    parser.add_argument('--save_path_rgb_fxyz', type=str)
    parser.add_argument('--save_frgb_xyz', default=False, action='store_true')
    parser.add_argument('--save_rgb_fxyz', default=False, action='store_true')
    parser.add_argument('--save_results', dest='save_results', action='store_true',
                        help='Write aggregate result tables under results/.')
    parser.add_argument('--no_save_results', dest='save_results', action='store_false',
                        help='Do not write aggregate result tables.')
    parser.set_defaults(save_results=True)

    parser.add_argument('--save_raw_results', default=False, action='store_true')
    parser.add_argument('--save_seg_results', default=False, action='store_true')

    parser.add_argument('--backbone', type=str, default='dinov2',
                        choices=['dino', 'dinov2', 'dinov3'],
                        help='Backbone shortcut '
                             '(dino=vit_base_patch8_224_dino, '
                             'dinov2 is selected by --dinov2_variant, dinov3 by --dinov3_variant; '
                             'dinov3 needs timm>=1.0.20 and patch-16 inputs, e.g. --rgb_size 448 for a 28x28 grid).')
    parser.add_argument('--dinov3_variant', type=str, default='vit_l16',
                        choices=['vit_s16', 'vit_b16', 'vit_l16'],
                        help='DINOv3 variant (LVD-1689M weights). HDFR layers/weights are taken from '
                             '--dinov2_fetch_layers/--dinov2_layer_weights for every backbone.')
    parser.add_argument('--dinov2_variant', type=str, default='vit_b14',
                        choices=['vit_s14', 'vit_b14', 'vit_l14'],
                        help='DINOv2 variant '
                             '(vit_s14=ViT-S/14 384dim, vit_b14=ViT-B/14 768dim, vit_l14=ViT-L/14 1024dim)')
    parser.add_argument('--dinov2_multi_layer', dest='dinov2_multi_layer', action='store_true',
                        help='Enable HDFR multi-layer DINOv2 aggregation with unchanged output dimension.')
    parser.add_argument('--no_dinov2_multi_layer', dest='dinov2_multi_layer', action='store_false',
                        help='Disable HDFR multi-layer DINOv2 aggregation.')
    parser.set_defaults(dinov2_multi_layer=True)
    parser.add_argument('--dinov2_fetch_layers', type=int, nargs='+', default=[8, 10, 11],
                        help='Zero-indexed DINOv2 block indices used by HDFR.')
    parser.add_argument('--dinov2_layer_weights', type=float, nargs='+', default=[0.25, 0.35, 0.40],
                        help='HDFR layer weights; must match --dinov2_fetch_layers and sum to 1.')
    parser.add_argument('--xyz_fetch_layers', type=int, nargs='+', default=None,
                        help='Point-MAE TransformerEncoder layer indices. The default keeps two layers to preserve 1152 dimensions.')

    return parser


def finalize_args(args):
    if args.backbone == 'dinov2':
        _dinov2_map = {
            'vit_s14': 'vit_small_patch14_dinov2.lvd142m',
            'vit_b14': 'vit_base_patch14_dinov2.lvd142m',
            'vit_l14': 'vit_large_patch14_dinov2.lvd142m',
        }
        args.rgb_backbone_name = _dinov2_map.get(
            args.dinov2_variant, 'vit_small_patch14_dinov2.lvd142m'
        )
        print(f"[Backbone] DINOv2 selected: {args.rgb_backbone_name}")
    elif args.backbone == 'dinov3':
        _dinov3_map = {
            'vit_s16': 'vit_small_patch16_dinov3.lvd1689m',
            'vit_b16': 'vit_base_patch16_dinov3.lvd1689m',
            'vit_l16': 'vit_large_patch16_dinov3.lvd1689m',
        }
        args.rgb_backbone_name = _dinov3_map[args.dinov3_variant]
        print(f"[Backbone] DINOv3 selected: {args.rgb_backbone_name}")
    elif args.backbone == 'dino':
        args.rgb_backbone_name = 'vit_base_patch8_224_dino'
        print(f"[Backbone] DINO selected: {args.rgb_backbone_name}")
    if args.dataset is not None:
        args.dataset_type = args.dataset
    if args.dataset_path is not None:
        if "..." in args.dataset_path:
            raise ValueError("dataset_path contains '...'. Replace it with a real dataset path.")
        ds_path = Path(args.dataset_path).expanduser()
        if not ds_path.exists():
            raise ValueError(f"dataset_path does not exist: {ds_path}")
    if args.dataset_root is None or args.dataset_root == '':
        args.dataset_root = args.dataset_path
    if isinstance(args.modalities, str):
        args.modalities = [m.strip() for m in args.modalities.split(',') if m.strip()]
    modality_map = {
        'pc': 'xyz',
        'pointcloud': 'xyz',
        'point_cloud': 'xyz',
        'infrared': 'ir',
        'thermal': 'ir',
        'depth_map': 'depth',
        'depthmap': 'depth',
    }
    normalized = []
    for mod in args.modalities:
        key = modality_map.get(mod.lower(), mod.lower())
        if key not in normalized:
            normalized.append(key)
    args.modalities = normalized
    if (len(args.modalities) > 2 or any(m in args.modalities for m in ['ir', 'depth'])) and not args.use_multimodal_fusion:
        args.use_multimodal_fusion = True
    _print_run_summary(args)
    cpu_num = args.cpu_core_num
    from utils.utils import set_multithreading
    set_multithreading(cpu_num)
    return args


if __name__ == '__main__':
    args = finalize_args(build_parser().parse_args())
    run_3d_ads(args)
