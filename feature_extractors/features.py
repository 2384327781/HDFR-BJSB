import torch
import numpy as np
import os
import json
import hashlib
from tqdm import tqdm
from matplotlib import pyplot as plt
from sklearn import random_projection, linear_model
from sklearn.metrics import roc_auc_score
import math
import cupy as cp
from cupyx.scipy.spatial import distance


from models.models import Model
from models.pointnet2_utils import interpolating_points
from utils.utils import set_seeds, KNNGaussianBlur
from utils.au_pro_util import calculate_au_pro


class Features(torch.nn.Module):
    def __init__(self, args, image_size=224, f_coreset=0.1, coreset_eps=0.9):
        super().__init__()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_gpu_dist = getattr(args, 'use_gpu_dist', False)
        self.deep_feature_extractor = Model(
            device=self.device,
            rgb_backbone_name=args.rgb_backbone_name,
            xyz_backbone_name=args.xyz_backbone_name,
            group_size=args.group_size,
            num_group=args.num_group,
            rgb_pretrained=getattr(args, 'rgb_pretrained', True),
            rgb_checkpoint_path=getattr(args, 'rgb_checkpoint_path', ''),
            rgb_img_size=getattr(args, 'rgb_size', None),
            xyz_pretrained=getattr(args, 'xyz_pretrained', True),
            xyz_checkpoint_path=getattr(args, 'xyz_checkpoint_path', 'checkpoints/pointmae_pretrain.pth'),
            xyz_checkpoint_path_pb=getattr(args, 'xyz_checkpoint_path_pb', 'checkpoints/Point-BERT.pth'),
            dinov2_multi_layer=getattr(args, 'dinov2_multi_layer', False),
            dinov2_fetch_layers=getattr(args, 'dinov2_fetch_layers', None),
            dinov2_layer_weights=getattr(args, 'dinov2_layer_weights', None),
            xyz_fetch_layers=getattr(args, 'xyz_fetch_layers', None),
        )
        self.deep_feature_extractor.to(self.device)
        # ablation switches (defaults reproduce the paper pipeline)
        self.deep_feature_extractor.rgb_layer_agg = getattr(args, 'rgb_layer_agg', 'wsum')
        self.deep_feature_extractor.rgb_pool_to = getattr(args, 'rgb_pool_to', 0)
        self.deep_feature_extractor.dino_multi_layer = getattr(args, 'dino_multi_layer', False)
        xyz_backbone = getattr(self.deep_feature_extractor, 'xyz_backbone', None)
        if xyz_backbone is not None:
            xyz_backbone.layer_agg = getattr(args, 'xyz_layer_agg', 'concat')
            xyz_backbone.layer_weights = getattr(args, 'xyz_layer_weights', None)
        if getattr(args, 'xyz_eval_mode', False) and xyz_backbone is not None:
            xyz_backbone.eval()
        if getattr(args, 'xyz_no_droppath', False) and xyz_backbone is not None:
            from timm.models.layers import DropPath
            for module in xyz_backbone.modules():
                if isinstance(module, DropPath):
                    module.eval()  # DropPath is the identity outside training; BatchNorm stays in training mode
        if getattr(args, 'xyz_torch_knn', False) and hasattr(xyz_backbone, 'group_divider'):
            from models.models import _TorchKNN
            divider = xyz_backbone.group_divider
            divider._modules.pop('knn', None)  # knn_cuda's KNN is a registered child nn.Module
            object.__setattr__(divider, 'knn', _TorchKNN(k=divider.group_size, transpose_mode=True))

        self.args = args
        self.class_name = None
        self.rgb_size = args.rgb_size
        self.xyz_size = args.xyz_size
        self.gt_size = args.gt_size

        self.f_coreset = args.f_coreset
        self.coreset_eps = args.coreset_eps

        self.coreset_dtype = args.coreset_dtype
        self.class_name = None

        self.modality_available = getattr(args, 'modality_available', 'both')

        sigma = getattr(args, 'blur_sigma', 4)
        # anomaly-map smoothing (radius 4 = paper setting); 0 disables it (sensitivity study, bank unaffected)
        self.blur = KNNGaussianBlur(sigma) if sigma > 0 else (lambda m: m[0])
        self.n_reweight = 3
        set_seeds(getattr(args, 'seed', 0))  # --seed drives the coreset's random projection (numpy global RNG)
        self.patch_xyz_lib = []
        self.patch_rgb_lib = []
        self.patch_fusion_lib = []
        self.patch_lib = []
        self.patch_share_lib = []
        self.patch_non_share_lib = []
        self.random_state = args.random_state

        self.xyz_dim = 0
        self.rgb_dim = 0

        self.xyz_mean = 0
        self.xyz_std = 0
        self.rgb_mean = 0
        self.rgb_std = 0
        self.fusion_mean = 0
        self.fusion_std = 0

        self.share_mean = 0
        self.share_std = 0
        self.non_share_mean = 0
        self.non_share_std = 0

        self.average = torch.nn.AvgPool2d(3, stride=1)  # torch.nn.AvgPool2d(1, stride=1) #
        self.resize28 = torch.nn.AdaptiveAvgPool2d((28, 28))
        self.resize56 = torch.nn.AdaptiveAvgPool2d((56, 56))

        self.image_preds = list()
        self.image_labels = list()
        self.pixel_preds = list()
        self.pixel_labels = list()
        self.gts = []
        self.predictions = []
        self.image_rocauc = 0
        self.pixel_rocauc = 0
        self.au_pro = 0
        self.au_pro_001 = 0
        self.au_pro_100 = 0
        self.ins_id = 0
        self.ins_id2 = 0
        self.ins_id3 = 0
        self.rgb_layernorm = torch.nn.LayerNorm(768, elementwise_affine=False)

        # BJSB: bimodal joint score boundary via One-Class SVM on the 2D score space
        self.detect_fuser = linear_model.SGDOneClassSVM(random_state=42, nu=args.ocsvm_nu, max_iter=args.ocsvm_maxiter)
        self.seg_fuser = linear_model.SGDOneClassSVM(random_state=42, nu=args.ocsvm_nu, max_iter=args.ocsvm_maxiter)

        self.s_lib = []
        self.s_map_lib = []

        self.img_name = []
        self.save_num = 0

        self.cache_features_dir = getattr(args, 'cache_features_dir', None) or os.path.join("results", "feature_cache")
        self.cache_features_mode = getattr(args, 'cache_features_mode', 'off')
        self.cache_features_ignore_meta = getattr(args, 'cache_features_ignore_meta', False)
        self._cache_loaded = False
        self._cache_contains_coreset = False
        self._cache_path = None

    def __call__(self, rgb=None, xyz=None, out_type="rgb+xyz", return_cpu=True):
        if out_type == "rgb+xyz":
            # __call__ rgb, xyz in 1 3 224 224, 1 3 224*224-zero
            rgb = rgb.to(self.device)
            xyz = xyz.to(self.device)
            with torch.no_grad():
                # rgb_features = B 768 28 28 xyz_features= B 1152 128 center= B G xyz oriidx= B G M 1 center_idx B G 1
                rgb_feature_maps, xyz_feature_maps, center, ori_idx, center_idx = self.deep_feature_extractor(rgb, xyz)

            interpolate = True
            if interpolate:
                # upsampled points data, [B, D', N] B T1152 N224*224-zero out
                # xyz = 1 3 N224*224-zero center = B G 3 to B 3 G xyz_feature_maps=B T1152 G128 in B T1152 N224*224-zero out
                interpolated_feature_maps = interpolating_points(xyz, center.permute(0, 2, 1), xyz_feature_maps)

            rgb_feature_maps = [rgb_feature_maps]
            xyz_feature_maps = [xyz_feature_maps]
            if return_cpu:
                xyz_feature_maps = [fmap.to("cpu") for fmap in xyz_feature_maps]
                rgb_feature_maps = [fmap.to("cpu") for fmap in rgb_feature_maps]
                if interpolate:
                    interpolated_feature_maps = interpolated_feature_maps.to("cpu")

            if interpolate:
                return rgb_feature_maps, xyz_feature_maps, center, ori_idx, center_idx, interpolated_feature_maps
            else:
                return rgb_feature_maps, xyz_feature_maps, center, ori_idx, center_idx
        elif out_type == 'rgb':
            rgb = rgb.to(self.device)
            with torch.no_grad():
                rgb_feature_maps = self.deep_feature_extractor(rgb=rgb, out_type=out_type)
            rgb_feature_maps = [rgb_feature_maps]
            if return_cpu:
                rgb_feature_maps = [fmap.to("cpu") for fmap in rgb_feature_maps]
            return rgb_feature_maps
        elif out_type == 'xyz':
            xyz = xyz.to(self.device)
            with torch.no_grad():
                xyz_feature_maps, center, ori_idx, center_idx = self.deep_feature_extractor(rgb=None, xyz=xyz, out_type=out_type)
            interpolated_feature_maps = interpolating_points(xyz, center.permute(0, 2, 1), xyz_feature_maps)
            xyz_feature_maps = [xyz_feature_maps]
            if return_cpu:
                interpolated_feature_maps = interpolated_feature_maps.to("cpu")
                xyz_feature_maps = [fmap.to("cpu") for fmap in xyz_feature_maps]
            return xyz_feature_maps, center, ori_idx, center_idx, interpolated_feature_maps

    def get_rgb_patch(self, rgb_feature_maps):
        rgb_patch = torch.cat(rgb_feature_maps, 1)  # 1 T768 28 28
        rgb_patch = rgb_patch.reshape(rgb_patch.shape[1], -1).T  # N784 T768
        rgb_patch_size = int(math.sqrt(rgb_patch.shape[0]))  # sqrt(B*N)
        # B*N784 T768 in to T768 B*N784 to B =1 T768 28 28 to T768 56 56
        rgb_patch2 = self.resize56(rgb_patch.permute(1, 0).reshape(-1, rgb_patch_size, rgb_patch_size))  # 768 56 56
        rgb_patch2 = rgb_patch2.reshape(rgb_patch.shape[1], -1).T  # 3136 768
        return rgb_patch, rgb_patch2

    def get_xyz_patch(self, xyz_feature_maps, interpolated_pc, nonzero_indices, get_2828=False):
        xyz_patch = torch.cat(xyz_feature_maps, 1)  # xyz_patch= 1 1152 128
        xyz_patch_full = torch.zeros((1, interpolated_pc.shape[1], self.xyz_size * self.xyz_size),
                                     dtype=xyz_patch.dtype, device=interpolated_pc.device)  # 1 1152 N224*224
        xyz_patch_full[:, :, nonzero_indices] = interpolated_pc  # only pick non-zero points
        xyz_patch_full_2d = xyz_patch_full.view(1, interpolated_pc.shape[1], self.xyz_size, self.xyz_size)
        # 1 1152 800 800 in 1, 1152, 798, 798 to 1, 1152, 56, 56 out
        xyz_patch_full_resized = self.resize56(self.average(xyz_patch_full_2d))
        xyz_patch = xyz_patch_full_resized.reshape(xyz_patch_full_resized.shape[1], -1).T  # N3136, T1152

        if get_2828:
            xyz_patch_full_resized2 = self.resize28(self.average(xyz_patch_full_2d))
            xyz_patch2 = xyz_patch_full_resized2.reshape(xyz_patch_full_resized2.shape[1], -1).T  # 3136 1152
            return xyz_patch2
        else:
            return xyz_patch

    def calculate_dist(self, single_patch, patch_lib):
        assert len(single_patch.shape) == 2
        assert len(patch_lib.shape) == 2
        use_gpu = self.use_gpu_dist and torch.cuda.is_available()
        if use_gpu and isinstance(patch_lib, torch.Tensor) and patch_lib.is_cuda:
            device = patch_lib.device
            single_patch = single_patch.to(device)
            if self.args.dist_method_s == 'l2':
                dist = torch.cdist(single_patch, patch_lib)
            elif self.args.dist_method_s == 'l1':
                dist = torch.cdist(single_patch, patch_lib, p=1)
            elif self.args.dist_method_s == 'cos_dist':
                single_patch = torch.nn.functional.normalize(single_patch, dim=1)
                patch_lib = torch.nn.functional.normalize(patch_lib, dim=1)
                dist = 1 - single_patch @ patch_lib.T
            else:
                raise NotImplementedError
        else:
            if self.args.dist_method_s == 'l2':
                dist = torch.cdist(single_patch, patch_lib)
            elif self.args.dist_method_s == 'l1':
                single_patch_gpu = cp.asarray(single_patch)
                patch_lib_gpu = cp.asarray(patch_lib)
                dist = distance.cdist(single_patch, patch_lib, 'minkowski', p=1.).toDlpack()
                dist = torch.utils.dlpack.from_dlpack(dist).cpu()
            elif self.args.dist_method_s == 'cos_dist':
                single_patch_gpu = cp.asarray(single_patch)
                patch_lib_gpu = cp.asarray(patch_lib)
                dist = distance.cdist(single_patch, patch_lib, 'cosine').toDlpack()
                dist = torch.utils.dlpack.from_dlpack(dist).cpu()
            else:
                raise NotImplementedError
        return dist

    def _build_feature_cache_meta(self, class_name):
        meta = self._base_feature_cache_meta(class_name)
        # Flags added later are recorded only when set, so caches built without them keep their key.
        for flag in ('xyz_eval_mode', 'xyz_no_droppath', 'xyz_torch_knn', 'fix_norm_stats', 'dino_multi_layer'):
            if getattr(self.args, flag, False):
                meta[flag] = True
        for key, default in (('seed', 0), ('rgb_layer_agg', 'wsum'), ('rgb_pool_to', 0), ('xyz_layer_agg', 'concat'),
                             ('xyz_layer_weights', None), ('train_drop_frac', 0.0), ('train_drop_seed', 0),
                             ('memory_backend', 'knn')):
            val = getattr(self.args, key, default)
            if val != default:
                meta[key] = val
        return meta

    def _base_feature_cache_meta(self, class_name):
        args = self.args
        dataset_path = getattr(args, 'dataset_path', None)
        dataset_root = getattr(args, 'dataset_root', None)
        return {
            "version": 1,
            "class_name": class_name,
            "dataset_type": getattr(args, 'dataset_type', None) or getattr(args, 'dataset', None),
            "dataset_path": os.path.abspath(dataset_path) if dataset_path else None,
            "dataset_root": os.path.abspath(dataset_root) if dataset_root else None,
            "method_name": getattr(args, 'method_name', None),
            "rgb_backbone_name": getattr(args, 'rgb_backbone_name', None),
            "xyz_backbone_name": getattr(args, 'xyz_backbone_name', None),
            "backbone": getattr(args, 'backbone', None),
            "dinov2_variant": getattr(args, 'dinov2_variant', None),
            "dinov2_multi_layer": bool(getattr(args, 'dinov2_multi_layer', False)),
            "dinov2_fetch_layers": list(getattr(args, 'dinov2_fetch_layers', []) or []),
            "dinov2_layer_weights": list(getattr(args, 'dinov2_layer_weights', []) or []),
            "xyz_fetch_layers": list(getattr(args, 'xyz_fetch_layers', []) or []),
            "rgb_checkpoint_path": getattr(args, 'rgb_checkpoint_path', None),
            "xyz_checkpoint_path": getattr(args, 'xyz_checkpoint_path', None),
            "xyz_checkpoint_path_pb": getattr(args, 'xyz_checkpoint_path_pb', None),
            "rgb_pretrained": bool(getattr(args, 'rgb_pretrained', True)),
            "xyz_pretrained": bool(getattr(args, 'xyz_pretrained', True)),
            "rgb_size": getattr(args, 'rgb_size', None),
            "xyz_size": getattr(args, 'xyz_size', None),
            "gt_size": getattr(args, 'gt_size', None),
            "max_sample": getattr(args, 'max_sample', None),
            "group_size": getattr(args, 'group_size', None),
            "num_group": getattr(args, 'num_group', None),
            "f_coreset": getattr(args, 'f_coreset', None),
            "coreset_eps": getattr(args, 'coreset_eps', None),
            "coreset_dtype": getattr(args, 'coreset_dtype', None),
            "random_state": getattr(args, 'random_state', None),
            "fusion_rule": getattr(args, 'fusion_rule', 'bjsb'),
            "ocsvm_nu": getattr(args, 'ocsvm_nu', None),
            "rgb_s_lambda": getattr(args, 'rgb_s_lambda', None),
            "rgb_smap_lambda": getattr(args, 'rgb_smap_lambda', None),
            "xyz_s_lambda": getattr(args, 'xyz_s_lambda', None),
            "xyz_smap_lambda": getattr(args, 'xyz_smap_lambda', None),
            "use_depth": bool(getattr(args, 'use_depth', False)),
            "modality_available": getattr(args, 'modality_available', 'both'),
            "dist_method_s": getattr(args, 'dist_method_s', None),
            "dist_method_coreset": getattr(args, 'dist_method_coreset', None),
        }

    def _feature_cache_key(self, meta):
        meta_str = json.dumps(meta, sort_keys=True, ensure_ascii=True, default=str)
        return hashlib.md5(meta_str.encode("utf-8")).hexdigest()

    def _feature_cache_path(self, class_name, meta):
        os.makedirs(self.cache_features_dir, exist_ok=True)
        key = self._feature_cache_key(meta)
        return os.path.join(self.cache_features_dir, f"hdfr_bjsb_{class_name}_{key}.pt")

    def _find_existing_feature_cache(self, class_name):
        if not os.path.isdir(self.cache_features_dir):
            return None
        prefixes = (f"hdfr_bjsb_{class_name}_", f"imgeosf_{class_name}_")
        candidates = [
            os.path.join(self.cache_features_dir, name)
            for name in os.listdir(self.cache_features_dir)
            if name.endswith(".pt") and name.startswith(prefixes)
        ]
        if not candidates:
            return None
        return max(candidates, key=os.path.getmtime)

    def _feature_cache_meta_compatible(self, cached_meta, current_meta):
        if self.cache_features_ignore_meta:
            return True
        return cached_meta == current_meta

    def _move_loaded_feature_cache(self):
        # A fresh run keeps the memory banks and normalization stats on the CPU (features come back
        # with return_cpu=True), so a loaded cache stays there too; moving only part of it to the GPU
        # caused device mismatches in add_sample_to_late_fusion_mem_bank / compute_single_s_s_map.
        for name in ("patch_rgb_lib", "patch_xyz_lib", "rgb_mean", "rgb_std", "xyz_mean", "xyz_std"):
            val = getattr(self, name, None)
            if isinstance(val, torch.Tensor):
                setattr(self, name, val.cpu())

    def load_feature_cache(self, class_name):
        mode = (self.cache_features_mode or "off").lower()
        if mode not in ("load", "auto"):
            return False

        meta = self._build_feature_cache_meta(class_name)
        path = self._feature_cache_path(class_name, meta)
        if not os.path.exists(path) and self.cache_features_ignore_meta:
            alt_path = self._find_existing_feature_cache(class_name)
            if alt_path:
                path = alt_path
        if not os.path.exists(path):
            return False

        try:
            payload = torch.load(path, map_location="cpu")
        except Exception as exc:
            print(f"[CACHE] Failed to load feature cache: {path}. Error: {exc}")
            return False
        if not isinstance(payload, dict) or "meta" not in payload:
            print(f"[CACHE] Invalid feature cache format: {path}")
            return False
        if not self._feature_cache_meta_compatible(payload.get("meta"), meta):
            print(f"[CACHE] Feature cache meta mismatch, skip: {path}")
            return False

        patch_libs = payload.get("patch_libs", {})
        self.patch_rgb_lib = patch_libs.get("rgb", [])
        self.patch_xyz_lib = patch_libs.get("xyz", [])
        stats = payload.get("stats", {})
        self.rgb_mean = stats.get("rgb_mean", self.rgb_mean)
        self.rgb_std = stats.get("rgb_std", self.rgb_std)
        self.xyz_mean = stats.get("xyz_mean", self.xyz_mean)
        self.xyz_std = stats.get("xyz_std", self.xyz_std)
        self._cache_contains_coreset = bool(payload.get("contains_coreset", False))
        self.coreset_idx_by_lib = payload.get("coreset_idx", {}) or {}
        self._cache_loaded = True
        self._cache_path = path
        self._move_loaded_feature_cache()
        print(f"[CACHE] Loaded feature cache: {path}")
        return True

    def save_feature_cache(self, class_name):
        mode = (self.cache_features_mode or "off").lower()
        if mode not in ("save", "auto"):
            return False
        if not isinstance(self.patch_rgb_lib, torch.Tensor) or not self.patch_rgb_lib.numel():
            print("[CACHE] Skip saving: patch_rgb_lib is empty.")
            return False
        if not isinstance(self.patch_xyz_lib, torch.Tensor) or not self.patch_xyz_lib.numel():
            print("[CACHE] Skip saving: patch_xyz_lib is empty.")
            return False

        meta = self._build_feature_cache_meta(class_name)
        path = self._feature_cache_path(class_name, meta)

        def cpu_tensor(value):
            if torch.is_tensor(value):
                return value.detach().cpu()
            return value

        payload = {
            "meta": meta,
            "contains_coreset": True,
            "coreset_idx": {k: cpu_tensor(v) for k, v in getattr(self, "coreset_idx_by_lib", {}).items()},
            "patch_libs": {
                "rgb": cpu_tensor(self.patch_rgb_lib),
                "xyz": cpu_tensor(self.patch_xyz_lib),
            },
            "stats": {
                "rgb_mean": cpu_tensor(self.rgb_mean),
                "rgb_std": cpu_tensor(self.rgb_std),
                "xyz_mean": cpu_tensor(self.xyz_mean),
                "xyz_std": cpu_tensor(self.xyz_std),
            },
        }

        try:
            os.makedirs(self.cache_features_dir, exist_ok=True)
            torch.save(payload, path)
        except Exception as exc:
            print(f"[CACHE] Failed to save feature cache: {path}. Error: {exc}")
            return False

        self._cache_path = path
        self._cache_loaded = True
        self._cache_contains_coreset = True
        print(f"[CACHE] Saved feature cache: {path}")
        return True

    def add_sample_to_mem_bank(self, sample):
        raise NotImplementedError

    def predict(self, sample, mask, label, rgb_path):
        raise NotImplementedError

    def add_sample_to_late_fusion_mem_bank(self, sample):
        raise NotImplementedError

    def interpolate_points(self, rgb, xyz):
        with torch.no_grad():
            rgb_feature_maps, xyz_feature_maps, center, ori_idx, center_idx = self.deep_feature_extractor(rgb, xyz)
        return xyz_feature_maps, center, xyz

    def compute_s_s_map(self, xyz_patch, rgb_patch, fusion_patch, feature_map_dims, mask, label, center, neighbour_idx,
                        nonzero_indices, xyz, center_idx):
        raise NotImplementedError

    def compute_single_s_s_map(self, patch, dist, feature_map_dims, modal='xyz'):
        # s_xyz, s_map_xyz = self.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')
        min_val, min_idx = torch.min(dist, dim=1)
        s_idx = torch.argmax(min_val)
        # print('dist',dist)
        # print('min_val', min_val)
        s_star = torch.max(min_val)


        # reweighting
        m_test = patch[s_idx].unsqueeze(0)  # anomalous patch 1 1 token

        if modal == 'xyz':
            m_star = self.patch_xyz_lib[min_idx[s_idx]].unsqueeze(0)  # closest neighbour
            w_dist = self.calculate_dist(m_star, self.patch_xyz_lib)  # find knn to m_star pt.1
        elif modal == 'rgb':
            m_star = self.patch_rgb_lib[min_idx[s_idx]].unsqueeze(0)  # closest neighbour
            w_dist = self.calculate_dist(m_star, self.patch_rgb_lib)  # find knn to m_star pt.1
        elif modal == 'share':
            m_star = self.patch_share_lib[min_idx[s_idx]].unsqueeze(0)  # closest neighbour
            w_dist = self.calculate_dist(m_star, self.patch_share_lib)  # find knn to m_star pt.1
        elif modal == 'non_share':
            m_star = self.patch_non_share_lib[min_idx[s_idx]].unsqueeze(0)  # closest neighbour
            w_dist = self.calculate_dist(m_star, self.patch_non_share_lib)  # find knn to m_star pt.1
        elif modal == 'fusion':
            m_star = self.patch_fusion_lib[min_idx[s_idx]].unsqueeze(0)  # closest neighbour
            w_dist = self.calculate_dist(m_star, self.patch_fusion_lib)  # find knn to m_star pt.1

        # pick top 3 similar features in M (itself included)
        _, nn_idx = torch.topk(w_dist, k=self.n_reweight, largest=False)  # pt.2 1 3

        # sparse reweight
        # if modal=='rgb':
        #     _, nn_idx = torch.topk(w_dist, k=self.n_reweight, largest=False)  # pt.2
        # else:
        #     _, nn_idx = torch.topk(w_dist, k=4*self.n_reweight, largest=False)  # pt.2

        # if modal=='xyz':
        #     m_star_knn = torch.linalg.norm(m_test - self.patch_xyz_lib[nn_idx[0, 1::4]], dim=1)
        # elif modal=='rgb':
        #     m_star_knn = torch.linalg.norm(m_test - self.patch_rgb_lib[nn_idx[0, 1:]], dim=1)
        # else:
        #     m_star_knn = torch.linalg.norm(m_test - self.patch_fusion_lib[nn_idx[0, 1::4]], dim=1)
        # Softmax normalization trick as in transformers.
        # As the patch vectors grow larger, their norm might differ a lot.
        # exp(norm) can give infinities.

        # equation 7 from the paper
        if modal == 'xyz':
            # distance of abnormal point in patch and the other neighbors
            m_star_knn = torch.linalg.norm(m_test - self.patch_xyz_lib[nn_idx[0, 1:]], dim=1)
        elif modal == 'rgb':
            m_star_knn = torch.linalg.norm(m_test - self.patch_rgb_lib[nn_idx[0, 1:]], dim=1)
        elif modal == 'share':
            m_star_knn = torch.linalg.norm(m_test - self.patch_share_lib[nn_idx[0, 1:]], dim=1)
        elif modal == 'non_share':
            m_star_knn = torch.linalg.norm(m_test - self.patch_non_share_lib[nn_idx[0, 1:]], dim=1)
        elif modal == 'fusion':
            m_star_knn = torch.linalg.norm(m_test - self.patch_fusion_lib[nn_idx[0, 1:]], dim=1)

        D = torch.sqrt(torch.tensor(patch.shape[1]))  # sqrt of Token
        # kind like softmax of distance between the abnormal point & it's related feature in M, and neighbors' distance
        w = 1 - (torch.exp(s_star / D) / (torch.sum(torch.exp(m_star_knn / D))))
        # print('w', w)
        # print('s_star', s_star)
        s = w * s_star

        # segmentation map
        s_map = min_val.view(1, 1, *feature_map_dims)  # 1, 1 dim dim
        s_map = torch.nn.functional.interpolate(s_map, size=(self.gt_size, self.gt_size), mode='bilinear')  # 1 1 gt gt
        if s_map.is_cuda:
            s_map = s_map.detach().cpu()
        s_map = self.blur(s_map)

        if s.is_cuda:
            s = s.detach().cpu()
        return s, s_map

    def run_coreset(self):
        raise NotImplementedError

    def calculate_metrics(self):
        self.image_preds = np.stack(self.image_preds)
        self.image_labels = np.stack(self.image_labels)
        self.pixel_preds = np.array(self.pixel_preds)
        self.pixel_labels = np.array(self.pixel_labels)

        self.pixel_labels = (self.pixel_labels > 0.5).astype(np.float32)
        self.gts = [((gt > 0.5).astype(np.float32) if isinstance(gt, np.ndarray) else (gt > 0.5)) for gt in self.gts]

        self.img_name = np.stack(self.img_name)
        # print('\nimage_preds is:\n')
        # print(self.image_preds)
        # print('\nimage_labels is:\n')
        # print(self.image_labels)
        # print('\nimage_name is:\n')
        # print(self.img_name)
        # print(self.image_preds.shape)
        # assert len(self.image_preds.shape) == 2
        if self.args.save_raw_results:
            txt_to_save = np.concatenate((self.image_preds, self.image_labels, self.img_name), axis=1)
            np.savetxt(f'./visualization/{self.args.experiment_note}/{self.class_name}_raw_results.csv', txt_to_save, delimiter=',', fmt="%s")


        self.image_rocauc = roc_auc_score(self.image_labels, self.image_preds)
        self.pixel_rocauc = roc_auc_score(self.pixel_labels, self.pixel_preds)
        self.au_pro, _ = calculate_au_pro(self.gts, self.predictions)
        self.au_pro_001, _ = calculate_au_pro(self.gts, self.predictions, 0.01)
        self.au_pro_100, _ = calculate_au_pro(self.gts, self.predictions, 1.0)

    def reset_metrics(self):
        self.image_preds = []
        self.image_labels = []
        self.pixel_preds = []
        self.pixel_labels = []
        self.gts = []
        self.predictions = []
        self.img_name = []
        self.image_rocauc = 0
        self.pixel_rocauc = 0
        self.au_pro = 0
        self.au_pro_001 = 0
        self.au_pro_100 = 0

    # def save_prediction_maps(self, output_path, rgb_path, save_num=5):
    #     for i in range(max(save_num, len(self.predictions))):
    #         # fig = plt.figure(dpi=300)
    #         fig = plt.figure()
    #
    #         ax3 = fig.add_subplot(1, 3, 1)
    #         gt = plt.imread(rgb_path[i][0])
    #         ax3.imshow(gt)
    #
    #         ax2 = fig.add_subplot(1, 3, 2)
    #         im2 = ax2.imshow(self.gts[i], cmap=plt.cm.gray)
    #
    #         ax = fig.add_subplot(1, 3, 3)
    #         im = ax.imshow(self.predictions[i], cmap=plt.cm.jet)
    #
    #         class_dir = os.path.join(output_path, rgb_path[i][0].split('/')[-5])
    #         if not os.path.exists(class_dir):
    #             os.mkdir(class_dir)
    #
    #         ad_dir = os.path.join(class_dir, rgb_path[i][0].split('/')[-3])
    #         if not os.path.exists(ad_dir):
    #             os.mkdir(ad_dir)
    #
    #         plt.savefig(
    #             os.path.join(ad_dir, str(self.image_preds[i]) + '_pred_' + rgb_path[i][0].split('/')[-1] + '.jpg'))

    def run_late_fusion(self):
        # if mem=2 s ls B (1, mem)  s_lib ls B (50176, mem)
        self.s_lib = torch.cat(self.s_lib, 0)  # number of sample, 3
        self.s_map_lib = torch.cat(self.s_map_lib, 0)

        self.detect_fuser.fit(self.s_lib)
        self.seg_fuser.fit(self.s_map_lib)

    def get_coreset_idx_randomp(self, z_lib, n=1000, eps=0.90, coreset_dtype='FP16', force_cpu=False, lib=''):
        # maybe need to improve
        # xyz B*N3136, T1152 rgb B*N784 T768
        print(f"   Fitting random projections. Start dim = {z_lib.shape}.")
        try:
            transformer = random_projection.SparseRandomProjection(eps=eps, random_state=self.random_state)
            z_lib = torch.tensor(transformer.fit_transform(z_lib))  # B*N3136, T(1152-unknown)

            print(f"   DONE.                 Transformed dim = {z_lib.shape}.")
        except ValueError:
            print("   Error: could not project vectors. Please increase `eps`.")

        select_idx = 0
        # add initial point to coreset, zlib = N T-unknown
        last_item = z_lib[select_idx:select_idx + 1]
        coreset_idx = [torch.tensor(select_idx)]
        # calculate distance between each point in zlib and initial point N 1
        if self.args.dist_method_coreset == 'l2':
            min_distances = torch.linalg.norm(z_lib - last_item, dim=1, keepdims=True)
        elif self.args.dist_method_coreset == 'l1':
            min_distances = torch.linalg.norm(z_lib - last_item, dim=1, keepdims=True, ord=1)
        elif self.args.dist_method_coreset == 'dot':
            min_distances = torch.sum(torch.mul(z_lib, last_item), dim=1, keepdim=True)
        elif self.args.dist_method_coreset == 'cos_dist':
            min_distances = 1 - torch.cosine_similarity(z_lib, last_item)
        else:
            raise NotImplementedError

        if coreset_dtype == 'FP16':
            last_item = last_item.half()
            z_lib = z_lib.half()
            min_distances = min_distances.half()
        elif coreset_dtype == 'TF32':
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            raise NotImplementedError

        last_item = last_item.to("cuda")
        z_lib = z_lib.to("cuda")
        min_distances = min_distances.to("cuda")

        for _ in tqdm(range(n - 1), desc=f'Extracting coreset for: {lib}', mininterval=2):
            # to find n points in Mc (n-1 left)
            # calculate distance between each point in M and picked point in Mc
            if self.args.dist_method_coreset == 'l2':
                distances = torch.linalg.norm(z_lib - last_item, dim=1, keepdims=True)  # broadcasting step
            # elif self.args.dist_method_coreset == 'dot':
            #     distances = torch.sum(torch.mul(z_lib, last_item), dim=1, keepdim=True)
            elif self.args.dist_method_coreset == 'l1':
                distances = torch.linalg.norm(z_lib - last_item, dim=1, keepdims=True, ord=1)
            elif self.args.dist_method_coreset == 'cos_dist':
                distances = 1 - torch.cosine_similarity(z_lib, last_item)
            # find the smaller one of distance between each point and current point or last point
            min_distances = torch.minimum(distances, min_distances)  # iterative step
            # find the furthest point
            select_idx = torch.argmax(min_distances)  # selection step

            # bookkeeping
            last_item = z_lib[select_idx:select_idx + 1]  # update last point
            min_distances[select_idx] = 0
            coreset_idx.append(select_idx)  # stays on the GPU; one transfer at the end avoids a sync per step

        if coreset_dtype == 'TF32':
            torch.backends.cuda.matmul.allow_tf32 = False

        return torch.stack([idx.to("cuda") for idx in coreset_idx]).cpu()
