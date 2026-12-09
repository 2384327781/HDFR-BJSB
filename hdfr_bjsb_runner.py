import torch
from tqdm import tqdm
import os
import numpy as np

from feature_extractors import multiple_features
from dataset import get_data_loader
from datasets.registry import list_datasets
from feature_extractors.features import Features
from utils.robustness import (
    apply_rgb_corruption,
    apply_pc_corruption,
    apply_ir_corruption,
    apply_depth_corruption,
    apply_misalignment,
)


def get_data_loader_unified(split, class_name, args):
    dataset_type = getattr(args, 'dataset_type', 'mvtec3d')

    use_registry = dataset_type in list_datasets() and dataset_type not in ['mvtec3d', 'eyecandies']
    if use_registry:
        from datasets.registry import build_dataset
        from datasets.collate import multimodal_collate
        from torch.utils.data import DataLoader

        dataset = build_dataset(args, split=split, class_name=class_name)
        batch_size = getattr(args, 'batch_size', 1)

        num_workers = getattr(args, 'num_workers', 4)
        pin_memory = getattr(args, 'pin_memory', True)
        prefetch_factor = getattr(args, 'prefetch_factor', 4) if num_workers > 0 else None
        loader_kwargs = {
            "dataset": dataset,
            "batch_size": batch_size,
            "shuffle": (split == 'train'),
            "num_workers": num_workers,
            "collate_fn": multimodal_collate,
            "pin_memory": pin_memory,
        }
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        return DataLoader(**loader_kwargs)
    return get_data_loader(
        split, class_name=class_name,
        rgb_size=args.rgb_size, xyz_size=args.xyz_size,
        gt_size=args.gt_size, args=args
    )


class HDFRBJSBRunner():
    def __init__(self, args):
        self.args = args
        self.rgb_size = args.rgb_size
        self.xyz_size = args.xyz_size
        self.gt_size = args.gt_size
        self.count = args.max_sample
        self.use_registry = args.dataset_type in list_datasets() and args.dataset_type not in ['mvtec3d', 'eyecandies']

        if args.method_name == 'DINO':
            self.methods = {
                "DINO": multiple_features.RGBFeatures(args),
            }
        elif args.method_name == 'Point_MAE':
            self.methods = {
                "Point_MAE": multiple_features.PointFeatures(args),
            }
        elif args.method_name in ('HDFR+BJSB', 'DINO+Point_MAE'):
            self.methods = {
                args.method_name: multiple_features.DoubleRGBPointFeatures(args),
            }
        else:
            raise ValueError(f"Unknown method_name: {args.method_name}")

        if self.use_registry and args.method_name not in ('HDFR+BJSB', 'DINO+Point_MAE'):
            raise ValueError("Registry (dict-sample) datasets require --method_name HDFR+BJSB or DINO+Point_MAE.")

    def _uses_base_method(self, method, method_name):
        base_method = getattr(Features, method_name)
        bound_method = getattr(method, method_name)
        return getattr(bound_method, "__func__", bound_method) is base_method

    def _supports_late_fusion(self, method):
        return not self._uses_base_method(method, "add_sample_to_late_fusion_mem_bank")


    def _unpack_train_batch(self, batch):
        if isinstance(batch, dict):
            sample = batch
            label = batch.get("label", None)
            if isinstance(label, torch.Tensor) and label.numel() == 1:
                label = label.item()
            return sample, label
        return batch

    def _unpack_test_batch(self, batch):
        if isinstance(batch, dict):
            sample = batch
            mask = batch.get("mask", None)
            label = batch.get("label", None)
            if isinstance(label, torch.Tensor) and label.numel() == 1:
                label = label.item()
            meta = batch.get("meta", [{}])[0] if isinstance(batch.get("meta"), list) else batch.get("meta", {})
            rgb_path = meta.get("rgb_path", meta.get("sample_id", ""))
            return sample, mask, label, rgb_path
        return batch

    def _apply_missingness(self, sample):
        if not getattr(self.args, "missing_prob", 0.0):
            return sample
        if np.random.rand() >= self.args.missing_prob:
            return sample

        policy = getattr(self.args, "missing_policy", "zero")
        if isinstance(sample, dict):
            return sample

        rgb, xyz = sample[0], sample[1]
        if policy == "noise":
            rgb = rgb + torch.randn_like(rgb) * 0.01
            xyz = xyz + torch.randn_like(xyz) * 0.01
        else:
            rgb = torch.zeros_like(rgb)
            xyz = torch.zeros_like(xyz)
        return (rgb, xyz, *sample[2:])

    def _get_corruption_params_from_mode(self):
        mode = getattr(self.args, 'robust_eval_mode', 'standard')

        params = {
            'rgb_noise_type': getattr(self.args, 'rgb_noise_type', 'none'),
            'rgb_noise_level': getattr(self.args, 'rgb_noise_level', 0.0),
            'pc_corrupt_type': getattr(self.args, 'pc_corrupt_type', 'none'),
            'pc_corrupt_level': getattr(self.args, 'pc_corrupt_level', 0.0),
            'ir_corrupt_type': getattr(self.args, 'ir_corrupt_type', 'none'),
            'ir_corrupt_level': getattr(self.args, 'ir_corrupt_level', 0.0),
            'depth_corrupt_type': getattr(self.args, 'depth_corrupt_type', 'none'),
            'depth_corrupt_level': getattr(self.args, 'depth_corrupt_level', 0.0),
            'misalign_type': getattr(self.args, 'misalign_type', 'none'),
            'misalign_level': getattr(self.args, 'misalign_level', 0.0),
        }

        user_specified = (
            getattr(self.args, 'rgb_noise_type', 'none') != 'none' or
            getattr(self.args, 'pc_corrupt_type', 'none') != 'none' or
            getattr(self.args, 'ir_corrupt_type', 'none') != 'none' or
            getattr(self.args, 'depth_corrupt_type', 'none') != 'none' or
            getattr(self.args, 'misalign_type', 'none') != 'none'
        )

        if user_specified:
            return params

        if mode == 'extended':
            params['ir_corrupt_type'] = 'thermal_noise'
            params['ir_corrupt_level'] = 0.1
            params['depth_corrupt_type'] = 'noise'
            params['depth_corrupt_level'] = 0.1
        elif mode == 'misalignment':
            params['misalign_type'] = 'shift'
            params['misalign_level'] = 0.1
        elif mode == 'full':
            params['rgb_noise_type'] = 'gaussian'
            params['rgb_noise_level'] = 0.1
            params['pc_corrupt_type'] = 'jitter'
            params['pc_corrupt_level'] = 0.1
            params['ir_corrupt_type'] = 'thermal_noise'
            params['ir_corrupt_level'] = 0.1
            params['depth_corrupt_type'] = 'noise'
            params['depth_corrupt_level'] = 0.1

        return params

    def _apply_robustness(self, sample):
        if not getattr(self.args, "robust_eval", False):
            return sample

        params = self._get_corruption_params_from_mode()

        if not isinstance(sample, dict):
            rgb, xyz = sample[0], sample[1]
            rgb = apply_rgb_corruption(rgb, params['rgb_noise_type'], params['rgb_noise_level'])
            if xyz is not None:
                if xyz.dim() == 4 and xyz.shape[1] == 3:
                    b, _, h, w = xyz.shape
                    xyz_flat = xyz.permute(0, 2, 3, 1).reshape(b, -1, 3)
                    xyz_flat = apply_pc_corruption(xyz_flat, params['pc_corrupt_type'], params['pc_corrupt_level'])
                    xyz = xyz_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)
                else:
                    xyz = apply_pc_corruption(xyz, params['pc_corrupt_type'], params['pc_corrupt_level'])
            return (rgb, xyz, *sample[2:])

        sample = sample.copy()

        if sample.get("rgb") is not None:
            sample["rgb"] = apply_rgb_corruption(
                sample["rgb"],
                params['rgb_noise_type'],
                params['rgb_noise_level']
            )

        if sample.get("xyz") is not None:
            xyz = sample["xyz"]
            if xyz.dim() == 4 and xyz.shape[1] == 3:
                b, _, h, w = xyz.shape
                xyz_flat = xyz.permute(0, 2, 3, 1).reshape(b, -1, 3)
                xyz_flat = apply_pc_corruption(
                    xyz_flat,
                    params['pc_corrupt_type'],
                    params['pc_corrupt_level']
                )
                xyz = xyz_flat.reshape(b, h, w, 3).permute(0, 3, 1, 2)
            else:
                xyz = apply_pc_corruption(
                    xyz,
                    params['pc_corrupt_type'],
                    params['pc_corrupt_level']
                )
            sample["xyz"] = xyz

        if sample.get("ir") is not None:
            sample["ir"] = apply_ir_corruption(
                sample["ir"],
                params['ir_corrupt_type'],
                params['ir_corrupt_level']
            )

        if sample.get("depth") is not None:
            sample["depth"] = apply_depth_corruption(
                sample["depth"],
                params['depth_corrupt_type'],
                params['depth_corrupt_level']
            )

        if params['misalign_type'] != 'none':
            sample = apply_misalignment(
                sample,
                params['misalign_type'],
                params['misalign_level'],
                reference_modality=getattr(self.args, 'misalign_reference', 'rgb'),
                target_modality=getattr(self.args, 'misalign_target', 'xyz')
            )

        return sample

    def fit(self, class_name):
        if self.args.train_with_validation:
            train_loader = get_data_loader_unified("train_validation", class_name=class_name, args=self.args)
        else:
            train_loader = get_data_loader_unified("train", class_name=class_name, args=self.args)

        cached_methods = set()
        for method_name, method in self.methods.items():
            if hasattr(method, 'load_feature_cache'):
                if method.load_feature_cache(class_name):
                    cached_methods.add(method_name)
        if cached_methods:
            print(f"[CACHE] Loaded features for methods: {', '.join(sorted(cached_methods))}")

        if len(cached_methods) < len(self.methods):
            flag = 0
            for batch in tqdm(train_loader, desc=f'Extracting train features for class {class_name}', mininterval=2):
                sample, _ = self._unpack_train_batch(batch)
                sample = self._apply_missingness(sample)
                for method_name, method in self.methods.items():
                    if method_name in cached_methods:
                        continue
                    method.add_sample_to_mem_bank(sample, class_name=class_name)
                    flag += 1
                if flag > self.count:
                    flag = 0
                    break
        else:
            print(f"[CACHE] Skip feature extraction for class {class_name} (all methods cached).")

        for method_name, method in self.methods.items():
            if getattr(method, '_cache_loaded', False) and getattr(method, '_cache_contains_coreset', False):
                print(f'\n\n[CACHE] Using cached coreset for {method_name} on class {class_name}...')
                continue
            print(f'\n\nRunning coreset for {method_name} on class {class_name}...')
            method.run_coreset()
            if hasattr(method, 'save_feature_cache'):
                method.save_feature_cache(class_name)

        if self.args.memory_bank == 'multiple':
            flag = 0
            for batch in tqdm(train_loader, desc=f'Running late fusion for {method_name} on class {class_name}..',
                                  mininterval=2):
                sample, _ = self._unpack_train_batch(batch)
                for method_name, method in self.methods.items():
                    if not self._supports_late_fusion(method):
                        continue
                    method.add_sample_to_late_fusion_mem_bank(sample)
                    flag += 1
                if flag > self.count:
                    flag = 0
                    break

            for method_name, method in self.methods.items():
                if not self._supports_late_fusion(method):
                    continue
                print(f'\n\nTraining Decision Layer Fusion for {method_name} on class {class_name}...')
                method.run_late_fusion()

    def evaluate(self, class_name):
        image_rocaucs = dict()
        pixel_rocaucs = dict()
        au_pros = dict()
        au_pros_001 = dict()
        au_pros_100 = dict()

        test_loader = get_data_loader_unified("test", class_name=class_name, args=self.args)
        path_list = []

        def run_eval_trial():
            for method in self.methods.values():
                if hasattr(method, "reset_metrics"):
                    method.reset_metrics()
            with torch.no_grad():
                for batch in tqdm(test_loader, mininterval=1,
                                  desc=f'Extracting test features for class {class_name}'):
                    sample, mask, label, rgb_path = self._unpack_test_batch(batch)
                    sample = self._apply_robustness(sample)
                    for method in self.methods.values():
                        method.predict(sample, mask, label, rgb_path)
                        path_list.append(rgb_path)

            for method in self.methods.values():
                method.calculate_metrics()

            results = {}
            for method_name, method in self.methods.items():
                results[method_name] = {
                    "image_rocauc": method.image_rocauc,
                    "pixel_rocauc": method.pixel_rocauc,
                    "au_pro": method.au_pro,
                    "au_pro_001": method.au_pro_001,
                    "au_pro_100": method.au_pro_100,
                }
            return results

        if getattr(self.args, "robust_eval", False):
            trials = []
            for _ in range(self.args.robust_trials):
                trials.append(run_eval_trial())
            for method_name in self.methods.keys():
                image_vals = [t[method_name]["image_rocauc"] for t in trials]
                pixel_vals = [t[method_name]["pixel_rocauc"] for t in trials]
                au_pro_vals = [t[method_name]["au_pro"] for t in trials]
                au_pro_001_vals = [t[method_name]["au_pro_001"] for t in trials]
                au_pro_100_vals = [t[method_name]["au_pro_100"] for t in trials]
                image_rocaucs[method_name] = round(float(np.mean(image_vals)), 3)
                pixel_rocaucs[method_name] = round(float(np.mean(pixel_vals)), 3)
                au_pros[method_name] = round(float(np.mean(au_pro_vals)), 3)
                au_pros_001[method_name] = round(float(np.mean(au_pro_001_vals)), 3)
                au_pros_100[method_name] = round(float(np.mean(au_pro_100_vals)), 3)
                print(f'Class: {class_name}, {method_name} Image ROCAUC: {np.mean(image_vals):.3f}±{np.std(image_vals):.3f}, '
                      f'{method_name} Pixel ROCAUC: {np.mean(pixel_vals):.3f}±{np.std(pixel_vals):.3f}, '
                      f'{method_name} AU-PRO: {np.mean(au_pro_vals):.3f}±{np.std(au_pro_vals):.3f}, '
                      f'{method_name} AU-PRO@30%: {np.mean(au_pro_vals):.3f}±{np.std(au_pro_vals):.3f}, '
                      f'{method_name} AU-PRO@1%: {np.mean(au_pro_001_vals):.3f}±{np.std(au_pro_001_vals):.3f}, '
                      f'{method_name} AUPRO: {np.mean(au_pro_100_vals):.3f}±{np.std(au_pro_100_vals):.3f}')
        else:
            results = run_eval_trial()
            for method_name, method in self.methods.items():
                image_rocaucs[method_name] = round(method.image_rocauc, 3)
                pixel_rocaucs[method_name] = round(method.pixel_rocauc, 3)
                au_pros[method_name] = round(method.au_pro, 3)
                au_pros_001[method_name] = round(method.au_pro_001, 3)
                au_pros_100[method_name] = round(method.au_pro_100, 3)
                print(f'Class: {class_name}, {method_name} I-AUROC: {method.image_rocauc:.3f}, '
                      f'P-AUROC: {method.pixel_rocauc:.3f}, '
                      f'AUPRO: {method.au_pro_100:.3f}, '
                      f'AUPRO@30%: {method.au_pro:.3f}, '
                      f'AUPRO@1%: {method.au_pro_001:.3f}')

        return image_rocaucs, pixel_rocaucs, au_pros, au_pros_001, au_pros_100
