import torch
import numpy as np
import os
import math

from feature_extractors.features import Features
from utils.mvtec3d_util import organized_pc_to_unorganized_pc


def _ensure_single_pc(pc, name):
    if pc is None:
        raise ValueError(f"{name} is required for point cloud features.")
    if pc.dim() == 4:
        pc = pc[0]
    if pc.dim() != 3:
        raise ValueError(f"{name} must be [3, H, W] or [B, 3, H, W], got {tuple(pc.shape)}.")
    return pc


def organized_pc_to_unorganized_pc_no_zeros_single(organized_pc):
    organized_pc_np = organized_pc.permute(1, 2, 0).cpu().numpy()  # H W 3
    unorganized_pc = organized_pc_to_unorganized_pc(organized_pc=organized_pc_np)  # H*W 3
    nonzero_indices = np.nonzero(np.all(unorganized_pc != 0, axis=1))[0]
    unorganized_pc_no_zeros = torch.tensor(unorganized_pc[nonzero_indices, :]).unsqueeze(dim=0).permute(0, 2, 1)
    return unorganized_pc_no_zeros, nonzero_indices


def organized_pc_to_unorganized_pc_no_zeros(sample):
    if isinstance(sample, dict):
        organized_pc = sample.get("xyz")
    else:
        organized_pc = sample[1]  # B 3 H W

    if organized_pc is None:
        raise ValueError("xyz is required for point cloud features.")

    if organized_pc.dim() == 3:
        organized_pc = organized_pc.unsqueeze(0)

    batch_size = organized_pc.size(0)

    if batch_size == 1:
        return organized_pc_to_unorganized_pc_no_zeros_single(organized_pc[0])
    else:
        unorganized_pc_list = []
        nonzero_indices_list = []
        for i in range(batch_size):
            pc, indices = organized_pc_to_unorganized_pc_no_zeros_single(organized_pc[i])
            unorganized_pc_list.append(pc)
            nonzero_indices_list.append(indices)
        return unorganized_pc_list, nonzero_indices_list


class RGBFeatures(Features):
    def add_sample_to_mem_bank(self, sample, class_name=None):
        self.class_name = class_name
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())
        rgb_patch, rgb_patch2 = self.get_rgb_patch(rgb_feature_maps)
        self.patch_rgb_lib.append(rgb_patch)

    def run_coreset(self):
        self.patch_rgb_lib = torch.cat(self.patch_rgb_lib, 0)  # allsamples*N784 T768
        self.rgb_mean = torch.mean(self.patch_rgb_lib)
        self.rgb_std = torch.std(self.patch_rgb_lib)
        self.patch_rgb_lib = (self.patch_rgb_lib - self.rgb_mean) / self.rgb_std

        if self.f_coreset < 1:
            self.coreset_idx = self.get_coreset_idx_randomp(self.patch_rgb_lib,
                                                            n=int(self.f_coreset * self.patch_rgb_lib.shape[0]),
                                                            eps=self.coreset_eps, lib='patch_rgb_lib',
                                                            coreset_dtype = self.coreset_dtype)
            self.patch_rgb_lib = self.patch_rgb_lib[self.coreset_idx]

    def add_sample_to_late_fusion_mem_bank(self, sample):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())

        rgb_patch, _ = self.get_rgb_patch(rgb_feature_maps)
        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))

        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        s = torch.tensor([[self.args.rgb_s_lambda * s_rgb]])
        s_map = torch.cat([self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 50176, 2

        self.s_lib.append(s)
        self.s_map_lib.append(s_map)

    def predict(self, sample, mask, label, rgb_path):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())
        rgb_patch = torch.cat(rgb_feature_maps, 1)
        rgb_patch = rgb_patch.reshape(rgb_patch.shape[1], -1).T

        self.compute_s_s_map(rgb_patch, mask, label, center,
                             neighbor_idx, nonzero_indices, unorganized_pc_no_zeros.contiguous(), center_idx, rgb_path)

    def compute_s_s_map(self, rgb_patch, mask, label, center, neighbour_idx, nonzero_indices, xyz, center_idx, rgb_path):
        """
        center: point group center position
        neighbour_idx: each group point index
        nonzero_indices: point indices of original point clouds
        xyz: nonzero point clouds
        """

        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))
        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        s = torch.tensor([[self.args.rgb_s_lambda * s_rgb]])
        s_map = torch.cat([self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 2 224 224 to 224 448 to 448 224

        s = torch.tensor(self.detect_fuser.score_samples(s))
        s_map = torch.tensor(self.seg_fuser.score_samples(s_map))
        s_map = s_map.view(1, self.gt_size, self.gt_size)

        self.image_preds.append(s.numpy())
        self.image_labels.append(label)
        self.pixel_preds.extend(s_map.flatten().numpy())
        self.pixel_labels.extend(mask.flatten().numpy())
        self.predictions.append(s_map.detach().cpu().squeeze().numpy())
        self.gts.append(mask.detach().cpu().squeeze().numpy())

        self.img_name.append(rgb_path)

        if self.args.save_seg_results:
            print(rgb_path)
            seg_save_path = rgb_path[0]
            seg_save_path = seg_save_path.replace('mvtec_3d','segmentation')
            seg_save_path = seg_save_path.replace('png', 'pt')

            slash = seg_save_path.rfind('/')
            dic = seg_save_path[:slash]
            if not os.path.exists(dic):
                os.makedirs(dic)
            torch.save(s_map, seg_save_path)


class DepthFeatures(Features):
    def add_sample_to_mem_bank(self, sample, class_name=None):
        self.class_name = class_name
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        depth_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[2],
                                                                                                     unorganized_pc_no_zeros.contiguous())
        rgb_patch, rgb_patch2 = self.get_rgb_patch(depth_feature_maps)
        self.patch_rgb_lib.append(rgb_patch)


    def run_coreset(self):
        self.patch_rgb_lib = torch.cat(self.patch_rgb_lib, 0)  # allsamples*N784 T768
        self.rgb_mean = torch.mean(self.patch_rgb_lib)
        self.rgb_std = torch.std(self.patch_rgb_lib)
        self.patch_rgb_lib = (self.patch_rgb_lib - self.rgb_mean) / self.rgb_std

        if self.f_coreset < 1:
            self.coreset_idx = self.get_coreset_idx_randomp(self.patch_rgb_lib,
                                                            n=int(self.f_coreset * self.patch_rgb_lib.shape[0]),
                                                            eps=self.coreset_eps, lib='patch_rgb_lib',
                                                            coreset_dtype = self.coreset_dtype)
            self.patch_rgb_lib = self.patch_rgb_lib[self.coreset_idx]

    def add_sample_to_late_fusion_mem_bank(self, sample):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        depth_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[2],
                                                                                                     unorganized_pc_no_zeros.contiguous())

        rgb_patch, _ = self.get_rgb_patch(depth_feature_maps)
        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))

        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        s = torch.tensor([[self.args.rgb_s_lambda * s_rgb]])
        s_map = torch.cat([self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 50176, 2

        self.s_lib.append(s)
        self.s_map_lib.append(s_map)

    def predict(self, sample, mask, label, rgb_path):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        depth_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[2],
                                                                                                     unorganized_pc_no_zeros.contiguous())
        rgb_patch, rgb_patch2 = self.get_rgb_patch(depth_feature_maps)

        self.compute_s_s_map(rgb_patch, mask, label, center,
                             neighbor_idx, nonzero_indices, unorganized_pc_no_zeros.contiguous(), center_idx)

    def compute_s_s_map(self, rgb_patch, mask, label, center, neighbour_idx,
                        nonzero_indices, xyz, center_idx):
        """
        center: point group center position
        neighbour_idx: each group point index
        nonzero_indices: point indices of original point clouds
        xyz: nonzero point clouds
        """

        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))
        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        s = torch.tensor([[self.args.rgb_s_lambda * s_rgb]])
        s_map = torch.cat([self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 2 224 224 to 224 448 to 448 224

        s = torch.tensor(self.detect_fuser.score_samples(s))
        s_map = torch.tensor(self.seg_fuser.score_samples(s_map))
        s_map = s_map.view(1, self.gt_size, self.gt_size)

        self.image_preds.append(s.numpy())
        self.image_labels.append(label)
        self.pixel_preds.extend(s_map.flatten().numpy())
        self.pixel_labels.extend(mask.flatten().numpy())
        self.predictions.append(s_map.detach().cpu().squeeze().numpy())
        self.gts.append(mask.detach().cpu().squeeze().numpy())


class PointFeatures(Features):
    # img, resized_organized_pc, resized_depth_map_3channel, gt[:1], label, rgb_path
    def add_sample_to_mem_bank(self, sample, class_name=None):
        self.class_name = class_name
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        # __call__ rgb, xyz
        # rgb_features = B 768 28 28 xyz_features= B 1152 128 center= B G xyz oidx= B G M 1 cidx B G 1 inter B 1152 N
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())
        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)
        self.patch_xyz_lib.append(xyz_patch)

    def run_coreset(self):
        self.patch_xyz_lib = torch.cat(self.patch_xyz_lib, 0)  # allsamples*N3136, T1152
        self.xyz_mean = torch.mean(self.patch_xyz_lib)
        self.xyz_std = torch.std(self.patch_xyz_lib)
        self.patch_xyz_lib = (self.patch_xyz_lib - self.xyz_mean) / self.xyz_std

        if self.f_coreset < 1:
            self.coreset_idx = self.get_coreset_idx_randomp(self.patch_xyz_lib,
                                                            n=int(self.f_coreset * self.patch_xyz_lib.shape[0]),
                                                            eps=self.coreset_eps, lib='patch_xyz_lib',
                                                            coreset_dtype = self.coreset_dtype)
            self.patch_xyz_lib = self.patch_xyz_lib[self.coreset_idx]

    def add_sample_to_late_fusion_mem_bank(self, sample):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())

        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)

        # 2D dist, normalization because patch_xyz/rgb_lib has been concat and normalized in run coreset
        xyz_patch = (xyz_patch - self.xyz_mean) / self.xyz_std
        dist_xyz = self.calculate_dist(xyz_patch, self.patch_xyz_lib)

        xyz_feat_size = (int(math.sqrt(xyz_patch.shape[0])), int(math.sqrt(xyz_patch.shape[0])))
        # s=1 smap=1 1 224 224
        s_xyz, s_map_xyz = self.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')

        s = torch.tensor([[self.args.xyz_s_lambda * s_xyz]])
        s_map = torch.cat([self.args.xyz_smap_lambda * s_map_xyz],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 50176, 2

        self.s_lib.append(s)
        self.s_map_lib.append(s_map)

    def predict(self, sample, mask, label, rgb_path):
        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        # __call__ rgb, xyz
        # rgb_features = B 768 28 28 xyz_features= B 1152 128 center= B G xyz oidx= B G M 1 cidx B G 1 inter B 1152 N
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(sample[0],
                                                                                                     unorganized_pc_no_zeros.contiguous())

        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)

        self.compute_s_s_map(xyz_patch, mask, label, center,
                             neighbor_idx, nonzero_indices, unorganized_pc_no_zeros.contiguous(), center_idx, rgb_path)

    def compute_s_s_map(self, xyz_patch, mask, label, center, neighbour_idx,
                        nonzero_indices, xyz, center_idx, rgb_path):
        """
        center: point group center position
        neighbour_idx: each group point index
        nonzero_indices: point indices of original point clouds
        xyz: nonzero point clouds
        """

        # 2D dist
        xyz_patch = (xyz_patch - self.xyz_mean) / self.xyz_std  # normalization
        dist_xyz = self.calculate_dist(xyz_patch, self.patch_xyz_lib)

        xyz_feat_size = (int(math.sqrt(xyz_patch.shape[0])), int(math.sqrt(xyz_patch.shape[0])))
        s_xyz, s_map_xyz = self.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')

        s = torch.tensor([[self.args.xyz_s_lambda * s_xyz]])
        s_map = torch.cat([self.args.xyz_smap_lambda * s_map_xyz],
                          dim=0).squeeze().reshape(1, -1).permute(1, 0)  # 2 224 224 to 224 448 to 448 224

        s = torch.tensor(self.detect_fuser.score_samples(s))
        s_map = torch.tensor(self.seg_fuser.score_samples(s_map))
        s_map = s_map.view(1, self.gt_size, self.gt_size)

        self.image_preds.append(s.numpy())
        self.image_labels.append(label)
        self.pixel_preds.extend(s_map.flatten().numpy())
        self.pixel_labels.extend(mask.flatten().numpy())
        self.predictions.append(s_map.detach().cpu().squeeze().numpy())
        self.gts.append(mask.detach().cpu().squeeze().numpy())

        self.img_name.append(rgb_path)

        if self.args.save_seg_results:
            print(rgb_path)
            seg_save_path = rgb_path[0]
            seg_save_path = seg_save_path.replace('mvtec_3d','segmentation')
            seg_save_path = seg_save_path.replace('png', 'pt')

            slash = seg_save_path.rfind('/')
            dic = seg_save_path[:slash]
            if not os.path.exists(dic):
                os.makedirs(dic)
            torch.save(s_map, seg_save_path)


class DoubleRGBPointFeatures(Features):
    def _warn_skip_no_xyz(self, stage, class_name=None):
        if not hasattr(self, "_skip_no_xyz_count"):
            self._skip_no_xyz_count = 0
        self._skip_no_xyz_count += 1

        if self._skip_no_xyz_count <= 5:
            cls = class_name or self.class_name or "unknown"
            print(f"[WARN] [HDFR+BJSB:{stage}] class={cls} skip sample: no valid xyz point cloud.")
            print("       This class requires a 3D point cloud input. Please ensure dataset has xyz data.")

    def _get_rgb_xyz(self, sample):
        if isinstance(sample, dict):
            rgb = sample.get('rgb')
            xyz = sample.get('xyz')
        else:
            rgb = sample[0] if len(sample) > 0 else None
            xyz = sample[1] if len(sample) > 1 else None
        return rgb, xyz

    def _get_unorganized_pc(self, sample, stage="general", class_name=None):
        organized_pc = None
        if isinstance(sample, dict):
            organized_pc = sample.get("xyz")
        elif isinstance(sample, (list, tuple)) and len(sample) > 1:
            organized_pc = sample[1]

        if organized_pc is None:
            self._warn_skip_no_xyz(stage, class_name=class_name)
            return None, None

        unorganized_pc_no_zeros, nonzero_indices = organized_pc_to_unorganized_pc_no_zeros(sample)
        if unorganized_pc_no_zeros.shape[-1] == 0:
            self._warn_skip_no_xyz(stage, class_name=class_name)
            return None, None
        return unorganized_pc_no_zeros, nonzero_indices

    # img, resized_organized_pc, resized_depth_map_3channel, gt[:1], label, rgb_path
    def add_sample_to_mem_bank(self, sample, class_name=None):
        self.class_name = class_name
        if not hasattr(self, '_modality_logged'):
            self._modality_logged = True
            if self.modality_available != 'both':
                print(f"[Modality] Running with modality_available={self.modality_available}")
        # if self.args.use_depth:
        #     sample[0] = sample[2]
        unorganized_pc_no_zeros, nonzero_indices = self._get_unorganized_pc(sample, stage="train", class_name=class_name)
        if unorganized_pc_no_zeros is None:
            return

        rgb, xyz = self._get_rgb_xyz(sample)
        if self.args.use_depth:
            rgb = xyz
        if rgb is None or xyz is None:
            self._warn_skip_no_xyz(stage="train", class_name=class_name)
            return
        # __call__ rgb, xyz
        # rgb_features = B 768 28 28 xyz_features= B 1152 128 center= B G xyz oidx= B G M 1 cidx B G 1 inter B 1152 N
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(rgb,
                                                                                                     unorganized_pc_no_zeros.contiguous())

        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)
        rgb_patch, rgb_patch2 = self.get_rgb_patch(rgb_feature_maps)

        if self.args.save_feature_for_fusion:
            self.class_name = class_name
            if not os.path.exists(self.args.save_path):
                os.makedirs(self.args.save_path)
            if not os.path.exists(self.args.save_path+'/train'):
                os.makedirs(self.args.save_path+'/train')
            if not os.path.exists(self.args.save_path + '/test'):
                os.makedirs(self.args.save_path + '/test')
            patch = torch.cat([xyz_patch, rgb_patch2], dim=1)  # 3136 768+1152
            torch.save(patch, os.path.join(self.args.save_path, 'train', class_name + str(self.ins_id) + '.pt'))
            self.ins_id += 1

        if self.args.save_frgb_xyz:
            self.class_name = class_name
            if not os.path.exists(self.args.save_path_frgb_xyz):
                os.makedirs(self.args.save_path_frgb_xyz)
            if not os.path.exists(self.args.save_path_frgb_xyz+'/train'):
                os.makedirs(self.args.save_path_frgb_xyz+'/train')
                os.makedirs(self.args.save_path_frgb_xyz + '/train/frgb')
                os.makedirs(self.args.save_path_frgb_xyz + '/train/xyz')
            if not os.path.exists(self.args.save_path_frgb_xyz + '/test'):
                os.makedirs(self.args.save_path_frgb_xyz + '/test')
                os.makedirs(self.args.save_path_frgb_xyz + '/test/frgb')
                os.makedirs(self.args.save_path_frgb_xyz + '/test/xyz')
            organized_pc_to_save = xyz.squeeze()
            assert tuple(organized_pc_to_save.shape) == (3, self.xyz_size, self.xyz_size)
            torch.save(rgb_patch2, os.path.join(self.args.save_path_frgb_xyz, 'train/frgb', class_name + str(self.ins_id2) + '_frgb.pt'))
            torch.save(organized_pc_to_save, os.path.join(self.args.save_path_frgb_xyz, 'train/xyz', class_name + str(self.ins_id2) + '_xyz.pt'))
            self.ins_id2 += 1

        if self.args.save_rgb_fxyz:
            if not os.path.exists(self.args.save_path_rgb_fxyz):
                os.makedirs(self.args.save_path_rgb_fxyz)
            if not os.path.exists(self.args.save_path_rgb_fxyz+'/train'):
                os.makedirs(self.args.save_path_rgb_fxyz+'/train')
                os.makedirs(self.args.save_path_rgb_fxyz + '/train/rgb')
                os.makedirs(self.args.save_path_rgb_fxyz + '/train/fxyz')
            if not os.path.exists(self.args.save_path_rgb_fxyz + '/test'):
                os.makedirs(self.args.save_path_rgb_fxyz + '/test')
                os.makedirs(self.args.save_path_rgb_fxyz + '/test/rgb')
                os.makedirs(self.args.save_path_rgb_fxyz + '/test/fxyz')

            xyz_patch2828 = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices, get_2828=True)
            rgb_to_save = rgb.squeeze()
            assert tuple(xyz_patch2828.shape) == (784, 768)
            assert tuple(xyz_patch.shape) == (3136, 768)
            assert tuple(rgb_to_save.shape) == (3, self.rgb_size, self.rgb_size)

            torch.save(xyz_patch,
                       os.path.join(self.args.save_path_rgb_fxyz, 'train/fxyz', class_name + str(self.ins_id3) + '_hfxyz.pt'))
            torch.save(xyz_patch2828,
                       os.path.join(self.args.save_path_rgb_fxyz, 'train/fxyz', class_name + str(self.ins_id3) + '_lfxyz.pt'))
            torch.save(rgb_to_save,
                       os.path.join(self.args.save_path_rgb_fxyz, 'train/rgb', class_name + str(self.ins_id3) + '_rgb.pt'))
            self.ins_id3 += 1
        self.patch_xyz_lib.append(xyz_patch)
        self.patch_rgb_lib.append(rgb_patch)

    def run_coreset(self):
        n_img = len(self.patch_xyz_lib)
        self.patch_xyz_lib = torch.cat(self.patch_xyz_lib, 0)  # allsamples*N3136, T1152
        self.patch_rgb_lib = torch.cat(self.patch_rgb_lib, 0)  # allsamples*N784 T768

        if getattr(self.args, 'fix_norm_stats', False):
            # each modality is standardised with its own scalar statistics
            self.xyz_mean = torch.mean(self.patch_xyz_lib)
            self.xyz_std = torch.std(self.patch_xyz_lib)
            self.rgb_mean = torch.mean(self.patch_rgb_lib)
            self.rgb_std = torch.std(self.patch_rgb_lib)
        else:
            self.xyz_mean = torch.mean(self.patch_xyz_lib)
            self.xyz_std = torch.std(self.patch_rgb_lib)
            self.rgb_mean = torch.mean(self.patch_xyz_lib)
            self.rgb_std = torch.std(self.patch_rgb_lib)

        self.patch_xyz_lib = (self.patch_xyz_lib - self.xyz_mean) / self.xyz_std
        self.patch_rgb_lib = (self.patch_rgb_lib - self.rgb_mean) / self.rgb_std

        self.coreset_idx_by_lib = {'n_img': n_img}
        if self.f_coreset < 1:
            self.coreset_idx = self.get_coreset_idx_randomp(self.patch_xyz_lib,
                                                            n=int(self.f_coreset * self.patch_xyz_lib.shape[0]),
                                                            eps=self.coreset_eps, lib='patch_xyz_lib',
                                                            coreset_dtype=self.coreset_dtype)
            self.coreset_idx_by_lib['xyz'] = self.coreset_idx
            self.patch_xyz_lib = self.patch_xyz_lib[self.coreset_idx]
            self.coreset_idx = self.get_coreset_idx_randomp(self.patch_rgb_lib,
                                                            n=int(self.f_coreset * self.patch_rgb_lib.shape[0]),
                                                            eps=self.coreset_eps, lib='patch_rgb_lib',
                                                            coreset_dtype=self.coreset_dtype)
            self.coreset_idx_by_lib['rgb'] = self.coreset_idx
            self.patch_rgb_lib = self.patch_rgb_lib[self.coreset_idx]

    def add_sample_to_late_fusion_mem_bank(self, sample):
        rgb, xyz = self._get_rgb_xyz(sample)
        if self.args.use_depth:
            rgb = xyz
        if rgb is None or xyz is None:
            self._warn_skip_no_xyz(stage="late_fusion", class_name=self.class_name)
            return
        unorganized_pc_no_zeros, nonzero_indices = self._get_unorganized_pc(sample, stage="late_fusion", class_name=self.class_name)
        if unorganized_pc_no_zeros is None:
            return
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(rgb,
                                                                                                     unorganized_pc_no_zeros.contiguous())

        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)

        rgb_patch = torch.cat(rgb_feature_maps, 1)
        rgb_patch = rgb_patch.reshape(rgb_patch.shape[1], -1).T  # N784 T768

        # 2D dist, normalization because patch_xyz/rgb_lib has been concat and normalized in run coreset
        xyz_patch = (xyz_patch - self.xyz_mean) / self.xyz_std
        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_xyz = self.calculate_dist(xyz_patch, self.patch_xyz_lib)
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))
        xyz_feat_size = (int(math.sqrt(xyz_patch.shape[0])), int(math.sqrt(xyz_patch.shape[0])))
        # s=1 smap=1 1 224 224
        s_xyz, s_map_xyz = self.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')
        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        if self.modality_available == 'rgb_only':
            s_xyz = torch.tensor(0.0)
            s_map_xyz = torch.zeros_like(s_map_xyz)
        elif self.modality_available == 'xyz_only':
            s_rgb = torch.tensor(0.0)
            s_map_rgb = torch.zeros_like(s_map_rgb)

        s = torch.tensor([[self.args.xyz_s_lambda * s_xyz, self.args.rgb_s_lambda * s_rgb]])

        s_map = torch.cat([self.args.xyz_smap_lambda * s_map_xyz, self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(2, -1).permute(1, 0)  # 50176, 2

        self.s_lib.append(s)
        self.s_map_lib.append(s_map)

    def predict(self, sample, mask, label, rgb_path):
        unorganized_pc_no_zeros, nonzero_indices = self._get_unorganized_pc(sample, stage="predict", class_name=self.class_name)
        if unorganized_pc_no_zeros is None:
            return

        rgb, xyz = self._get_rgb_xyz(sample)
        if self.args.use_depth:
            rgb = xyz
        if rgb is None or xyz is None:
            return
        if rgb is None:
            return
        # __call__ rgb, xyz
        # rgb_features = B 768 28 28 xyz_features= B 1152 128 center= B G xyz oidx= B G M 1 cidx B G 1 inter B 1152 N
        rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = self(rgb,
                                                                                                     unorganized_pc_no_zeros.contiguous())

        xyz_patch = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)

        rgb_patch, rgb_patch2 = self.get_rgb_patch(rgb_feature_maps)

        if self.args.save_feature_for_fusion:
            patch_save = torch.cat([xyz_patch, rgb_patch2], dim=1)
            torch.save(patch_save, os.path.join(self.args.save_path, 'test', self.class_name + str(self.ins_id) + '.pt'))
            self.ins_id += 1

        if self.args.save_frgb_xyz:
            organized_pc_to_save = xyz.squeeze()  # 3 224 224
            torch.save(rgb_patch2, os.path.join(self.args.save_path_frgb_xyz, 'test/frgb', self.class_name + str(self.ins_id2) + '_frgb.pt'))
            torch.save(organized_pc_to_save, os.path.join(self.args.save_path_frgb_xyz, 'test/xyz', self.class_name + str(self.ins_id2) + '_xyz.pt'))
            self.ins_id2 += 1

        if self.args.save_rgb_fxyz:
            xyz_patch2828 = self.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices, get_2828=True)
            rgb_to_save = rgb.squeeze()
            torch.save(xyz_patch,
                       os.path.join(self.args.save_path_rgb_fxyz, 'test/fxyz', self.class_name + str(self.ins_id3) + '_hfxyz.pt'))
            torch.save(xyz_patch2828,
                       os.path.join(self.args.save_path_rgb_fxyz, 'test/fxyz', self.class_name + str(self.ins_id3) + '_lfxyz.pt'))
            torch.save(rgb_to_save,
                       os.path.join(self.args.save_path_rgb_fxyz, 'test/rgb', self.class_name + str(self.ins_id3) + '_rgb.pt'))
            self.ins_id3 += 1

        self.compute_s_s_map(xyz_patch, rgb_patch, mask, label, center,
                             neighbor_idx, nonzero_indices, unorganized_pc_no_zeros.contiguous(), center_idx, rgb_path)

    def compute_s_s_map(self, xyz_patch, rgb_patch, mask, label, center, neighbour_idx, nonzero_indices, xyz, center_idx, rgb_path):
        """
        center: point group center position
        neighbour_idx: each group point index
        nonzero_indices: point indices of original point clouds
        xyz: nonzero point clouds
        """

        # 2D dist
        xyz_patch = (xyz_patch - self.xyz_mean) / self.xyz_std  # normalization
        rgb_patch = (rgb_patch - self.rgb_mean) / self.rgb_std
        dist_xyz = self.calculate_dist(xyz_patch, self.patch_xyz_lib)
        dist_rgb = self.calculate_dist(rgb_patch, self.patch_rgb_lib)

        rgb_feat_size = (int(math.sqrt(rgb_patch.shape[0])), int(math.sqrt(rgb_patch.shape[0])))
        xyz_feat_size = (int(math.sqrt(xyz_patch.shape[0])), int(math.sqrt(xyz_patch.shape[0])))
        s_xyz, s_map_xyz = self.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')
        s_rgb, s_map_rgb = self.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')

        if self.modality_available == 'rgb_only':
            s_xyz = torch.tensor(0.0)
            s_map_xyz = torch.zeros_like(s_map_xyz)
        elif self.modality_available == 'xyz_only':
            s_rgb = torch.tensor(0.0)
            s_map_rgb = torch.zeros_like(s_map_rgb)

        s = torch.tensor([[self.args.xyz_s_lambda * s_xyz, self.args.rgb_s_lambda * s_rgb]])
        s_map = torch.cat([self.args.xyz_smap_lambda * s_map_xyz, self.args.rgb_smap_lambda * s_map_rgb],
                          dim=0).squeeze().reshape(2, -1).permute(1, 0)  # 2 224 224 to 224 448 to 448 224
        # print(s)
        s = torch.tensor(self.detect_fuser.score_samples(s))

        s_map = torch.tensor(self.seg_fuser.score_samples(s_map))

        s_map = s_map.view(1, self.gt_size, self.gt_size)

        if isinstance(s, torch.Tensor):
            s_np = s.detach().cpu().numpy()
        else:
            s_np = np.array(s)
        if s_np.ndim == 0:
            s_np = s_np.reshape(1)
        self.image_preds.append(s_np)
        self.image_labels.append(label)
        self.pixel_preds.extend(s_map.flatten().numpy())
        self.pixel_labels.extend(mask.flatten().numpy())
        self.predictions.append(s_map.detach().cpu().squeeze().numpy())
        self.gts.append(mask.detach().cpu().squeeze().numpy())

        self.img_name.append(rgb_path)

        if self.args.save_seg_results:
            print(rgb_path)
            seg_save_path = rgb_path[0]
            seg_save_path = seg_save_path.replace('mvtec_3d','segmentation')
            seg_save_path = seg_save_path.replace('png', 'pt')

            slash = seg_save_path.rfind('/')
            dic = seg_save_path[:slash]
            if not os.path.exists(dic):
                os.makedirs(dic)
            torch.save(s_map, seg_save_path)
