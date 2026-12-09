import torch
import numpy as np
from typing import Dict, Optional, List
import torchvision.transforms.functional as TF
from PIL import ImageFilter


def apply_rgb_corruption(rgb: torch.Tensor,
                        corruption_type: str = 'gaussian',
                        level: float = 0.1) -> torch.Tensor:
    if corruption_type == 'none':
        return rgb

    corrupted = rgb.clone()

    if corruption_type == 'gaussian':
        noise = torch.randn_like(corrupted) * level
        corrupted = corrupted + noise
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'blur':
        from torchvision.transforms import GaussianBlur
        kernel_size = int(level * 10) * 2 + 1
        blur = GaussianBlur(kernel_size=kernel_size, sigma=level * 5)
        if corrupted.dim() == 4:
            corrupted = torch.stack([blur(img) for img in corrupted])
        else:
            corrupted = blur(corrupted)

    elif corruption_type == 'jpeg':
        quality = int((1 - level) * 100)
        quality = max(1, min(100, quality))
        if corrupted.dim() == 3:
            corrupted = corrupted.unsqueeze(0)
        h, w = corrupted.shape[-2:]
        scale = max(0.1, 1 - level)
        new_h, new_w = int(h * scale), int(w * scale)
        corrupted = torch.nn.functional.interpolate(corrupted, size=(new_h, new_w), mode='bilinear')
        corrupted = torch.nn.functional.interpolate(corrupted, size=(h, w), mode='bilinear')
        if rgb.dim() == 3:
            corrupted = corrupted.squeeze(0)

    elif corruption_type == 'brightness':
        factor = 1 + (torch.rand(1).item() - 0.5) * level * 2
        corrupted = corrupted * factor
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'contrast':
        mean = corrupted.mean(dim=(-2, -1), keepdim=True)
        factor = 1 + (torch.rand(1).item() - 0.5) * level * 2
        corrupted = (corrupted - mean) * factor + mean
        corrupted = torch.clamp(corrupted, 0, 1)

    return corrupted


def apply_pc_corruption(xyz: torch.Tensor,
                       corruption_type: str = 'jitter',
                       level: float = 0.1) -> torch.Tensor:
    if corruption_type == 'none':
        return xyz

    corrupted = xyz.clone()

    if corruption_type == 'jitter':
        noise = torch.randn_like(corrupted) * level * 0.02
        corrupted = corrupted + noise

    elif corruption_type == 'dropout':
        if corrupted.dim() == 2:
            corrupted = corrupted.unsqueeze(0)
        B, N, _ = corrupted.shape
        keep_ratio = 1 - level
        num_keep = int(N * keep_ratio)

        for i in range(B):
            indices = torch.randperm(N)[:num_keep]
            kept_points = corrupted[i, indices]
            if num_keep < N:
                repeat_times = (N + num_keep - 1) // num_keep
                kept_points = kept_points.repeat(repeat_times, 1)[:N]
            corrupted[i] = kept_points

        if xyz.dim() == 2:
            corrupted = corrupted.squeeze(0)

    elif corruption_type == 'occlusion':
        if corrupted.dim() == 2:
            corrupted = corrupted.unsqueeze(0)
        B, N, _ = corrupted.shape

        for i in range(B):
            center_idx = torch.randint(0, N, (1,)).item()
            center = corrupted[i, center_idx]

            dists = torch.norm(corrupted[i] - center, dim=-1)
            threshold = dists.quantile(level)

            mask = dists > threshold
            kept_points = corrupted[i, mask]

            if kept_points.shape[0] < N:
                repeat_times = (N + kept_points.shape[0] - 1) // kept_points.shape[0]
                kept_points = kept_points.repeat(repeat_times, 1)[:N]
            corrupted[i] = kept_points

        if xyz.dim() == 2:
            corrupted = corrupted.squeeze(0)

    elif corruption_type == 'rotation':
        angle = (torch.rand(1).item() - 0.5) * level * np.pi
        cos_a, sin_a = np.cos(angle), np.sin(angle)

        rot_matrix = torch.tensor([
            [cos_a, -sin_a, 0],
            [sin_a, cos_a, 0],
            [0, 0, 1]
        ], dtype=corrupted.dtype, device=corrupted.device)

        if corrupted.dim() == 2:
            corrupted = corrupted @ rot_matrix.T
        else:
            corrupted = corrupted @ rot_matrix.T

    return corrupted


def apply_ir_corruption(ir: torch.Tensor,
                       corruption_type: str = 'thermal_noise',
                       level: float = 0.1) -> torch.Tensor:
    if corruption_type == 'none':
        return ir

    corrupted = ir.clone()

    if corruption_type == 'thermal_noise':
        poisson_noise = torch.poisson(corrupted * 100 * level) / (100 * level + 1e-8) - corrupted
        gaussian_noise = torch.randn_like(corrupted) * level * 0.1
        corrupted = corrupted + poisson_noise + gaussian_noise
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'blur':
        from torchvision.transforms import GaussianBlur
        kernel_size = int(level * 8) * 2 + 1
        blur = GaussianBlur(kernel_size=kernel_size, sigma=level * 3)
        if corrupted.dim() == 4:
            corrupted = torch.stack([blur(img) for img in corrupted])
        else:
            corrupted = blur(corrupted)

    elif corruption_type == 'drift':
        drift = (torch.rand(1).item() - 0.5) * level * 0.3
        corrupted = corrupted + drift
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'dead_pixel':
        if corrupted.dim() == 3:
            C, H, W = corrupted.shape
            num_dead = int(H * W * level * 0.01)
            dead_coords = torch.randint(0, H, (num_dead,)), torch.randint(0, W, (num_dead,))
            corrupted[:, dead_coords[0], dead_coords[1]] = 0
        else:
            B, C, H, W = corrupted.shape
            for i in range(B):
                num_dead = int(H * W * level * 0.01)
                dead_coords = torch.randint(0, H, (num_dead,)), torch.randint(0, W, (num_dead,))
                corrupted[i, :, dead_coords[0], dead_coords[1]] = 0

    elif corruption_type == 'saturation':
        if corrupted.dim() == 3:
            H, W = corrupted.shape[-2:]
            cx, cy = torch.randint(H//4, 3*H//4, (1,)).item(), torch.randint(W//4, 3*W//4, (1,)).item()
            y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
            dist = torch.sqrt(((x.float() - cx)**2 + (y.float() - cy)**2).float())
            radius = level * min(H, W) * 0.3
            mask = torch.exp(-dist / (radius + 1e-8))
            corrupted = corrupted + mask.unsqueeze(0).to(corrupted.device) * level
        else:
            for i in range(corrupted.shape[0]):
                H, W = corrupted.shape[-2:]
                cx, cy = torch.randint(H//4, 3*H//4, (1,)).item(), torch.randint(W//4, 3*W//4, (1,)).item()
                y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
                dist = torch.sqrt(((x.float() - cx)**2 + (y.float() - cy)**2).float())
                radius = level * min(H, W) * 0.3
                mask = torch.exp(-dist / (radius + 1e-8))
                corrupted[i] = corrupted[i] + mask.unsqueeze(0).to(corrupted.device) * level

        corrupted = torch.clamp(corrupted, 0, 1)

    return corrupted


def apply_depth_corruption(depth: torch.Tensor,
                          corruption_type: str = 'noise',
                          level: float = 0.1) -> torch.Tensor:
    if corruption_type == 'none':
        return depth

    corrupted = depth.clone()

    if corruption_type == 'noise':
        noise = torch.randn_like(corrupted) * level * 0.05 * (1 + corrupted)
        corrupted = corrupted + noise
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'dropout':
        dropout_mask = torch.rand_like(corrupted) > level
        corrupted = corrupted * dropout_mask

    elif corruption_type == 'quantize':
        num_levels = max(2, int(256 * (1 - level)))
        corrupted = torch.round(corrupted * num_levels) / num_levels
        corrupted = torch.clamp(corrupted, 0, 1)

    elif corruption_type == 'edge_blur':
        from torchvision.transforms import GaussianBlur
        kernel_size = int(level * 10) * 2 + 1
        blur = GaussianBlur(kernel_size=kernel_size, sigma=level * 5)

        if corrupted.dim() == 4:
            for i in range(corrupted.shape[0]):
                dx = torch.abs(corrupted[i, :, :, 1:] - corrupted[i, :, :, :-1])
                dy = torch.abs(corrupted[i, :, 1:, :] - corrupted[i, :, :-1, :])
                # Pad to match size
                dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
                dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
                edge_mask = ((dx + dy) > 0.1).float()

                blurred = blur(corrupted[i:i+1])
                corrupted[i] = corrupted[i] * (1 - edge_mask) + blurred[0] * edge_mask
        else:
            dx = torch.abs(corrupted[:, :, 1:] - corrupted[:, :, :-1])
            dy = torch.abs(corrupted[:, 1:, :] - corrupted[:, :-1, :])
            dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
            dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
            edge_mask = ((dx + dy) > 0.1).float()

            blurred = blur(corrupted.unsqueeze(0) if corrupted.dim() == 3 else corrupted)
            if corrupted.dim() == 3:
                blurred = blurred.squeeze(0)
            corrupted = corrupted * (1 - edge_mask) + blurred * edge_mask

    elif corruption_type == 'flying_pixel':
        if corrupted.dim() == 3:
            C, H, W = corrupted.shape
            dx = torch.abs(corrupted[:, :, 1:] - corrupted[:, :, :-1])
            dy = torch.abs(corrupted[:, 1:, :] - corrupted[:, :-1, :])
            dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
            dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
            edge_mask = ((dx + dy) > 0.1).float()

            flying = torch.rand_like(corrupted) * level
            corrupted = corrupted + flying * edge_mask
        else:
            for i in range(corrupted.shape[0]):
                dx = torch.abs(corrupted[i, :, :, 1:] - corrupted[i, :, :, :-1])
                dy = torch.abs(corrupted[i, :, 1:, :] - corrupted[i, :, :-1, :])
                dx = torch.nn.functional.pad(dx, (0, 1, 0, 0))
                dy = torch.nn.functional.pad(dy, (0, 0, 0, 1))
                edge_mask = ((dx + dy) > 0.1).float()

                flying = torch.rand_like(corrupted[i]) * level
                corrupted[i] = corrupted[i] + flying * edge_mask

        corrupted = torch.clamp(corrupted, 0, 1)

    return corrupted


def apply_misalignment(sample: Dict[str, torch.Tensor],
                      misalign_type: str = 'shift',
                      level: float = 0.1,
                      reference_modality: str = 'rgb',
                      target_modality: str = 'xyz') -> Dict[str, torch.Tensor]:
    if misalign_type == 'none' or target_modality not in sample:
        return sample

    if sample[target_modality] is None:
        return sample

    sample = sample.copy()
    target = sample[target_modality].clone()

    if misalign_type == 'shift':
        if target.dim() == 3:
            C, H, W = target.shape
            shift_h = int((torch.rand(1).item() - 0.5) * level * H * 0.1)
            shift_w = int((torch.rand(1).item() - 0.5) * level * W * 0.1)

            target = torch.roll(target, shifts=(shift_h, shift_w), dims=(-2, -1))
        else:
            B, C, H, W = target.shape
            for i in range(B):
                shift_h = int((torch.rand(1).item() - 0.5) * level * H * 0.1)
                shift_w = int((torch.rand(1).item() - 0.5) * level * W * 0.1)
                target[i] = torch.roll(target[i], shifts=(shift_h, shift_w), dims=(-2, -1))

    elif misalign_type == 'rotation':
        angle = (torch.rand(1).item() - 0.5) * level * 10
        import torchvision.transforms.functional as TF
        from PIL import Image

        if target.dim() == 3:
            # Convert to PIL, rotate, convert back
            target_pil = TF.to_pil_image(target)
            target_pil = target_pil.rotate(angle, resample=Image.BILINEAR)
            target = TF.to_tensor(target_pil)
        else:
            for i in range(target.shape[0]):
                target_pil = TF.to_pil_image(target[i])
                target_pil = target_pil.rotate(angle, resample=Image.BILINEAR)
                target[i] = TF.to_tensor(target_pil)

    elif misalign_type == 'scale':
        scale_factor = 1 + (torch.rand(1).item() - 0.5) * level * 0.2

        if target.dim() == 3:
            C, H, W = target.shape
            new_h, new_w = int(H * scale_factor), int(W * scale_factor)
            target = torch.nn.functional.interpolate(
                target.unsqueeze(0), size=(new_h, new_w), mode='bilinear', align_corners=False
            )
            # Crop or pad to original size
            if scale_factor > 1:
                # Crop center
                start_h, start_w = (new_h - H) // 2, (new_w - W) // 2
                target = target[:, :, start_h:start_h+H, start_w:start_w+W]
            else:
                # Pad
                pad_h, pad_w = (H - new_h) // 2, (W - new_w) // 2
                target = torch.nn.functional.pad(target, (pad_w, pad_w, pad_h, pad_h))
            target = target.squeeze(0)
        else:
            B, C, H, W = target.shape
            new_h, new_w = int(H * scale_factor), int(W * scale_factor)
            target = torch.nn.functional.interpolate(
                target, size=(new_h, new_w), mode='bilinear', align_corners=False
            )
            if scale_factor > 1:
                start_h, start_w = (new_h - H) // 2, (new_w - W) // 2
                target = target[:, :, start_h:start_h+H, start_w:start_w+W]
            else:
                pad_h, pad_w = (H - new_h) // 2, (W - new_w) // 2
                target = torch.nn.functional.pad(target, (pad_w, pad_w, pad_h, pad_h))

    sample[target_modality] = target
    return sample


def apply_missingness(sample: Dict[str, torch.Tensor],
                     missing_scheme: str = 'random',
                     missing_prob: float = 0.3,
                     modalities: List[str] = ['rgb', 'xyz']) -> Dict[str, torch.Tensor]:
    if missing_scheme == 'none':
        return sample

    sample = sample.copy()

    if missing_scheme == 'random':
        for m in modalities:
            if m in sample and torch.rand(1).item() < missing_prob:
                sample[m] = None

    elif missing_scheme.endswith('_only'):
        keep_modality = missing_scheme.replace('_only', '')
        for m in modalities:
            if m != keep_modality and m in sample:
                sample[m] = None

    return sample


def apply_sensor_failure(sample: Dict[str, torch.Tensor],
                        failure_type: str = 'freeze',
                        modality: str = 'rgb') -> Dict[str, torch.Tensor]:
    if failure_type == 'none' or modality not in sample:
        return sample

    sample = sample.copy()

    if failure_type == 'freeze':
        if sample[modality] is not None:
            sample[modality] = torch.zeros_like(sample[modality])

    elif failure_type == 'drift':
        if sample[modality] is not None:
            drift = torch.randn_like(sample[modality]) * 0.1
            sample[modality] = sample[modality] + drift
            if modality == 'rgb':
                sample[modality] = torch.clamp(sample[modality], 0, 1)

    elif failure_type == 'dead':
        sample[modality] = None

    return sample


class RobustnessEvaluator:
    def __init__(self,
                 miss_schemes: List[str] = ['none', 'random', 'rgb_only', 'xyz_only'],
                 miss_prob: float = 0.3,
                 rgb_corruptions: List[str] = ['none', 'gaussian', 'blur'],
                 rgb_levels: List[float] = [0.0, 0.1, 0.2],
                 pc_corruptions: List[str] = ['none', 'jitter', 'dropout'],
                 pc_levels: List[float] = [0.0, 0.1, 0.2],
                 ir_corruptions: List[str] = ['none', 'thermal_noise', 'blur'],
                 ir_levels: List[float] = [0.0, 0.1, 0.2],
                 depth_corruptions: List[str] = ['none', 'noise', 'dropout'],
                 depth_levels: List[float] = [0.0, 0.1, 0.2],
                 misalign_types: List[str] = ['none'],
                 misalign_levels: List[float] = [0.0],
                 sensor_failures: List[str] = ['none'],
                 num_trials: int = 3):
        self.miss_schemes = miss_schemes
        self.miss_prob = miss_prob
        self.rgb_corruptions = rgb_corruptions
        self.rgb_levels = rgb_levels
        self.pc_corruptions = pc_corruptions
        self.pc_levels = pc_levels
        self.ir_corruptions = ir_corruptions
        self.ir_levels = ir_levels
        self.depth_corruptions = depth_corruptions
        self.depth_levels = depth_levels
        self.misalign_types = misalign_types
        self.misalign_levels = misalign_levels
        self.sensor_failures = sensor_failures
        self.num_trials = num_trials

    def get_test_configs(self, mode: str = 'standard'):
        configs = []

        if mode in ['standard', 'extended', 'full']:
            for miss_scheme in self.miss_schemes:
                for rgb_corr in self.rgb_corruptions:
                    for rgb_level in self.rgb_levels:
                        for pc_corr in self.pc_corruptions:
                            for pc_level in self.pc_levels:
                                for sensor_fail in self.sensor_failures:
                                    config = {
                                        'miss_scheme': miss_scheme,
                                        'miss_prob': self.miss_prob,
                                        'rgb_corruption': rgb_corr,
                                        'rgb_level': rgb_level,
                                        'pc_corruption': pc_corr,
                                        'pc_level': pc_level,
                                        'ir_corruption': 'none',
                                        'ir_level': 0.0,
                                        'depth_corruption': 'none',
                                        'depth_level': 0.0,
                                        'misalign_type': 'none',
                                        'misalign_level': 0.0,
                                        'sensor_failure': sensor_fail,
                                    }
                                    configs.append(config)

        if mode in ['extended', 'full']:
            for ir_corr in self.ir_corruptions:
                if ir_corr != 'none':
                    for ir_level in self.ir_levels:
                        if ir_level > 0:
                            config = {
                                'miss_scheme': 'none',
                                'miss_prob': 0.0,
                                'rgb_corruption': 'none',
                                'rgb_level': 0.0,
                                'pc_corruption': 'none',
                                'pc_level': 0.0,
                                'ir_corruption': ir_corr,
                                'ir_level': ir_level,
                                'depth_corruption': 'none',
                                'depth_level': 0.0,
                                'misalign_type': 'none',
                                'misalign_level': 0.0,
                                'sensor_failure': 'none',
                            }
                            configs.append(config)

            for depth_corr in self.depth_corruptions:
                if depth_corr != 'none':
                    for depth_level in self.depth_levels:
                        if depth_level > 0:
                            config = {
                                'miss_scheme': 'none',
                                'miss_prob': 0.0,
                                'rgb_corruption': 'none',
                                'rgb_level': 0.0,
                                'pc_corruption': 'none',
                                'pc_level': 0.0,
                                'ir_corruption': 'none',
                                'ir_level': 0.0,
                                'depth_corruption': depth_corr,
                                'depth_level': depth_level,
                                'misalign_type': 'none',
                                'misalign_level': 0.0,
                                'sensor_failure': 'none',
                            }
                            configs.append(config)

        if mode in ['misalignment', 'full']:
            for misalign_type in self.misalign_types:
                if misalign_type != 'none':
                    for misalign_level in self.misalign_levels:
                        if misalign_level > 0:
                            config = {
                                'miss_scheme': 'none',
                                'miss_prob': 0.0,
                                'rgb_corruption': 'none',
                                'rgb_level': 0.0,
                                'pc_corruption': 'none',
                                'pc_level': 0.0,
                                'ir_corruption': 'none',
                                'ir_level': 0.0,
                                'depth_corruption': 'none',
                                'depth_level': 0.0,
                                'misalign_type': misalign_type,
                                'misalign_level': misalign_level,
                                'sensor_failure': 'none',
                            }
                            configs.append(config)

        return configs

    def apply_config(self, sample: Dict[str, torch.Tensor], config: dict) -> Dict[str, torch.Tensor]:
        sample = sample.copy()

        if 'rgb' in sample and sample['rgb'] is not None:
            sample['rgb'] = apply_rgb_corruption(
                sample['rgb'],
                config['rgb_corruption'],
                config['rgb_level']
            )

        if 'xyz' in sample and sample['xyz'] is not None:
            sample['xyz'] = apply_pc_corruption(
                sample['xyz'],
                config['pc_corruption'],
                config['pc_level']
            )

        if 'ir' in sample and sample['ir'] is not None:
            sample['ir'] = apply_ir_corruption(
                sample['ir'],
                config.get('ir_corruption', 'none'),
                config.get('ir_level', 0.0)
            )

        if 'depth' in sample and sample['depth'] is not None:
            sample['depth'] = apply_depth_corruption(
                sample['depth'],
                config.get('depth_corruption', 'none'),
                config.get('depth_level', 0.0)
            )

        misalign_type = config.get('misalign_type', 'none')
        if misalign_type != 'none':
            sample = apply_misalignment(
                sample,
                misalign_type,
                config.get('misalign_level', 0.0),
                reference_modality='rgb',
                target_modality='xyz'
            )

        sample = apply_missingness(
            sample,
            config['miss_scheme'],
            config['miss_prob']
        )

        if config['sensor_failure'] != 'none':
            available_modalities = [m for m in ['rgb', 'xyz', 'ir', 'depth'] if m in sample and sample[m] is not None]
            if available_modalities:
                fail_modality = np.random.choice(available_modalities)
                sample = apply_sensor_failure(sample, config['sensor_failure'], fail_modality)

        return sample


if __name__ == '__main__':
    print("Testing robustness evaluation...")

    sample = {
        'rgb': torch.rand(3, 224, 224),
        'xyz': torch.rand(2048, 3),
        'label': 0
    }

    print("\n1. Testing RGB corruptions:")
    for corr_type in ['gaussian', 'blur', 'jpeg']:
        corrupted = apply_rgb_corruption(sample['rgb'], corr_type, 0.2)
        print(f"  {corr_type}: shape={corrupted.shape}, range=[{corrupted.min():.3f}, {corrupted.max():.3f}]")

    print("\n2. Testing point cloud corruptions:")
    for corr_type in ['jitter', 'dropout', 'occlusion']:
        corrupted = apply_pc_corruption(sample['xyz'], corr_type, 0.2)
        print(f"  {corr_type}: shape={corrupted.shape}, range=[{corrupted.min():.3f}, {corrupted.max():.3f}]")

    print("\n3. Testing modality missingness:")
    for scheme in ['random', 'rgb_only', 'xyz_only']:
        corrupted = apply_missingness(sample, scheme, 0.5)
        available = [k for k, v in corrupted.items() if k in ['rgb', 'xyz'] and v is not None]
        print(f"  {scheme}: available modalities = {available}")

    print("\n4. Testing RobustnessEvaluator:")
    evaluator = RobustnessEvaluator(
        miss_schemes=['none', 'random'],
        rgb_corruptions=['none', 'gaussian'],
        rgb_levels=[0.0, 0.1],
        pc_corruptions=['none', 'jitter'],
        pc_levels=[0.0, 0.1],
        num_trials=2
    )
    configs = evaluator.get_test_configs()
    print(f"  Total configs: {len(configs)}")
    print(f"  Example config: {configs[0]}")

    corrupted = evaluator.apply_config(sample, configs[1])
    print(f"  Applied config result: rgb={corrupted['rgb'] is not None}, xyz={corrupted['xyz'] is not None}")

    print("\nAll tests passed!")
