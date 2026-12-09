import torch
from pathlib import Path
from PIL import Image
import numpy as np
from torch.utils.data import Dataset

from utils.mvtec3d_util import read_tiff_organized_pc, organized_pc_to_depth_map, resize_organized_pc
from datasets.registry import register_dataset


@register_dataset('mvtec3d')
class MVTec3DAdapter(Dataset):
    def __init__(self, args, split, class_name):
        self.args = args
        self.split = split
        self.class_name = class_name

        from torchvision import transforms
        self.IMAGENET_MEAN = [0.485, 0.456, 0.406]
        self.IMAGENET_STD = [0.229, 0.224, 0.225]
        self.rgb_transform = transforms.Compose([
            transforms.Resize((args.rgb_size, args.rgb_size),
                            interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)
        ])

        self.img_paths, self.labels = self._load_dataset()

    def _load_dataset(self):
        dataset_path = Path(self.args.dataset_path)

        if self.split == 'train_validation':
            train_path = dataset_path / self.class_name / 'train' / 'good'
            val_path = dataset_path / self.class_name / 'validation' / 'good'

            paths = []
            labels = []

            for base_path in [train_path, val_path]:
                if base_path.exists():
                    rgb_paths = sorted(list((base_path / 'rgb').glob("*.png")))
                    tiff_paths = sorted(list((base_path / 'xyz').glob("*.tiff")))
                    paths.extend(list(zip(rgb_paths, tiff_paths)))
                    labels.extend([0] * len(rgb_paths))

            return paths, labels

        elif self.split == 'train':
            base_path = dataset_path / self.class_name / 'train' / 'good'
            rgb_paths = sorted(list((base_path / 'rgb').glob("*.png")))
            tiff_paths = sorted(list((base_path / 'xyz').glob("*.tiff")))
            paths = list(zip(rgb_paths, tiff_paths))
            labels = [0] * len(paths)
            return paths, labels

        elif self.split == 'test':
            test_path = dataset_path / self.class_name / 'test'
            paths = []
            labels = []

            for defect_dir in test_path.iterdir():
                if not defect_dir.is_dir():
                    continue

                rgb_dir = defect_dir / 'rgb'
                xyz_dir = defect_dir / 'xyz'

                if not rgb_dir.exists() or not xyz_dir.exists():
                    continue

                rgb_paths = sorted(list(rgb_dir.glob("*.png")))
                tiff_paths = sorted(list(xyz_dir.glob("*.tiff")))

                label = 0 if defect_dir.name == 'good' else 1

                paths.extend(list(zip(rgb_paths, tiff_paths)))
                labels.extend([label] * len(rgb_paths))

            return paths, labels

        else:
            raise ValueError(f"Unknown split: {self.split}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        rgb_path, tiff_path = self.img_paths[idx]
        label = self.labels[idx]

        rgb = Image.open(rgb_path).convert('RGB')
        rgb = self.rgb_transform(rgb)

        organized_pc = read_tiff_organized_pc(tiff_path)
        resized_pc = resize_organized_pc(organized_pc,
                                        target_height=self.args.xyz_size,
                                        target_width=self.args.xyz_size)

        depth_map = organized_pc_to_depth_map(organized_pc)
        depth_map_3ch = np.repeat(depth_map[:, :, np.newaxis], 3, axis=2)
        resized_depth = resize_organized_pc(
            depth_map_3ch, target_height=self.args.xyz_size, target_width=self.args.xyz_size
        )

        mask = None
        if self.split == 'test' and label == 1:
            gt_path = rgb_path.parent.parent / 'gt' / (rgb_path.stem + '.png')
            if gt_path.exists():
                mask_img = Image.open(gt_path).convert('L')
                mask_img = mask_img.resize((self.args.gt_size, self.args.gt_size))
                mask = torch.from_numpy(np.array(mask_img)).float().unsqueeze(0) / 255.0

        sample = {
            "rgb": rgb,
            "xyz": resized_pc.clone().detach().float(),
            "depth": resized_depth,
            "mask": mask,
            "label": label,
            "meta": {
                "dataset": "mvtec3d",
                "class_name": self.class_name,
                "rgb_path": str(rgb_path),
                "xyz_path": str(tiff_path),
                "split": self.split
            }
        }

        return sample
