import os
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader
import numpy as np

from utils.mvtec3d_util import *
from datasets.registry import build_dataset, list_datasets
from datasets.collate import multimodal_collate


def eyecandies_classes():
    return [
        'CandyCane',
        'ChocolateCookie',
        'ChocolatePraline',
        'Confetto',
        'GummyBear',
        'HazelnutTruffle',
        'LicoriceSandwich',
        'Lollipop',
        'Marshmallow',
        'PeppermintCandy',
    ]


def mvtec3d_classes():
    return [
        "bagel",
        "cable_gland",
        "carrot",
        "cookie",
        "dowel",
        "foam",
        "peach",
        "potato",
        "rope",
        "tire",
    ]


RGB_SIZE = 224


class BaseAnomalyDetectionDataset(Dataset):
    def __init__(self, split, class_name, rgb_size, xyz_size, gt_size, dataset_path, img_process_method):
        self.IMAGENET_MEAN = [0.485, 0.456, 0.406]
        self.IMAGENET_STD = [0.229, 0.224, 0.225]
        self.cls = class_name
        self.rgb_size = rgb_size
        self.xyz_size = xyz_size
        self.gt_size = gt_size

        dataset_path = self._resolve_dataset_root(Path(dataset_path), self.cls)
        if split == 'train_validation':
            self.img_path = str(Path(dataset_path, self.cls, 'train'))
            self.img_path2 = str(Path(dataset_path, self.cls, 'validation'))
        else:
            self.img_path = str(Path(dataset_path, self.cls, split))

        self.img_process_method = img_process_method
        if self.img_process_method == 'cpu_v1':
            self.rgb_transform = transforms.Compose(
                [transforms.Resize((self.rgb_size, self.rgb_size), interpolation=transforms.InterpolationMode.BICUBIC),
                 transforms.ToTensor(),
                 transforms.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)])
        elif self.img_process_method == 'cpu_v2':
            self.rgb_transform = v2.Compose(
                [v2.Resize((self.rgb_size, self.rgb_size), interpolation=v2.InterpolationMode.BICUBIC),
                 v2.ToTensor(),
                 v2.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD)])

    def _resolve_dataset_root(self, dataset_path: Path, class_name: str) -> Path:
        dataset_path = dataset_path.expanduser()
        if (dataset_path / class_name).is_dir():
            return dataset_path
        # dataset_path points to class directory
        if dataset_path.name == class_name and (dataset_path / 'train').is_dir():
            return dataset_path.parent
        # dataset_path points to a split directory under class
        if dataset_path.name in {'train', 'test', 'validation', 'calibration'} and dataset_path.parent.name == class_name:
            return dataset_path.parent.parent
        # common nested root
        nested = dataset_path / 'mvtec_3d_anomaly_detection'
        if (nested / class_name).is_dir():
            return nested
        # fallback: find a single child containing the class
        if dataset_path.is_dir():
            candidates = [p for p in dataset_path.iterdir()
                          if p.is_dir() and (p / class_name).is_dir()]
            if len(candidates) == 1:
                return candidates[0]
            # search one more level deep
            for child in dataset_path.iterdir():
                if not child.is_dir():
                    continue
                if (child / class_name).is_dir():
                    return child
                for grand in child.iterdir():
                    if grand.is_dir() and (grand / class_name).is_dir():
                        return grand
        return dataset_path


class TrainDataset(BaseAnomalyDetectionDataset):
    def __init__(self, class_name, rgb_size, xyz_size, gt_size, dataset_path, img_process_method):
        super().__init__(split="train", class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size, gt_size=gt_size,
                         dataset_path=dataset_path, img_process_method=img_process_method)
        self.img_paths, self.labels = self.load_dataset()

    def load_dataset(self):
        img_tot_paths = []
        tot_labels = []

        rgb_paths = list(Path(self.img_path, 'good', 'rgb').glob("*.png"))
        tiff_paths = list(Path(self.img_path, 'good', 'xyz').glob("*.tiff"))
        rgb_paths.sort()
        tiff_paths.sort()
        sample_paths = list(zip(rgb_paths, tiff_paths))
        img_tot_paths.extend(sample_paths)
        tot_labels.extend([0] * len(sample_paths))
        return img_tot_paths, tot_labels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, label = self.img_paths[idx], self.labels[idx]
        rgb_path = img_path[0]
        tiff_path = img_path[1]

        if self.img_process_method == 'cpu_v1' or self.img_process_method == 'cpu_v2':
            img = Image.open(rgb_path).convert('RGB')
            img = self.rgb_transform(img)

        organized_pc = read_tiff_organized_pc(tiff_path)

        depth_map_3channel = np.repeat(organized_pc_to_depth_map(organized_pc)[:, :, np.newaxis], 3, axis=2)
        resized_depth_map_3channel = resize_organized_pc(
            depth_map_3channel, target_height=self.xyz_size, target_width=self.xyz_size
        )

        resized_organized_pc = resize_organized_pc(organized_pc, target_height=self.xyz_size, target_width=self.xyz_size)
        resized_organized_pc = resized_organized_pc.clone().detach().float()

        return (img, resized_organized_pc, resized_depth_map_3channel), label


class TrainValidationDataset(BaseAnomalyDetectionDataset):
    def __init__(self, class_name, rgb_size, xyz_size, gt_size, dataset_path, img_process_method):
        super().__init__(split="train_validation", class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size,
                         gt_size=gt_size, dataset_path=dataset_path, img_process_method=img_process_method)
        self.img_paths, self.labels = self.load_dataset()  # self.labels => good : 0, anomaly : 1

    def load_dataset(self):
        img_tot_paths = []
        tot_labels = []
        # rgb_paths = glob.glob(os.path.join(self.img_path, 'good', 'rgb') + "/*.png")
        # tiff_paths = glob.glob(os.path.join(self.img_path, 'good', 'xyz') + "/*.tiff")
        rgb_paths = list(Path(self.img_path, 'good', 'rgb').glob("*.png"))
        rgb_paths2 = list(Path(self.img_path2, 'good', 'rgb').glob("*.png"))
        rgb_paths = rgb_paths + rgb_paths2
        tiff_paths = list(Path(self.img_path, 'good', 'xyz').glob("*.tiff"))
        tiff_paths2 = list(Path(self.img_path2, 'good', 'xyz').glob("*.tiff"))
        tiff_paths = tiff_paths + tiff_paths2
        rgb_paths.sort()
        tiff_paths.sort()
        sample_paths = list(zip(rgb_paths, tiff_paths))
        img_tot_paths.extend(sample_paths)
        # fill 0 as label for normal samples
        tot_labels.extend([0] * len(sample_paths))
        return img_tot_paths, tot_labels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, label = self.img_paths[idx], self.labels[idx]
        rgb_path = img_path[0]
        tiff_path = img_path[1]
        # maybe change this to GPU computation or opencv version later
        if self.img_process_method == 'cpu_v1' or self.img_process_method == 'cpu_v2':
            img = Image.open(rgb_path).convert('RGB')
            img = self.rgb_transform(img)

        organized_pc = read_tiff_organized_pc(tiff_path)

        depth_map_3channel = np.repeat(organized_pc_to_depth_map(organized_pc)[:, :, np.newaxis], 3, axis=2)
        resized_depth_map_3channel = resize_organized_pc(
            depth_map_3channel, target_height=self.xyz_size, target_width=self.xyz_size
        )
        resized_organized_pc = resize_organized_pc(organized_pc, target_height=self.xyz_size, target_width=self.xyz_size)
        resized_organized_pc = resized_organized_pc.clone().detach().float()

        return (img, resized_organized_pc, resized_depth_map_3channel), label


class TestDataset(BaseAnomalyDetectionDataset):
    def __init__(self, class_name, rgb_size, xyz_size, gt_size, dataset_path, img_process_method):
        super().__init__(split="test", class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size,
                         gt_size=gt_size, dataset_path=dataset_path, img_process_method=img_process_method)
        # maybe change this to GPU computation or opencv version later and why it's different between test and train
        if self.img_process_method == 'cpu_v1':
            self.gt_transform = transforms.Compose([
                transforms.Resize((self.gt_size, self.gt_size), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor()])
        elif self.img_process_method == 'cpu_v2':
            self.gt_transform = v2.Compose(
                [v2.Resize((self.gt_size, self.gt_size), interpolation=v2.InterpolationMode.NEAREST),
                 v2.ToTensor()])
        self.img_paths, self.gt_paths, self.labels = self.load_dataset()  # self.labels => good : 0, anomaly : 1

    def load_dataset(self):
        img_tot_paths = []
        gt_tot_paths = []
        tot_labels = []
        defect_types = os.listdir(self.img_path)

        for defect_type in defect_types:
            if defect_type == 'good':
                # rgb_paths = glob.glob(os.path.join(self.img_path, defect_type, 'rgb') + "/*.png")
                # tiff_paths = glob.glob(os.path.join(self.img_path, defect_type, 'xyz') + "/*.tiff")
                rgb_paths = list(Path(self.img_path, defect_type, 'rgb').glob("*.png"))
                tiff_paths = list(Path(self.img_path, defect_type, 'xyz').glob("*.tiff"))
                rgb_paths.sort()
                tiff_paths.sort()
                sample_paths = list(zip(rgb_paths, tiff_paths))
                img_tot_paths.extend(sample_paths)
                gt_tot_paths.extend([0] * len(sample_paths))
                tot_labels.extend([0] * len(sample_paths))
            else:
                # rgb_paths = glob.glob(os.path.join(self.img_path, defect_type, 'rgb') + "/*.png")
                # tiff_paths = glob.glob(os.path.join(self.img_path, defect_type, 'xyz') + "/*.tiff")
                # gt_paths = glob.glob(os.path.join(self.img_path, defect_type, 'gt') + "/*.png")
                rgb_paths = list(Path(self.img_path, defect_type, 'rgb').glob("*.png"))
                tiff_paths = list(Path(self.img_path, defect_type, 'xyz').glob("*.tiff"))
                gt_paths = list(Path(self.img_path, defect_type, 'gt').glob("*.png"))
                rgb_paths.sort()
                tiff_paths.sort()
                gt_paths.sort()
                sample_paths = list(zip(rgb_paths, tiff_paths))

                img_tot_paths.extend(sample_paths)
                gt_tot_paths.extend(gt_paths)
                tot_labels.extend([1] * len(sample_paths))

        assert len(img_tot_paths) == len(gt_tot_paths), "Something wrong with test and ground truth pair!"

        return img_tot_paths, gt_tot_paths, tot_labels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path, gt, label = self.img_paths[idx], self.gt_paths[idx], self.labels[idx]
        rgb_path = str(img_path[0])
        tiff_path = str(img_path[1])
        # maybe change this to GPU computation or opencv version later
        if self.img_process_method == 'cpu_v1' or self.img_process_method == 'cpu_v2':
            img_original = Image.open(rgb_path).convert('RGB')
            img = self.rgb_transform(img_original)

        organized_pc = read_tiff_organized_pc(tiff_path)
        depth_map_3channel = np.repeat(organized_pc_to_depth_map(organized_pc)[:, :, np.newaxis], 3, axis=2)
        resized_depth_map_3channel = resize_organized_pc(
            depth_map_3channel, target_height=self.xyz_size, target_width=self.xyz_size
        )
        resized_organized_pc = resize_organized_pc(organized_pc, target_height=self.xyz_size, target_width=self.xyz_size)
        resized_organized_pc = resized_organized_pc.clone().detach().float()

        if gt == 0:
            gt = torch.zeros([1, self.gt_size, self.gt_size])
        else:
            if self.img_process_method == 'cpu_v1' or self.img_process_method == 'cpu_v2':
                gt = Image.open(gt).convert('L')
                gt = self.gt_transform(gt)
                gt = torch.where(gt > 0.5, 1., .0)

        # only need 1 dimension gt instead of 3
        return (img, resized_organized_pc, resized_depth_map_3channel), gt[:1], label, rgb_path


def get_data_loader(split, class_name, rgb_size, xyz_size, gt_size, args):
    use_registry = args.dataset_type in list_datasets() and args.dataset_type not in ['mvtec3d', 'eyecandies']
    collate_fn = None
    if use_registry:
        dataset = build_dataset(args, split=split, class_name=class_name)
        collate_fn = multimodal_collate
    else:
        if split in ['train']:
            dataset = TrainDataset(class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size, gt_size=gt_size,
                                   dataset_path=args.dataset_path, img_process_method=args.img_process_method)
        elif split in ['train_validation']:
            dataset = TrainValidationDataset(class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size, gt_size=gt_size,
                                   dataset_path=args.dataset_path, img_process_method=args.img_process_method)
        elif split in ['test']:
            dataset = TestDataset(class_name=class_name, rgb_size=rgb_size, xyz_size=xyz_size, gt_size=gt_size,
                                   dataset_path=args.dataset_path, img_process_method=args.img_process_method)
        else:
            raise ValueError

    batch_size = getattr(args, 'batch_size', 1)
    num_workers = getattr(args, 'num_workers', 6)
    pin_memory = getattr(args, 'pin_memory', True)
    prefetch_factor = getattr(args, 'prefetch_factor', 6) if num_workers > 0 else None
    data_loader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "drop_last": False,
        "pin_memory": pin_memory,
        "collate_fn": collate_fn,
    }
    if prefetch_factor is not None:
        data_loader_kwargs["prefetch_factor"] = prefetch_factor
    data_loader = DataLoader(**data_loader_kwargs)
    # train (img, resized_organized_pc, resized_depth_map_3channel), label
    # img = B RGB3 224 224 resized_organized_pc= B XYZ3 224 224
    return data_loader
