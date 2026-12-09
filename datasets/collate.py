import torch
import numpy as np


def multimodal_collate(batch):
    if len(batch) == 0:
        return {}

    all_keys = set()
    for sample in batch:
        all_keys.update(sample.keys())

    collated = {}

    for key in all_keys:
        if key == "meta":
            collated["meta"] = [sample.get("meta", {}) for sample in batch]
            continue

        if key == "label":
            labels = [sample.get("label", 0) for sample in batch]
            collated["label"] = torch.tensor(labels, dtype=torch.long)
            continue

        values = [sample.get(key) for sample in batch]

        if all(v is None for v in values):
            collated[key] = None
            continue

        has_none = any(v is None for v in values)
        has_value = any(v is not None for v in values)

        if has_none and has_value:
            non_none_sample = next(v for v in values if v is not None)
            if isinstance(non_none_sample, torch.Tensor):
                fill_shape = non_none_sample.shape
                fill_value = torch.zeros(fill_shape, dtype=non_none_sample.dtype)
            else:
                fill_shape = np.array(non_none_sample).shape
                fill_value = np.zeros(fill_shape, dtype=np.float32)

            values = [v if v is not None else fill_value for v in values]

        if isinstance(values[0], torch.Tensor):
            collated[key] = torch.stack(values, dim=0)
        elif isinstance(values[0], np.ndarray):
            collated[key] = torch.from_numpy(np.stack(values, axis=0))
        else:
            collated[key] = values

    available_modalities = []
    for sample in batch:
        avail = []
        for modality in ["rgb", "xyz", "ir", "depth"]:
            if modality in sample and sample[modality] is not None:
                avail.append(modality)
        available_modalities.append(avail)

    collated["available_modalities"] = available_modalities

    return collated
