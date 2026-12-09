import importlib
import pkgutil

DATASET_REGISTRY = {}


def register_dataset(name):
    def decorator(cls):
        DATASET_REGISTRY[name] = cls
        return cls
    return decorator


def auto_register_datasets():
    try:
        package = importlib.import_module("datasets.adapters")
    except ModuleNotFoundError:
        return
    for _, module_name, _ in pkgutil.iter_modules(package.__path__):
        if module_name.startswith("_"):
            continue
        importlib.import_module(f"datasets.adapters.{module_name}")


def build_dataset(args, split, class_name=None):
    auto_register_datasets()
    dataset_type = args.dataset_type
    if dataset_type not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset_type: {dataset_type}. "
                        f"Available: {list(DATASET_REGISTRY.keys())}")

    dataset_cls = DATASET_REGISTRY[dataset_type]
    return dataset_cls(args, split=split, class_name=class_name)


def list_datasets():
    auto_register_datasets()
    return list(DATASET_REGISTRY.keys())
