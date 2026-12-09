"""Score-export pipeline used by main.py (--fusion_rule bjsb_v1 / ws / bjsb_v2).

Per class it builds (or loads) the memory bank exactly as HDFRBJSBRunner.fit() does, keeps it on the GPU, and scores
three sample sets with the unscaled per-modality outputs (image scores s, anomaly maps A):

  train    -- the in-sample normals that build the memory bank (first max_sample+1 training images)
  heldout  -- normals that never entered the memory bank: MVTec 3D-AD validation/good, otherwise the training images
              after the first max_sample+1 (Eyecandies: images 502-1000)
  test     -- the test set, with labels and GT masks

Fusion is then a function of these arrays only (tools/fusion_offline.py holds the rules), so the image and pixel fusion can be
re-evaluated offline from the dumps.
"""
import glob
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import TrainDataset, TestDataset, BaseAnomalyDetectionDataset

KNN_EXTRA = 20  # neighbours of m* exported for the offline v1 K-curve (K <= 20)

XYZ_BANK_KEYS = ("class_name", "dataset_type", "dataset_path", "xyz_backbone_name", "xyz_checkpoint_path",
                 "xyz_fetch_layers", "xyz_size", "max_sample", "group_size", "num_group", "f_coreset", "coreset_eps",
                 "coreset_dtype", "xyz_eval_mode", "xyz_no_droppath", "xyz_torch_knn", "dist_method_coreset",
                 "fix_norm_stats", "seed", "xyz_layer_agg", "xyz_layer_weights")
RGB_BANK_KEYS = ("class_name", "dataset_type", "dataset_path", "rgb_backbone_name", "backbone", "dinov2_variant",
                 "dinov2_multi_layer", "dinov2_fetch_layers", "dinov2_layer_weights", "rgb_checkpoint_path",
                 "rgb_pretrained", "rgb_size", "max_sample", "f_coreset", "coreset_eps", "coreset_dtype",
                 "dist_method_coreset", "fix_norm_stats", "seed", "rgb_layer_agg", "rgb_pool_to", "dino_multi_layer",
                 "xyz_size")  # xyz_size decides which training images have geometry (skipped samples)

# main.py rule names -> tools/fusion_offline.py variants
IMAGE_RULES = {"bjsb_v2": ("max", "zmax", "ho"), "ws": ("s", "ws", "in"), "bjsb_v1": ("s", "bjsb", "in")}
PIXEL_RULES = {"bjsb_v1": ("bjsb", "in"), "ws": ("ws", "in"), "ws_labelfree": ("wslf", "ho"),
               "zcal_max": ("zmax", "ho"), "zcal_mean": ("zsum", "ho")}


class ValidationDataset(TrainDataset):
    """MVTec 3D-AD validation/good normals, loaded like the training split."""

    def __init__(self, class_name, rgb_size, xyz_size, gt_size, dataset_path, img_process_method):
        BaseAnomalyDetectionDataset.__init__(self, split="validation", class_name=class_name, rgb_size=rgb_size,
                                             xyz_size=xyz_size, gt_size=gt_size, dataset_path=dataset_path,
                                             img_process_method=img_process_method)
        self.img_paths, self.labels = self.load_dataset()


def _knn_extra(method, patch, dist, lib, k):
    """Distances from the most anomalous test patch m_test to the k-1 nearest bank neighbours of its match m*.

    compute_single_s_s_map uses the first n_reweight-1 of them (eq. 15); exporting k-1 allows any K <= k offline.
    """
    min_val, min_idx = torch.min(dist, dim=1)
    s_idx = torch.argmax(min_val)
    m_test = patch[s_idx].unsqueeze(0)
    m_star = lib[min_idx[s_idx]].unsqueeze(0)
    _, nn_idx = torch.topk(method.calculate_dist(m_star, lib), k=k, largest=False)
    knn = torch.linalg.norm(m_test - lib[nn_idx[0, 1:]], dim=1)
    return np.array([float(torch.max(min_val))] + knn.detach().cpu().tolist(), dtype=np.float64)


def raw_scores(method, sample, knn_k=0, exclude=None):
    """Unscaled image scores and pixel maps, mirroring compute_s_s_map / add_sample_to_late_fusion_mem_bank.

    exclude: optional (xyz_mask, rgb_mask) boolean masks over the bank entries to ignore (leave-one-out scoring;
    only the nearest-neighbour search is masked, the eq. 15 neighbourhood of m* is not).
    """
    unorganized_pc_no_zeros, nonzero_indices = method._get_unorganized_pc(sample, stage="dump")
    if unorganized_pc_no_zeros is None:
        return None
    rgb, xyz = method._get_rgb_xyz(sample)
    if getattr(method, "pca", None) is not None:
        return _pca_scores(method, rgb, unorganized_pc_no_zeros, nonzero_indices)
    on_gpu = method.patch_xyz_lib.is_cuda
    rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = method(
        rgb, unorganized_pc_no_zeros.contiguous(), return_cpu=not on_gpu)
    if on_gpu:
        nonzero_indices = torch.as_tensor(nonzero_indices, device=interpolated_pc.device)
    xyz_patch = method.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices)
    rgb_patch, _ = method.get_rgb_patch(rgb_feature_maps)
    xyz_patch = xyz_patch.to(method.patch_xyz_lib.device)
    rgb_patch = rgb_patch.to(method.patch_rgb_lib.device)

    xyz_patch = (xyz_patch - method.xyz_mean) / method.xyz_std
    rgb_patch = (rgb_patch - method.rgb_mean) / method.rgb_std
    dist_xyz = method.calculate_dist(xyz_patch, method.patch_xyz_lib)
    dist_rgb = method.calculate_dist(rgb_patch, method.patch_rgb_lib)
    if exclude is not None:
        dist_xyz[:, exclude[0].to(dist_xyz.device)] = float("inf")
        dist_rgb[:, exclude[1].to(dist_rgb.device)] = float("inf")

    rgb_feat_size = (int(np.sqrt(rgb_patch.shape[0])),) * 2
    xyz_feat_size = (int(np.sqrt(xyz_patch.shape[0])),) * 2
    s_xyz, s_map_xyz = method.compute_single_s_s_map(xyz_patch, dist_xyz, xyz_feat_size, modal='xyz')
    s_rgb, s_map_rgb = method.compute_single_s_s_map(rgb_patch, dist_rgb, rgb_feat_size, modal='rgb')
    out = {"s": np.array([float(s_xyz), float(s_rgb)], dtype=np.float64),
           "maps": torch.cat([s_map_xyz, s_map_rgb], dim=0).squeeze().numpy().astype(np.float16)}  # 2, gt, gt
    if knn_k:
        out["knn"] = np.stack([_knn_extra(method, xyz_patch, dist_xyz, method.patch_xyz_lib, knn_k),
                               _knn_extra(method, rgb_patch, dist_rgb, method.patch_rgb_lib, knn_k)])  # 2, k
        out["dim"] = np.array([xyz_patch.shape[1], rgb_patch.shape[1]])
    return out


def fit_pca(method, var=0.95, k_fixed=0):
    """PCA-residual control: per modality, PCA on the standardised training patches (all memory-bank images, no
    coreset), keeping k_fixed leading components (or, if 0, those explaining `var` of the variance). Statistics as in
    run_coreset."""
    xyz_lib, rgb_lib = torch.cat(method.patch_xyz_lib, 0), torch.cat(method.patch_rgb_lib, 0)
    if getattr(method.args, "fix_norm_stats", False):
        method.xyz_mean, method.xyz_std = torch.mean(xyz_lib), torch.std(xyz_lib)
        method.rgb_mean, method.rgb_std = torch.mean(rgb_lib), torch.std(rgb_lib)
    else:
        method.xyz_mean, method.xyz_std = torch.mean(xyz_lib), torch.std(rgb_lib)
        method.rgb_mean, method.rgb_std = torch.mean(xyz_lib), torch.std(rgb_lib)
    method.pca, method.pca_k = {}, {}
    for mod, lib, mu_s, sd_s in (("xyz", xyz_lib, method.xyz_mean, method.xyz_std),
                                 ("rgb", rgb_lib, method.rgb_mean, method.rgb_std)):
        z = ((lib.cuda() - mu_s.cuda()) / sd_s.cuda()).double()
        mu = z.mean(0)
        z -= mu
        evals, evecs = torch.linalg.eigh(z.T @ z / (len(z) - 1))
        evals, evecs = evals.flip(0).clamp_min(0), evecs.flip(1)
        cum = torch.cumsum(evals, 0) / evals.sum()
        k = k_fixed or int(torch.searchsorted(cum, torch.tensor(var, dtype=evals.dtype, device=evals.device)).item()) + 1
        k = min(k, z.shape[1])
        method.pca[mod] = (mu.float(), evecs[:, :k].float().contiguous())
        method.pca_k[mod] = k
        method.pca_var_explained = getattr(method, "pca_var_explained", {})
        method.pca_var_explained[mod] = float(cum[k - 1])
        print(f"[PCA] {mod}: {len(z)} patches, dim {z.shape[1]}, k={k} explains {float(cum[k - 1]):.1%} of the variance")
        del z
    for name in ("rgb_mean", "rgb_std", "xyz_mean", "xyz_std"):
        setattr(method, name, getattr(method, name).cuda())
    method.patch_xyz_lib = method.patch_rgb_lib = torch.zeros(1, 1, device="cuda")  # marks GPU mode; unused


def _pca_map(method, patch, mod, feat_size):
    mu, U = method.pca[mod]
    zc = patch - mu
    res = torch.linalg.norm(zc - (zc @ U) @ U.T, dim=1)  # ||z - U U^T z|| on the PCA-centred feature
    s_map = torch.nn.functional.interpolate(res.view(1, 1, *feat_size), size=(method.gt_size, method.gt_size),
                                            mode='bilinear')
    return float(res.max()), method.blur(s_map.detach().cpu())


def _pca_scores(method, rgb, unorganized_pc_no_zeros, nonzero_indices):
    rgb_feature_maps, xyz_feature_maps, center, neighbor_idx, center_idx, interpolated_pc = method(
        rgb, unorganized_pc_no_zeros.contiguous(), return_cpu=False)
    nonzero_indices = torch.as_tensor(nonzero_indices, device=interpolated_pc.device)
    xyz_patch = (method.get_xyz_patch(xyz_feature_maps, interpolated_pc, nonzero_indices).cuda() - method.xyz_mean) \
        / method.xyz_std
    rgb_patch = (method.get_rgb_patch(rgb_feature_maps)[0].cuda() - method.rgb_mean) / method.rgb_std
    s_xyz, m_xyz = _pca_map(method, xyz_patch, "xyz", (int(np.sqrt(xyz_patch.shape[0])),) * 2)
    s_rgb, m_rgb = _pca_map(method, rgb_patch, "rgb", (int(np.sqrt(rgb_patch.shape[0])),) * 2)
    return {"s": np.array([s_xyz, s_rgb], dtype=np.float64),  # image score s = max patch residual (v2 uses the maps)
            "maps": torch.cat([m_xyz, m_rgb], dim=0).squeeze().numpy().astype(np.float16)}


def _loo_masks(method, j, n_rgb_per_img):
    idx = method.coreset_idx_by_lib
    return (torch.as_tensor(idx["xyz"]) // 3136 == j,  # 56 x 56 geometry patches per image
            torch.as_tensor(idx["rgb"]) // n_rgb_per_img == j)


def run_set(method, loader, desc, start=0, stop=None, test=False, knn_k=0, loo=False, perturb=None):
    """Score a split. perturb = (name, level, trial) applies utils.perturb to every sample (test-time only)."""
    if perturb is not None:
        from utils.perturb import apply_perturbation
    keys = ("s", "maps", "knn", "dim")
    res = {k: [] for k in keys}
    labels, gts, names = [], [], []
    n_rgb_per_img, kept = None, 0
    for i, batch in enumerate(tqdm(loader, desc=desc, mininterval=5)):
        if i < start:
            continue
        if stop is not None and i >= stop:
            break
        if test:
            sample, mask, label, rgb_path = batch
        else:
            sample, label = batch
            mask, rgb_path = None, ''
        if perturb is not None:
            sample = apply_perturbation(sample, perturb[0], perturb[1], perturb[2], i)
        exclude = None
        if loo:
            if n_rgb_per_img is None:
                n_rgb_per_img = method.get_rgb_patch(method(sample[0], out_type="rgb"))[0].shape[0]
            if method._get_unorganized_pc(sample, stage="dump")[0] is not None:
                exclude = _loo_masks(method, kept, n_rgb_per_img)
        out = raw_scores(method, sample, knn_k=knn_k, exclude=exclude)
        if out is None:
            continue
        kept += 1
        for k in keys:
            if k in out:
                res[k].append(out[k])
        labels.append(int(label))
        if test:
            gts.append(mask.squeeze().numpy().astype(bool))
            names.append(str(rgb_path[0]) if isinstance(rgb_path, (list, tuple)) else str(rgb_path))
    res = {k: np.stack(v) for k, v in res.items() if v}
    res["labels"] = np.array(labels)
    if test:
        res["gts"] = np.stack(gts)
        res["names"] = np.array(names)
    return res


def _find_cache(method, cls, src_dir, keys):
    meta_now = method._build_feature_cache_meta(cls)
    for path in sorted(glob.glob(os.path.join(src_dir, f"hdfr_bjsb_{cls}_*.pt"))):
        payload = torch.load(path, map_location="cpu")
        old = payload.get("meta", {})
        if payload.get("contains_coreset") and all(old.get(k) == meta_now.get(k) for k in keys):
            return payload
    raise SystemExit(f"No reusable cache for {cls} in {src_dir} (keys {keys})")


def _projection_rng_replay(method, n_rows, dim):
    # The coreset's SparseRandomProjection draws from numpy's global RNG (random_state=None) and run_coreset projects
    # the geometry library first; replay that draw (it depends only on the library shape) so the RGB projection sees
    # the same RNG state as in a full rebuild.
    from sklearn import random_projection
    random_projection.SparseRandomProjection(eps=method.coreset_eps, random_state=method.random_state).fit(
        np.zeros((n_rows, dim), dtype=np.float32))


def build_bank(method, args, train_loader, n_fit, cls):
    """Memory bank as in HDFRBJSBRunner.fit(): first n_fit training images, then the coreset.

    --dump_reuse_xyz_from / --dump_reuse_rgb_from rebuild only one modality and take the other one (library,
    coreset and statistics) from a compatible cache; with --fix_norm_stats the two modalities are independent, so
    the result equals a full rebuild. Without it, only the documented RGB-swap case (reuse_xyz) is supported.
    """
    reuse_xyz = getattr(args, "dump_reuse_xyz_from", "")
    reuse_rgb = getattr(args, "dump_reuse_rgb_from", "")
    if not reuse_xyz and not reuse_rgb:
        for i, (sample, _) in enumerate(tqdm(train_loader, desc=f"{cls} memory bank", mininterval=5)):
            if i >= n_fit:
                break
            method.add_sample_to_mem_bank(sample, class_name=cls)
        method.run_coreset()
        return
    fix = getattr(args, "fix_norm_stats", False)
    if reuse_rgb and not fix:
        raise SystemExit("--dump_reuse_rgb_from needs --fix_norm_stats (RGB statistics depend on XYZ otherwise)")
    src = _find_cache(method, cls, reuse_xyz or reuse_rgb, XYZ_BANK_KEYS if reuse_xyz else RGB_BANK_KEYS)
    st = src["stats"]
    lib, n_kept = [], 0
    for i, (sample, _) in enumerate(tqdm(train_loader, desc=f"{cls} {'RGB' if reuse_xyz else 'XYZ'} memory bank",
                                         mininterval=5)):
        if i >= n_fit:
            break
        pc, nonzero = method._get_unorganized_pc(sample, stage="train", class_name=cls)
        if pc is None:
            continue
        n_kept += 1
        if reuse_xyz:
            lib.append(method.get_rgb_patch(method(sample[0], out_type="rgb"))[0])
        else:
            rgb, _ = method._get_rgb_xyz(sample)
            out = method(rgb, pc.contiguous())
            lib.append(method.get_xyz_patch(out[1], out[5], nonzero))
    lib = torch.cat(lib, 0)
    method.coreset_idx_by_lib = dict(src.get("coreset_idx", {}) or {})
    method.coreset_idx_by_lib["n_img"] = n_kept
    n = int(method.f_coreset * lib.shape[0])
    if reuse_xyz:
        if fix:
            method.xyz_mean, method.xyz_std = st["xyz_mean"], st["xyz_std"]
            method.rgb_mean, method.rgb_std = torch.mean(lib), torch.std(lib)
            method.patch_xyz_lib = src["patch_libs"]["xyz"]
        else:
            # original statistics: xyz uses std(rgb_lib) and rgb uses mean(xyz_lib); the greedy coreset (and the
            # projection before it) is invariant to the resulting scalar rescaling, so the old selection is reused
            method.xyz_mean, method.rgb_mean = st["xyz_mean"], st["rgb_mean"]
            method.xyz_std = method.rgb_std = torch.std(lib)
            method.patch_xyz_lib = src["patch_libs"]["xyz"] * (st["xyz_std"] / method.xyz_std)
        lib = (lib - method.rgb_mean) / method.rgb_std
        _projection_rng_replay(method, n_kept * 3136, method.patch_xyz_lib.shape[1])
        idx = method.get_coreset_idx_randomp(lib, n=n, eps=method.coreset_eps, lib='patch_rgb_lib',
                                             coreset_dtype=method.coreset_dtype)
        method.coreset_idx_by_lib["rgb"] = idx
        method.patch_rgb_lib = lib[idx]
    else:
        method.rgb_mean, method.rgb_std = st["rgb_mean"], st["rgb_std"]
        method.xyz_mean, method.xyz_std = torch.mean(lib), torch.std(lib)
        lib = (lib - method.xyz_mean) / method.xyz_std
        idx = method.get_coreset_idx_randomp(lib, n=n, eps=method.coreset_eps, lib='patch_xyz_lib',
                                             coreset_dtype=method.coreset_dtype)
        method.coreset_idx_by_lib["xyz"] = idx
        method.patch_xyz_lib = lib[idx]
        method.patch_rgb_lib = src["patch_libs"]["rgb"]


def to_gpu(method):
    for name in ("patch_rgb_lib", "patch_xyz_lib", "rgb_mean", "rgb_std", "xyz_mean", "xyz_std"):
        setattr(method, name, torch.as_tensor(getattr(method, name)).cuda())
    # Exact torch KNN for Point-MAE grouping: ~100x faster than knn_cuda at k=128; only tie-breaking
    # between equidistant points can differ.
    from models.models import _TorchKNN
    divider = method.deep_feature_extractor.xyz_backbone.group_divider
    if not isinstance(getattr(divider, 'knn', None), _TorchKNN):
        divider._modules.pop('knn', None)  # knn_cuda's KNN is a registered child nn.Module
        object.__setattr__(divider, 'knn', _TorchKNN(k=divider.group_size, transpose_mode=True))


def prepare(args, cls, build=True, gpu=True):
    """Runner method with the class memory bank loaded (from cache) or built; returns (method, kw, train_ds, n_fit)."""
    from hdfr_bjsb_runner import HDFRBJSBRunner
    method = HDFRBJSBRunner(args).methods[args.method_name]
    method.class_name = cls
    kw = dict(class_name=cls, rgb_size=args.rgb_size, xyz_size=args.xyz_size, gt_size=args.gt_size,
              dataset_path=args.dataset_path, img_process_method=args.img_process_method)
    train_ds = TrainDataset(**kw)
    n_fit = min(len(train_ds), args.max_sample + 1)  # fit() stops after flag > max_sample, i.e. max_sample+1 samples
    if getattr(args, "train_drop_frac", 0.0) > 0:
        # training-subset resampling: drop a random fraction of the bank images (held-out normals are unchanged;
        # only meaningful for datasets whose held-out set is not the training tail, i.e. MVTec 3D-AD)
        rng = np.random.RandomState(10007 + args.train_drop_seed)
        keep = np.sort(rng.choice(n_fit, n_fit - int(round(args.train_drop_frac * n_fit)), replace=False))
        train_ds = torch.utils.data.Subset(train_ds, keep.tolist())
        n_fit = len(keep)
    if getattr(args, "memory_backend", "knn") == "pca_residual":
        for i, (sample, _) in enumerate(tqdm(loader(train_ds, args), desc=f"{cls} PCA library", mininterval=5)):
            if i >= n_fit:
                break
            method.add_sample_to_mem_bank(sample, class_name=cls)
        fit_pca(method, args.pca_var, getattr(args, "pca_k", 0))
        to_gpu(method)
        return method, kw, train_ds, n_fit
    if not (method.load_feature_cache(cls) and method._cache_contains_coreset):
        if not build:
            raise SystemExit(f"No compatible coreset cache for {cls} in {args.cache_features_dir}")
        build_bank(method, args, loader(train_ds, args), n_fit, cls)
        method.save_feature_cache(cls)
        method._move_loaded_feature_cache()
    if gpu:
        to_gpu(method)
    return method, kw, train_ds, n_fit


def loader(ds, args):
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, drop_last=False)


def score_splits(method, args, kw, train_ds, n_fit, splits=("train", "heldout", "test"), knn_k=0, loo=False,
                 perturb=None):
    cls = kw["class_name"]
    out, heldout_src = {}, None
    if "train" in splits:
        out["train"] = run_set(method, loader(train_ds, args), f"{cls} train(in-sample)", stop=n_fit, knn_k=knn_k)
    if loo:
        out["train_loo"] = run_set(method, loader(train_ds, args), f"{cls} train(leave-one-out)", stop=n_fit,
                                   loo=True)
    if "heldout" in splits:
        val_dir = os.path.join(args.dataset_path, cls, 'validation', 'good', 'xyz')
        if os.path.isdir(val_dir):
            out["heldout"] = run_set(method, loader(ValidationDataset(**kw), args), f"{cls} validation(held-out)",
                                     knn_k=knn_k)
            heldout_src = "validation/good"
        elif len(train_ds) > n_fit:
            out["heldout"] = run_set(method, loader(train_ds, args), f"{cls} train-tail(held-out)", start=n_fit,
                                     knn_k=knn_k)
            heldout_src = f"train[{n_fit}:]"
    if "test" in splits:
        out["test"] = run_set(method, loader(TestDataset(**kw), args), f"{cls} test", test=True, knn_k=knn_k,
                              perturb=perturb)
    return out, heldout_src


def environment():
    """git commit, GPU, driver, CUDA and PyTorch versions for config records."""
    import subprocess
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)),
                                  timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"git_commit": sh(["git", "rev-parse", "HEAD"]), "git_dirty": bool(sh(["git", "status", "--porcelain",
                                                                                   "--untracked-files=no"])),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "driver": sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]).splitlines()[:1],
            "cuda": torch.version.cuda, "torch": torch.__version__}


def save_dump(out, heldout_src, args, dump_dir, cls, extra=None):
    os.makedirs(dump_dir, exist_ok=True)
    for split, res in out.items():
        np.savez_compressed(os.path.join(dump_dir, f"{cls}_{split}.npz"), **res)
    meta = {"class": cls, "heldout_source": heldout_src, "score_order": ["xyz", "rgb"],
            "note": "s and maps are BEFORE lambda scaling", "args": vars(args), "env": environment(), **(extra or {})}
    for split, res in out.items():
        meta[f"n_{split}"] = int(len(res["labels"]))
    with open(os.path.join(dump_dir, f"{cls}_meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return meta


def evaluate_dump(d, args, image_rule, pixel_rule):
    """Metrics of one class from its train / heldout / test arrays, with the rules of tools/fusion_offline.py."""
    from sklearn.metrics import roc_auc_score
    from tools.fusion_offline import fit_rule, image_features, pick, pixels
    from utils.au_pro_util import calculate_au_pro
    lam_img = np.array([args.xyz_s_lambda, args.rgb_s_lambda])
    lam_pix = np.array([args.xyz_smap_lambda, args.rgb_smap_lambda])
    test = d["test"]
    y = test["labels"]
    feats = {s: image_features(d[s]) for s in ("train", "heldout", "test")}
    f, rule, src = IMAGE_RULES[image_rule]
    lam = lam_img if f == "s" else np.ones(2)
    img = fit_rule(rule, pick(feats, src, lambda x: x[f]), lam, args.ocsvm_nu, args.ocsvm_maxiter)(feats["test"][f])
    prule, psrc = PIXEL_RULES[pixel_rule]
    px = fit_rule(prule, pick(d, psrc, pixels), lam_pix, args.ocsvm_nu, args.ocsvm_maxiter)(pixels(test))
    H, W = test["maps"].shape[2:]
    maps = list(px.reshape(len(y), H, W))
    gts = [g.astype(np.float32) for g in test["gts"]]
    return {"image_rocauc": roc_auc_score(y, img), "pixel_rocauc": roc_auc_score(test["gts"].reshape(-1), px),
            "au_pro": calculate_au_pro(gts, maps)[0], "au_pro_001": calculate_au_pro(gts, maps, 0.01)[0],
            "au_pro_100": calculate_au_pro(gts, maps, 1.0)[0]}


def run_class(args, cls):
    """main.py entry for the score-export pipeline: returns the five per-method metric dicts of evaluate()."""
    if not args.use_gpu_dist:
        print("[WARN] score-export pipeline keeps the memory bank on the GPU (as with --use_gpu_dist)")
    method, kw, train_ds, n_fit = prepare(args, cls)
    out, heldout_src = score_splits(method, args, kw, train_ds, n_fit, knn_k=KNN_EXTRA)
    if "heldout" not in out:
        raise SystemExit(f"{cls}: no held-out normals (needs validation/good or more than max_sample+1 train images)")
    r = evaluate_dump(out, args, args.fusion_rule, args.pixel_fusion)
    if args.dump_scores:
        save_dump(out, heldout_src, args, args.dump_scores, cls,
                  extra={"metrics": r, "fusion_rule": args.fusion_rule, "pixel_fusion": args.pixel_fusion})
    name = args.method_name
    print(f"Class: {cls}, {name} [{args.fusion_rule} / pixel {args.pixel_fusion}] I-AUROC: {r['image_rocauc']:.3f}, "
          f"P-AUROC: {r['pixel_rocauc']:.3f}, AUPRO: {r['au_pro_100']:.3f}, AUPRO@30%: {r['au_pro']:.3f}, "
          f"AUPRO@1%: {r['au_pro_001']:.3f}")
    rnd = lambda k: {name: round(float(r[k]), 3)}  # noqa: E731
    return rnd("image_rocauc"), rnd("pixel_rocauc"), rnd("au_pro"), rnd("au_pro_001"), rnd("au_pro_100")
