"""Offline score-fusion evaluation from per-class score dumps (main.py --dump_scores).

Every fusion rule is fitted on NORMAL samples only (in-sample training normals, held-out normals, or
both); test labels are used only to compute the metrics.

The method uses max|zmax|ho for the image score (BJSB) and pix:zsum|ho for the pixel map (zcal_mean); the other
variants are fusion baselines and ablations.

Variant names are <features>|<rule>|<normal source>:
  features  s      (s_xyz, s_rgb) image scores of the pipeline (reweighted max patch distance)
            max    per-modality maximum of the anomaly map
            top1   per-modality mean of the top 1% anomaly-map pixels
            s+max, s+top1   concatenations (4-D)
            fmax:<pixel variant>   maximum of the fused pixel map of that pixel variant
  rules     bjsb (linear SGD-OCSVM, pipeline score), ws (lambda-weighted sum), sum / rawmax (equal weights, raw max),
            mmsum / mmmax (min-max normalised with the normal range), wslf (sum weighted by 1/std of the normals:
            label-free lambda), invcv (weights mean/std of the normals), zsum / zmax (z-scores),
            cdf (sum of per-modality empirical-CDF ranks), maha (Gaussian), rbf (RBF OC-SVM on z-scores),
            kde (Gaussian KDE on z-scores)
  source    in (training normals, in-sample), ho (held-out normals), all (both), loo (leave-one-out training
            scores, when the dump includes them)
  K-curve (dumps with k-NN distances): s@K<k>|bjsb|in recomputes the image score with K neighbours.
  Single modalities: xyz_only / rgb_only (image score s), *_only_a (anomaly-map max), pix:*_only (maps).

--quick evaluates only the method rule and the main fusion baselines.
--ref_dump_dir takes train / heldout from another dump (perturbed test-only dumps).
"""
import os
import sys
import json
import argparse
from multiprocessing import Pool

import numpy as np
from sklearn import linear_model, svm
from sklearn.neighbors import KernelDensity
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.au_pro_util import calculate_au_pro  # noqa: E402

PRIMARY = "s|bjsb|ho"
METRICS = ["I-AUROC", "P-AUROC", "AUPRO@30%", "AUPRO@1%"]


def fit_rule(kind, normals, lam, nu, max_iter):
    """Return a scorer z -> anomaly score (higher = more anomalous), fitted on unscaled normal vectors."""
    if kind == "bjsb":
        fuser = linear_model.SGDOneClassSVM(random_state=42, nu=nu, max_iter=max_iter)
        fuser.fit(normals * lam)
        return lambda z: fuser.score_samples(z * lam)  # the score the pipeline uses
    if kind == "ws":
        return lambda z: (z * lam).sum(1)
    if kind == "sum":  # fixed, equal weights on the raw scores
        return lambda z: z.sum(1)
    if kind == "rawmax":
        return lambda z: z.max(1)
    if kind in ("mmsum", "mmmax"):  # min-max normalisation with the normal range
        lo, hi = normals.min(0), normals.max(0)
        mm = lambda z: (z - lo) / (hi - lo + 1e-12)  # noqa: E731
        return (lambda z: mm(z).sum(1)) if kind == "mmsum" else (lambda z: mm(z).max(1))
    mu, sd = normals.mean(0), normals.std(0) + 1e-12
    if kind == "wslf":
        return lambda z: (z / sd).sum(1)
    if kind == "invcv":  # adaptive weights 1 / coefficient of variation of the normal scores
        return lambda z: (z * (mu / sd)).sum(1)
    zs = lambda z: (z - mu) / sd  # noqa: E731
    if kind == "zsum":
        return lambda z: zs(z).sum(1)
    if kind == "zmax":
        return lambda z: zs(z).max(1)
    if kind == "cdf":
        srt = np.sort(normals, axis=0)
        return lambda z: sum(np.searchsorted(srt[:, j], z[:, j], side="right") / len(srt) + zs(z)[:, j] * 1e-6
                             for j in range(z.shape[1]))  # tiny z-term breaks ties beyond the normal range
    if kind == "maha":
        prec = np.linalg.pinv(np.cov(normals, rowvar=False))
        return lambda z: np.einsum('ij,jk,ik->i', z - mu, prec, z - mu)
    if kind == "rbf":
        oc = svm.OneClassSVM(kernel="rbf", gamma="scale", nu=nu).fit(zs(normals))
        return lambda z: -oc.decision_function(zs(z))
    if kind == "kde":
        bw = max(1e-3, len(normals) ** (-1.0 / (normals.shape[1] + 4)))  # Scott's rule on z-scored data
        kde = KernelDensity(bandwidth=bw).fit(zs(normals))
        return lambda z: -kde.score_samples(zs(z))
    raise ValueError(kind)


def map_stats(maps):
    """(N, 2, H, W) maps -> per-modality max and top-1% mean, each (N, 2)."""
    m = maps.astype(np.float32).reshape(len(maps), 2, -1)
    k = max(1, m.shape[-1] // 100)
    top = np.partition(m, -k, axis=-1)[..., -k:]
    return m.max(-1), top.mean(-1)


def image_features(split):
    mx, top1 = map_stats(split["maps"])
    s = split["s"]
    return {"s": s, "max": mx, "top1": top1, "s+max": np.hstack([s, mx]), "s+top1": np.hstack([s, top1])}


IMAGE_VARIANTS = (
    [("s", r, src) for r, src in [("bjsb", "in"), ("bjsb", "ho"), ("bjsb", "all"), ("ws", "in"),
                                  ("zsum", "in"), ("zsum", "ho"), ("zmax", "ho"), ("cdf", "ho"),
                                  ("maha", "ho"), ("rbf", "ho"), ("kde", "ho")]]
    + [(f, r, "ho") for f in ("max", "top1") for r in ("zsum", "zmax", "cdf", "maha", "rbf")]
    + [(f, r, "ho") for f in ("s+max", "s+top1") for r in ("zsum", "maha", "rbf")]
)
PIXEL_VARIANTS = [("bjsb", "in"), ("bjsb", "ho"), ("bjsb", "all"), ("ws", "in"), ("zsum", "ho"), ("zsum", "in"),
                  ("wslf", "ho"), ("zmax", "ho")]
QUICK_IMAGE = [("max", "zmax", "ho"), ("s", "ws", "in"), ("s", "bjsb", "in"), ("s", "bjsb", "ho"), ("max", "zsum", "ho")]
QUICK_PIXEL = [("bjsb", "in"), ("ws", "in"), ("wslf", "ho"), ("zmax", "ho"), ("zsum", "ho")]
K_CURVE = (2, 3, 5, 10, 20)


def reweighted(knn, dim, K):
    """Eq. 15 score from exported neighbour distances: knn[..., 0] = s*, knn[..., 1:] = |m_test - nn_i(m*)|."""
    s_star, nb = knn[..., 0], knn[..., 1:K]
    D = np.sqrt(dim)
    return (1 - np.exp(s_star / D) / np.exp(nb / D[..., None]).sum(-1)) * s_star


def pick(d, src, f):
    if src == "in":
        return f(d["train"])
    if src == "ho":
        return f(d["heldout"])
    if src == "loo":
        return f(d["train_loo"])
    return np.concatenate([f(d["train"]), f(d["heldout"])])


def pixels(split):
    return split["maps"].astype(np.float32).transpose(0, 2, 3, 1).reshape(-1, 2)


def eval_class(job):
    dump_dir, cls, a = job
    ref = a.ref_dump_dir or dump_dir
    d = {s: dict(np.load(os.path.join(ref, f"{cls}_{s}.npz"))) for s in ("train", "heldout")}
    d["test"] = dict(np.load(os.path.join(dump_dir, f"{cls}_test.npz")))
    if os.path.exists(os.path.join(ref, f"{cls}_train_loo.npz")):
        d["train_loo"] = dict(np.load(os.path.join(ref, f"{cls}_train_loo.npz")))
    lam_img = np.array([a.xyz_s_lambda, a.rgb_s_lambda])
    lam_pix = np.array([a.xyz_smap_lambda, a.rgb_smap_lambda])
    feats = {s: image_features(d[s]) for s in d}
    test = d["test"]
    y = test["labels"]
    H, W = test["maps"].shape[2:]
    out = {}

    image_variants = list(QUICK_IMAGE if a.quick else IMAGE_VARIANTS)
    if "train_loo" in d:
        feats["train_loo"] = image_features(d["train_loo"])
        image_variants.append(("max", "zmax", "loo"))
    if all("knn" in d[s] for s in ("train", "heldout", "test")):
        for K in K_CURVE:
            for s_ in ("train", "heldout", "test"):
                feats[s_][f"s@K{K}"] = reweighted(d[s_]["knn"], d[s_]["dim"].astype(np.float64), K)
            image_variants.append((f"s@K{K}", "bjsb", "in"))
        # consistency check: K = n_reweight = 3 must reproduce the pipeline score
        err = np.abs(feats["test"]["s@K3"] - d["test"]["s"]).max()
        if err > 1e-3 * np.abs(d["test"]["s"]).max():
            print(f"[WARN] {cls}: K=3 recomputation differs from s by {err:.3g}", flush=True)
    for f, rule, src in image_variants:
        lam = lam_img if f.startswith("s") and "+" not in f else np.ones(feats["test"][f].shape[1])
        normals = pick(feats, src, lambda x: x[f])
        out[f"{f}|{rule}|{src}"] = {"I-AUROC": roc_auc_score(y, fit_rule(rule, normals, lam, a.ocsvm_nu,
                                                                           a.ocsvm_maxiter)(feats["test"][f]))}

    gts = [g.astype(np.float32) for g in test["gts"]]
    pix_labels = test["gts"].reshape(-1)
    test_px = pixels(test)
    for rule, src in (QUICK_PIXEL if a.quick else PIXEL_VARIANTS):
        px = fit_rule(rule, pick(d, src, pixels), lam_pix, a.ocsvm_nu, a.ocsvm_maxiter)(test_px)
        maps = px.reshape(len(y), H, W)
        name = f"pix:{rule}|{src}"
        out[name] = {"P-AUROC": roc_auc_score(pix_labels, px),
                     "AUPRO@30%": calculate_au_pro(gts, list(maps))[0],
                     "AUPRO@1%": calculate_au_pro(gts, list(maps), 0.01)[0]}
        out[f"fmax:{rule}|{src}"] = {"I-AUROC": roc_auc_score(y, maps.reshape(len(y), -1).max(1))}

    for j, m in enumerate(("xyz", "rgb")):
        out[f"{m}_only"] = {"I-AUROC": roc_auc_score(y, test["s"][:, j])}
        out[f"{m}_only_a"] = {"I-AUROC": roc_auc_score(y, feats["test"]["max"][:, j])}
        px = test_px[:, j]
        maps = px.reshape(len(y), H, W)
        out[f"pix:{m}_only"] = {"P-AUROC": roc_auc_score(pix_labels, px),
                                "AUPRO@30%": calculate_au_pro(gts, list(maps))[0],
                                "AUPRO@1%": calculate_au_pro(gts, list(maps), 0.01)[0]}
    n = {"n_train": len(d["train"]["s"]), "n_heldout": len(d["heldout"]["s"]), "n_test": len(y)}
    print(f"[done] {cls} {n}", flush=True)
    return cls, out, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--xyz_s_lambda", type=float, default=1.0)
    p.add_argument("--rgb_s_lambda", type=float, default=0.20)
    p.add_argument("--xyz_smap_lambda", type=float, default=1.0)
    p.add_argument("--rgb_smap_lambda", type=float, default=0.25)
    p.add_argument("--ocsvm_nu", type=float, default=0.18)
    p.add_argument("--ocsvm_maxiter", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--ref_dump_dir", default="")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    with Pool(max(1, min(a.workers, len(a.classes)))) as pool:
        results = pool.map(eval_class, [(a.dump_dir, c, a) for c in a.classes])

    import pandas as pd
    rows = [{"class": cls, "variant": v, **{m: r.get(m, np.nan) for m in METRICS}}
            for cls, out, _ in results for v, r in out.items()]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "per_class.csv"), index=False, float_format="%.4f")
    mean = df.groupby("variant", sort=False)[METRICS].mean().round(3)
    mean.to_csv(os.path.join(a.out_dir, "mean.csv"))
    piv = df.pivot(index="class", columns="variant", values="I-AUROC").round(3)
    piv.to_csv(os.path.join(a.out_dir, "per_class_iauroc.csv"))
    with open(os.path.join(a.out_dir, "config.json"), "w") as f:
        json.dump({"args": vars(a), "primary_variant": PRIMARY, "image_variants": IMAGE_VARIANTS,
                   "pixel_variants": PIXEL_VARIANTS, "counts": {c: n for c, _, n in results}}, f, indent=2)
    pd.set_option("display.width", 200)
    print("\nMean over classes:\n", mean.to_string())


if __name__ == "__main__":
    main()
