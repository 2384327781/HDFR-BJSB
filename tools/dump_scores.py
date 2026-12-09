"""Dump per-modality anomaly scores for offline fusion experiments (see score_pipeline.py).

Loads or builds the memory bank of one class and dumps the unscaled (s_xyz, s_rgb) image scores and the
(A_xyz, A_rgb) pixel maps for the train (in-sample), heldout and test sets. Extra exports:

  --dump_knn       distances to the 19 nearest bank neighbours (offline K-curve up to K = 20)
  --dump_loo       leave-one-out training scores (bank entries of the scored image are masked)
  --dump_test_only + --dump_perturb NAME --dump_perturb_level L --dump_trial T
                   score only the (perturbed) test set with the cached clean bank; the clean train / heldout dumps
                   of the same configuration supply the normal statistics offline (fusion_offline --ref_dump_dir)

Usage: same arguments as main.py for one class, plus --dump_dir.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import build_parser, finalize_args  # noqa: E402
from score_pipeline import KNN_EXTRA, prepare, score_splits, save_dump, ValidationDataset  # noqa: E402,F401
from utils.utils import set_seeds  # noqa: E402


def main():
    parser = build_parser()
    parser.add_argument('--dump_dir', required=True, type=str)
    parser.add_argument('--dump_gpu_dist', default=False, action='store_true',
                        help='Keep memory banks on the GPU for the NN search (much faster; float results can differ '
                             'from the CPU path of the original main.py in the last digits).')
    parser.add_argument('--dump_build_bank', default=False, action='store_true',
                        help='Build and cache the memory bank (as main.py fit() does) when no cache exists.')
    parser.add_argument('--dump_reuse_xyz_from', default='', type=str,
                        help='With --dump_build_bank: reuse the geometry coreset of a compatible cache in this '
                             'directory and rebuild only the RGB library (RGB-side ablations).')
    parser.add_argument('--dump_reuse_rgb_from', default='', type=str,
                        help='With --dump_build_bank and --fix_norm_stats: reuse the RGB coreset of a compatible '
                             'cache and rebuild only the geometry library (XYZ-side ablations).')
    parser.add_argument('--dump_seed', default=0, type=int,
                        help='RNG seed for the scoring passes (only matters while Point-MAE DropPath is active).')
    parser.add_argument('--dump_knn', default=False, action='store_true')
    parser.add_argument('--dump_loo', default=False, action='store_true')
    parser.add_argument('--dump_test_only', default=False, action='store_true')
    parser.add_argument('--dump_perturb', default='', type=str)
    parser.add_argument('--dump_perturb_level', default=0.0, type=float)
    parser.add_argument('--dump_trial', default=0, type=int)
    args = finalize_args(parser.parse_args())
    cls = args.class_name

    method, kw, train_ds, n_fit = prepare(args, cls, build=args.dump_build_bank and not args.dump_test_only,
                                          gpu=args.dump_gpu_dist)
    set_seeds(args.dump_seed)
    loo = args.dump_loo and bool(getattr(method, "coreset_idx_by_lib", {}).get("xyz") is not None)
    if args.dump_loo and not loo:
        print(f"[DUMP][WARN] {cls}: cache has no coreset indices, leave-one-out scores skipped")
    perturb = (args.dump_perturb, args.dump_perturb_level, args.dump_trial) if args.dump_perturb else None
    splits = ("test",) if args.dump_test_only else ("train", "heldout", "test")
    out, heldout_src = score_splits(method, args, kw, train_ds, n_fit, splits=splits,
                                    knn_k=KNN_EXTRA if args.dump_knn else 0, loo=loo, perturb=perturb)
    meta = save_dump(out, heldout_src, args, args.dump_dir, cls,
                     extra={"perturb": list(perturb) if perturb else None, "pca_k": getattr(method, "pca_k", None),
                            "pca_var_explained": getattr(method, "pca_var_explained", None)})
    print(f"[DUMP] {cls}: " + " ".join(f"{k}={v}" for k, v in meta.items() if k.startswith("n_"))
          + f" ({heldout_src})")


if __name__ == '__main__':
    main()
