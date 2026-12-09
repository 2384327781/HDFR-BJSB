"""Convert Real-IAD D3 (raw zips + split jsons) to the MVTec 3D-AD layout read by dataset.py.

Split: the official json, train (normal only) and test. The official "validation" list (200 anomalous samples whose paths
are in neither train nor test) is not used. RGB = the json image_path (RGBL05 lighting).

The XYZ tiff of Real-IAD D3 stores the height z (mm) on the camera pixel grid (x / y channels are constants, NaN where
there is no measurement, background already removed). The organized cloud is rebuilt on that grid:
X = (col + 1) * s, Y = (row + 1) * s, Z = z, s = 0.01 mm (the grid step of the dataset's PCD files), converted to
metres like MVTec 3D-AD; missing points are zeros (the +1 keeps valid points off the zero convention).

Registration (checked on the raw data by edge cross-correlation): the RGB crop is the top-left window of the XYZ crop,
which for ~720 test anomalies is up to ~80 px larger on the bottom / right; masks come at either size. XYZ and mask are
cut to the RGB window. 125 test normals (common_mode_filter, connector_housing_female, crimp_st_cable_mount_box,
dc_power_connector) are uncropped full frames: RGB and XYZ are cut to a square around the bounding box of the valid XYZ
points with the class's median training margin, as the training crops are. Heights carry per-capture offsets of several
mm between sessions, so z is re-referenced to the median height of the valid points of each sample (label free).

Stored sizes (the loader resizes again to rgb_size / xyz_size / gt_size): RGB 784 x 784 bicubic, XYZ 448 x 448
nearest, GT 784 x 784 nearest.
"""
import argparse
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import tifffile
import torch
from PIL import Image

STEP_MM = 0.01
RGB_OUT, XYZ_OUT = 784, 448


def window(a, y0, x0, h, w, fill):
    """a[y0:y0+h, x0:x0+w], padded with fill outside a."""
    out = np.full((h, w) + a.shape[2:], fill, a.dtype)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + h, a.shape[0]), min(x0 + w, a.shape[1])
    out[ys - y0:ye - y0, xs - x0:xe - x0] = a[ys:ye, xs:xe]
    return out


def bbox(valid):
    ys, xs = np.nonzero(valid.any(1))[0], np.nonzero(valid.any(0))[0]
    return ys[0], ys[-1], xs[0], xs[-1]


def train_margin(zf, prefix, items, n=20):
    """Median (crop side - longest bounding-box side of the valid points) / 2 over the first n training crops."""
    m = []
    for it in items[:n]:
        z = tifffile.imread(io.BytesIO(zf.read(prefix + it["xyz_path"])))[..., 2]
        y0, y1, x0, x1 = bbox(~np.isnan(z))
        m.append((z.shape[0] - max(y1 - y0, x1 - x0) - 1) / 2)
    return int(round(np.median(m)))


def organized(z):
    valid = ~np.isnan(z)
    if valid.any():
        z = z - np.median(z[valid])
    h, w = z.shape
    valid = ~np.isnan(z)
    rows, cols = np.mgrid[0:h, 0:w].astype(np.float32)
    pc = np.stack([(cols + 1) * STEP_MM, (rows + 1) * STEP_MM, np.nan_to_num(z)], -1) * 1e-3
    pc[~valid] = 0
    t = torch.from_numpy(pc).permute(2, 0, 1)[None]
    return torch.nn.functional.interpolate(t, size=(XYZ_OUT, XYZ_OUT), mode="nearest")[0].permute(1, 2, 0).numpy()


def convert_class(job):
    zip_path, js, out = job
    meta = json.load(open(js))
    prefix = meta["meta"]["prefix"]
    cls = prefix.strip("/")
    n, margin = 0, None
    with zipfile.ZipFile(zip_path) as zf:
        for split in ("train", "test"):
            for it in meta[split]:
                kind = "good" if it["anomaly_class"] == "OK" else it["anomaly_class"]
                if not it.get("image_path") or not it.get("xyz_path") or (kind != "good" and not it.get("mask_path")):
                    print(f"[skip] {cls} {split}: entry without paths ({it['anomaly_class']})", flush=True)
                    continue  # 2 empty test entries in crimp_st_cable_mount_box
                sid = it["image_path"].split("/")[-2].lstrip("S")
                d = os.path.join(out, cls, split, kind)
                rgb_f, xyz_f = os.path.join(d, "rgb", f"{sid}.png"), os.path.join(d, "xyz", f"{sid}.tiff")
                if os.path.exists(xyz_f) and os.path.exists(rgb_f):
                    n += 1
                    continue
                for sub in ("rgb", "xyz") + (("gt",) if kind != "good" else ()):
                    os.makedirs(os.path.join(d, sub), exist_ok=True)
                rgb = np.asarray(Image.open(io.BytesIO(zf.read(prefix + it["image_path"]))).convert("RGB"))
                z = tifffile.imread(io.BytesIO(zf.read(prefix + it["xyz_path"])))[..., 2]
                h, w = rgb.shape[:2]
                if h != w:  # uncropped full frame
                    assert z.shape == (h, w), (cls, sid, z.shape, rgb.shape)
                    if margin is None:
                        margin = train_margin(zf, prefix, meta["train"])
                    y0, y1, x0, x1 = bbox(~np.isnan(z))
                    side = max(y1 - y0, x1 - x0) + 1 + 2 * margin
                    cy, cx = (y0 + y1 + 1) // 2, (x0 + x1 + 1) // 2
                    y0, x0, h = cy - side // 2, cx - side // 2, side
                    rgb, z = window(rgb, y0, x0, side, side, 0), window(z, y0, x0, side, side, np.nan)
                else:
                    z = window(z, 0, 0, h, w, np.nan)  # RGB = top-left window of the XYZ crop
                Image.fromarray(rgb).resize((RGB_OUT, RGB_OUT), Image.BICUBIC).save(rgb_f)
                tifffile.imwrite(xyz_f, organized(z).astype(np.float32))
                if kind != "good":
                    m = np.asarray(Image.open(io.BytesIO(zf.read(prefix + it["mask_path"]))).convert("L"))
                    m = Image.fromarray(window(m, 0, 0, h, w, 0)).resize((RGB_OUT, RGB_OUT), Image.NEAREST)
                    Image.fromarray(((np.asarray(m) > 127) * 255).astype(np.uint8)).save(os.path.join(d, "gt", f"{sid}.png"))
                n += 1
    return f"{cls}: {n} samples"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="directory with <class>.zip")
    ap.add_argument("--json_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--classes", nargs="*")
    ap.add_argument("--workers", default=10, type=int)
    a = ap.parse_args()
    classes = a.classes or sorted(f[:-5] for f in os.listdir(a.json_dir) if f.endswith(".json"))
    jobs = [(os.path.join(a.raw_dir, f"{c}.zip"), os.path.join(a.json_dir, f"{c}.json"), a.out) for c in classes]
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(convert_class, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
