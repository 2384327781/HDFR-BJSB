"""Test-time perturbations for (rgb, organized_pc, depth) tuple samples (robustness evaluation).

RGB tensors are ImageNet-normalised (1, 3, H, W); perturbations are applied in [0, 1] colour space and the result is
normalised again. Organized point clouds are (1, 3, h, w) with missing points stored as zeros; geometric
perturbations keep that convention (removed points become zeros). Strengths are relative where a physical unit would
be dataset-specific: point jitter and geometric drift are fractions of the object's bounding-box diagonal.

Random perturbations draw from a generator seeded by (trial, sample index), so every condition is reproducible.
"""
import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# name -> (modality, random?)
PERTURBATIONS = {
    "rgb_gauss": ("rgb", True), "rgb_blur": ("rgb", False), "rgb_jpeg": ("rgb", False),
    "brightness": ("rgb", False), "gamma": ("rgb", False), "white_balance": ("rgb", False),
    "photo_drift": ("rgb", False),
    "xyz_jitter": ("xyz", True), "xyz_dropout": ("xyz", True), "xyz_occlusion": ("xyz", True),
    "misalign_shift": ("xyz", False), "misalign_rot": ("xyz", False), "geo_drift": ("xyz", False),
    # synthetic anomalies; level = area fraction
    "syn_rgb": ("rgb", True), "syn_xyz": ("xyz", True),
}


def _to01(rgb):
    return (rgb * STD.to(rgb) + MEAN.to(rgb)).clamp(0, 1)


def _from01(x):
    return (x.clamp(0, 1) - MEAN.to(x)) / STD.to(x)


def _gaussian_blur(x, sigma):
    k = int(2 * math.ceil(3 * sigma) + 1)
    t = torch.arange(k, dtype=x.dtype) - k // 2
    g = torch.exp(-t ** 2 / (2 * sigma ** 2))
    g = (g / g.sum()).to(x)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), g.view(1, 1, 1, k).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), g.view(1, 1, k, 1).repeat(c, 1, 1, 1), groups=c)


def _jpeg(x, quality):
    arr = (x[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    out = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1).unsqueeze(0).to(x)


def _photometric(x, gain=1.0, gamma=1.0, wb=(1.0, 1.0, 1.0)):
    x = (x * gain).clamp(0, 1) ** gamma
    return x * torch.tensor(wb, dtype=x.dtype).view(1, 3, 1, 1)


def perturb_rgb(rgb, name, level, gen):
    x = _to01(rgb.float())
    if name == "rgb_gauss":
        x = x + torch.randn(x.shape, generator=gen) * level
    elif name == "rgb_blur":
        x = _gaussian_blur(x, level)
    elif name == "rgb_jpeg":
        x = _jpeg(x, level)
    elif name == "brightness":
        x = _photometric(x, gain=level)
    elif name == "gamma":
        x = _photometric(x, gamma=level)
    elif name == "white_balance":  # level > 1 warm (R up, B down), < 1 cool
        x = _photometric(x, wb=(level, 1.0, 2.0 - level))
    elif name == "photo_drift":  # global batch-to-batch photometric drift: gain, gamma and colour cast together
        x = _photometric(x, gain=1.0 - level, gamma=1.0 + level, wb=(1.0 + level / 2, 1.0, 1.0 - level / 2))
    else:
        raise ValueError(name)
    return _from01(x).to(rgb.dtype)


def _valid(pc):
    return pc.abs().sum(1, keepdim=True) > 0  # (1, 1, h, w)


def _extent(pc, valid):
    pts = pc[0].permute(1, 2, 0)[valid[0, 0]]
    return float((pts.max(0).values - pts.min(0).values).norm()) if len(pts) else 1.0, pts


def _warp_grid(pc, valid, theta):
    """Resample an organized point cloud with an affine grid (nearest neighbour, zeros outside)."""
    grid = F.affine_grid(theta.view(1, 2, 3).to(pc), pc.shape, align_corners=False)
    out = F.grid_sample(pc, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    v = F.grid_sample(valid.to(pc), grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5
    return out * v


def perturb_xyz(pc, name, level, gen):
    pc = pc.float().clone()
    valid = _valid(pc)
    h, w = pc.shape[-2:]
    if name == "xyz_jitter":
        ext, _ = _extent(pc, valid)
        pc = pc + torch.randn(pc.shape, generator=gen) * level * ext * valid
    elif name == "xyz_dropout":
        keep = torch.rand((1, 1, h, w), generator=gen) >= level
        pc = pc * keep
    elif name == "xyz_occlusion":  # square hole, side = level * sqrt(object area), centred on a random valid pixel
        ys, xs = torch.nonzero(valid[0, 0], as_tuple=True)
        if len(ys):
            i = int(torch.randint(len(ys), (1,), generator=gen))
            side = max(1, int(round(level * math.sqrt(len(ys)))))
            y0, x0 = max(0, int(ys[i]) - side // 2), max(0, int(xs[i]) - side // 2)
            pc[..., y0:y0 + side, x0:x0 + side] = 0
    elif name == "misalign_shift":  # geometry shifted by `level` pixels (xyz grid) right and down relative to RGB
        theta = torch.tensor([[1.0, 0.0, -2.0 * level / w], [0.0, 1.0, -2.0 * level / h]])
        pc = _warp_grid(pc, valid, theta)
    elif name == "misalign_rot":  # in-plane rotation of the geometry grid by `level` degrees about the centre
        a = math.radians(level)
        theta = torch.tensor([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]])
        pc = _warp_grid(pc, valid, theta)
    elif name == "geo_drift":  # global drift: scale about the centroid by (1+level), shift along z by level*extent
        ext, pts = _extent(pc, valid)
        if len(pts):
            c = pts.mean(0).view(1, 3, 1, 1)
            pc = ((pc - c) * (1.0 + level) + c + torch.tensor([0.0, 0.0, level * ext]).view(1, 3, 1, 1)) * valid
    else:
        raise ValueError(name)
    return pc


def syn_rgb(rgb, fg, area, gen):
    """CutPaste-style patch: a rectangle of `area` x foreground area (aspect U[0.5, 2]) cut at a random foreground
    location, rotated by k * 90 degrees, brightness / contrast jittered by U[-0.2, 0.2], pasted at another one.
    fg: (H, W) bool foreground mask at RGB resolution (all True when there is no geometry)."""
    x = _to01(rgb.float()).clone()
    H, W = x.shape[-2:]
    u = lambda a, b: float(a + (b - a) * torch.rand(1, generator=gen))  # noqa: E731
    n_fg = int(fg.sum()) or H * W
    aspect = math.exp(u(math.log(0.5), math.log(2.0)))
    ph = max(2, min(H - 1, int(round(math.sqrt(area * n_fg * aspect)))))
    pw = max(2, min(W - 1, int(round(math.sqrt(area * n_fg / aspect)))))
    ys, xs = torch.nonzero(fg, as_tuple=True)
    if not len(ys):
        ys, xs = torch.nonzero(torch.ones(H, W, dtype=torch.bool), as_tuple=True)

    def corner(h, w):
        i = int(torch.randint(len(ys), (1,), generator=gen))
        return min(max(0, int(ys[i]) - h // 2), H - h), min(max(0, int(xs[i]) - w // 2), W - w)

    y0, x0 = corner(ph, pw)
    patch = x[..., y0:y0 + ph, x0:x0 + pw]
    patch = torch.rot90(patch, int(torch.randint(4, (1,), generator=gen)), dims=(-2, -1))
    m = patch.mean()
    patch = ((patch - m) * (1 + u(-0.2, 0.2)) + m + u(-0.2, 0.2)).clamp(0, 1)
    y1, x1 = corner(*patch.shape[-2:])
    x[..., y1:y1 + patch.shape[-2], x1:x1 + patch.shape[-1]] = patch
    return _from01(x).to(rgb.dtype)


def _foreground(pc):
    """(h, w) bool object mask: the valid points; when the background was not removed (every grid point valid,
    Eyecandies), the points farther than 1 % of the diagonal from the dominant RANSAC plane."""
    valid = _valid(pc)[0, 0]
    if not bool(valid.all()):
        return valid
    import open3d as o3d
    pts = pc[0].permute(1, 2, 0).reshape(-1, 3).double().numpy()
    diag = float(np.linalg.norm(pts.max(0) - pts.min(0)))
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    o3d.utility.random.seed(0)
    (a, b, c, d), _ = cloud.segment_plane(distance_threshold=0.005 * diag, ransac_n=3, num_iterations=200)
    dist = np.abs(pts @ np.array([a, b, c]) + d) / np.linalg.norm([a, b, c])
    fg = torch.from_numpy(dist > 0.01 * diag).view(valid.shape)
    return fg if bool(fg.any()) else valid


def syn_xyz(pc, area, gen, height=0.01, fg=None):
    """Local protrusion / dent on an organized point cloud: the `area` fraction of foreground points nearest (in the
    pixel grid) to a random foreground centre move by +/- height * diag along the local surface normal (smallest
    principal axis of the region); diag = foreground bounding-box diagonal."""
    pc = pc.float().clone()
    fg = _foreground(pc) if fg is None else fg
    ys, xs = torch.nonzero(fg, as_tuple=True)
    if len(ys) < 3:
        return pc
    pts = pc[0, :, ys, xs].T
    ext = float((pts.max(0).values - pts.min(0).values).norm())
    i = int(torch.randint(len(ys), (1,), generator=gen))
    d = ((ys - ys[i]).float() ** 2 + (xs - xs[i]).float() ** 2)
    k = max(3, int(round(area * len(ys))))
    idx = torch.topk(d, k, largest=False).indices
    reg = pts[idx]
    normal = torch.linalg.eigh(torch.cov(reg.T.double()))[1][:, 0].float()
    sign = 1.0 if float(torch.rand(1, generator=gen)) < 0.5 else -1.0
    pc[0, :, ys[idx], xs[idx]] += (sign * height * ext * normal).view(3, 1)
    return pc


def apply_perturbation(sample, name, level, trial, index):
    """Return a perturbed copy of a (rgb, organized_pc, depth) tuple sample."""
    modality, _ = PERTURBATIONS[name]
    gen = torch.Generator().manual_seed(1000003 * (trial + 1) + index)
    rgb, pc = sample[0], sample[1]
    if name == "syn_rgb":
        fg = F.interpolate(_foreground(pc).float()[None, None], size=rgb.shape[-2:], mode="nearest")[0, 0] > 0.5
        return (syn_rgb(rgb, fg, level, gen), pc, *sample[2:])
    if name == "syn_xyz":
        import os  # SYN_H: bump height override (diagnostics)
        return (rgb, syn_xyz(pc, level, gen, float(os.environ.get("SYN_H", 0.01))), *sample[2:])
    if modality == "rgb":
        rgb = perturb_rgb(rgb, name, level, gen)
    else:
        pc = perturb_xyz(pc, name, level, gen)
    return (rgb, pc, *sample[2:])
