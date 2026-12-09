import math
import os
import sys
import torch
from pathlib import Path
from torch import nn
import timm
from timm.models.layers import DropPath
from timm.models._helpers import load_checkpoint
from timm.models.vision_transformer import checkpoint_filter_fn as vit_checkpoint_filter_fn

def _configure_cuda_home_for_extensions():
    cuda_version = getattr(torch.version, "cuda", None)
    if not cuda_version:
        return

    candidates = [
        Path(f"/usr/local/cuda-{cuda_version}"),
        Path(f"/usr/local/cuda-{cuda_version.split('.')[0]}"),
        Path("/usr/local/cuda"),
    ]

    selected = None
    for candidate in candidates:
        if (candidate / "bin" / "nvcc").exists():
            selected = candidate.resolve()
            break
    if selected is None:
        return

    current = os.environ.get("CUDA_HOME")
    if current:
        try:
            if Path(current).resolve() == selected:
                return
        except FileNotFoundError:
            pass

    os.environ["CUDA_HOME"] = str(selected)
    cuda_bin = str(selected / "bin")
    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    filtered = []
    for part in path_parts:
        try:
            if Path(part).resolve() == (selected / "bin"):
                continue
        except FileNotFoundError:
            pass
        filtered.append(part)
    os.environ["PATH"] = os.pathsep.join([cuda_bin] + filtered)
    print(f"[ENV] Using CUDA_HOME={selected} for CUDA extensions (torch cu{cuda_version.replace('.', '')}).")


_configure_cuda_home_for_extensions()
_KNN_CUDA_IMPORT_ERROR = None
_POINTNET2_IMPORT_ERROR = None

try:
    from knn_cuda import KNN as _KNN_CUDA
    _HAS_KNN_CUDA = True
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Missing dependency 'knn_cuda'. "
        "Install the CUDA extension that matches your PyTorch/CUDA setup, "
        "then rerun the command from the same Python environment. "
        f"Current interpreter: {sys.executable}"
    ) from exc
except Exception as exc:
    _KNN_CUDA = None
    _HAS_KNN_CUDA = False
    _KNN_CUDA_IMPORT_ERROR = exc

try:
    from pointnet2_ops import pointnet2_utils as _pointnet2_utils
    _HAS_POINTNET2_OPS = True
except ModuleNotFoundError as exc:
    raise RuntimeError(
        "Missing dependency 'pointnet2_ops'. "
        "Install the CUDA extension that matches your PyTorch/CUDA setup, "
        "then rerun the command from the same Python environment. "
        f"Current interpreter: {sys.executable}"
    ) from exc
except Exception as exc:
    _pointnet2_utils = None
    _HAS_POINTNET2_OPS = False
    _POINTNET2_IMPORT_ERROR = exc

_WARNED_KNN_FALLBACK = False
_WARNED_FPS_FALLBACK = False


class _TorchKNN:
    """Fallback KNN backend when knn_cuda is unavailable."""

    def __init__(self, k, transpose_mode=True):
        self.k = k
        self.transpose_mode = transpose_mode
        if not self.transpose_mode:
            raise NotImplementedError("Torch KNN fallback only supports transpose_mode=True")

    def __call__(self, ref, query):
        dists = torch.cdist(query.float(), ref.float(), p=2)
        dists, idx = torch.topk(dists, k=self.k, dim=-1, largest=False, sorted=False)
        return dists, idx


def _fps_torch(data, number):
    """Pure PyTorch FPS fallback (slower than pointnet2_ops)."""
    batch_size, num_points, _ = data.shape
    if number > num_points:
        raise ValueError(f"FPS number ({number}) cannot exceed num_points ({num_points})")

    centroids = torch.zeros(batch_size, number, dtype=torch.long, device=data.device)
    distance = torch.full((batch_size, num_points), float("inf"), device=data.device)
    farthest = torch.randint(0, num_points, (batch_size,), device=data.device)
    batch_indices = torch.arange(batch_size, device=data.device)

    for i in range(number):
        centroids[:, i] = farthest
        centroid = data[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((data - centroid) ** 2, dim=-1)
        distance = torch.minimum(distance, dist)
        farthest = torch.argmax(distance, dim=-1)

    sampled = data[batch_indices.unsqueeze(1), centroids, :]
    return sampled.contiguous(), centroids.contiguous()


class Model(torch.nn.Module):
    def __init__(self, device, rgb_backbone_name='vit_base_patch8_224_dino', out_indices=None, checkpoint_path='',
                 pool_last=False, xyz_backbone_name='Point_MAE', group_size=128, num_group=1024,
                 rgb_pretrained=True, rgb_checkpoint_path='', rgb_img_size=None,
                 xyz_pretrained=True, xyz_checkpoint_path='checkpoints/pointmae_pretrain.pth',
                 xyz_checkpoint_path_pb='checkpoints/Point-BERT.pth',
                 dinov2_multi_layer=False, dinov2_fetch_layers=None, dinov2_layer_weights=None,
                 xyz_fetch_layers=None):
        super().__init__()
        self.device = device
        self.rgb_backbone_name = rgb_backbone_name
        self._dinov2_multi_layer = dinov2_multi_layer
        self._dinov2_fetch_idx = dinov2_fetch_layers or [8, 10, 11]
        self._dinov2_layer_weights = dinov2_layer_weights or [0.25, 0.35, 0.40]
        self._last_cls = None  # CLS token side-effect storage
        kwargs = {'features_only': True if out_indices else False}
        if out_indices:
            kwargs.update({'out_indices': out_indices})

        if rgb_img_size is not None:
            kwargs.update({'img_size': rgb_img_size})
        rgb_ckpt = rgb_checkpoint_path or checkpoint_path
        pretrained = rgb_pretrained and not rgb_ckpt
        self.rgb_backbone = timm.create_model(model_name=rgb_backbone_name, pretrained=pretrained, **kwargs)
        if rgb_ckpt:
            load_checkpoint(self.rgb_backbone, rgb_ckpt, filter_fn=vit_checkpoint_filter_fn)

        if xyz_backbone_name == 'Point_MAE':
            self.xyz_backbone = PointTransformer(group_size=group_size, num_group=num_group, xyz_fetch_layers=xyz_fetch_layers)
            if xyz_pretrained and xyz_checkpoint_path:
                if os.path.isfile(xyz_checkpoint_path):
                    self.xyz_backbone.load_model_from_ckpt(xyz_checkpoint_path)
                else:
                    print(f"[WARN] Point-MAE checkpoint not found: {xyz_checkpoint_path}. Using random init.")
        elif xyz_backbone_name == 'Point_Bert':
            self.xyz_backbone = PointTransformer(group_size=group_size, num_group=num_group, encoder_dims=256)
            if xyz_pretrained and xyz_checkpoint_path_pb:
                if os.path.isfile(xyz_checkpoint_path_pb):
                    self.xyz_backbone.load_model_from_pb_ckpt(xyz_checkpoint_path_pb)
                else:
                    print(f"[WARN] Point-BERT checkpoint not found: {xyz_checkpoint_path_pb}. Using random init.")

    def forward_rgb_features(self, x):
        if 'dinov3' in self.rgb_backbone_name:
            # DINOv3 (timm Eva: RoPE + 4 register tokens). forward_intermediates applies the shared final norm to
            # every fetched block and drops the prefix tokens, i.e. the same N_l convention as the DINOv2 path.
            self.rgb_backbone.eval()
            last = len(self.rgb_backbone.blocks) - 1
            idx = list(self._dinov2_fetch_idx) if self._dinov2_multi_layer else [last]
            weights = list(self._dinov2_layer_weights) if self._dinov2_multi_layer else [1.0]
            collected = self.rgb_backbone.forward_intermediates(
                x, indices=idx, norm=True, output_fmt='NCHW', intermediates_only=True)
            return sum(w * f for w, f in zip(weights, collected))
        if self._dinov2_multi_layer and ('dinov2' in self.rgb_backbone_name or getattr(self, 'dino_multi_layer', False)):
            self.rgb_backbone.eval()
            x = self.rgb_backbone.patch_embed(x)
            x = self.rgb_backbone._pos_embed(x)
            x = self.rgb_backbone.norm_pre(x)

            collected = []
            for i, block in enumerate(self.rgb_backbone.blocks):
                x = block(x)
                if i in self._dinov2_fetch_idx:
                    collected.append(self.rgb_backbone.norm(x))

            feat = self._aggregate_layers(collected)
            self._last_cls = feat[:, 0].detach()  # [B, 768] CLS token side-effect

            grid_size = getattr(self.rgb_backbone.patch_embed, "grid_size", None)
            if isinstance(grid_size, (tuple, list)):
                grid_h, grid_w = grid_size
            elif grid_size is not None:
                grid_h = grid_w = int(grid_size)
            else:
                grid_h = grid_w = int(math.sqrt(feat.shape[1] - 1))
            feat = feat[:, 1:].permute(0, 2, 1).view(feat.shape[0], -1, grid_h, grid_w)
        elif 'dinov2' in self.rgb_backbone_name:
            self.rgb_backbone.eval()
            x = self.rgb_backbone.forward_features(x)
            self._last_cls = x[:, 0].detach()  # [B, 768] CLS token side-effect
            grid_size = getattr(self.rgb_backbone.patch_embed, "grid_size", None)
            if isinstance(grid_size, (tuple, list)):
                grid_h, grid_w = grid_size
            elif grid_size is not None:
                grid_h = grid_w = int(grid_size)
            else:
                grid_h = grid_w = int(math.sqrt(x.shape[1] - 1))
            feat = x[:, 1:].permute(0, 2, 1).view(x.shape[0], -1, grid_h, grid_w)
        else:
            x = self.rgb_backbone.patch_embed(x)  # [B, 3, 224, 224] -> [B, 784, 768]
            x = self.rgb_backbone._pos_embed(x)
            x = self.rgb_backbone.norm_pre(x)
            x = self.rgb_backbone.blocks(x)  # Transformer blocks -> [B, 785, 768]
            x = self.rgb_backbone.norm(x)

            grid_size = getattr(self.rgb_backbone.patch_embed, "grid_size", None)
            if isinstance(grid_size, (tuple, list)):
                grid_h, grid_w = grid_size
            elif grid_size is not None:
                grid_h = grid_w = int(grid_size)
            else:
                grid_h = grid_w = int(math.sqrt(x.shape[1] - 1))
            feat = x[:, 1:].permute(0, 2, 1).view(x.shape[0], -1, grid_h, grid_w)
        if getattr(self, 'rgb_pool_to', 0):
            # pooling control: keep the input resolution but average the patch grid down (e.g. 28x28 -> 16x16)
            feat = torch.nn.functional.adaptive_avg_pool2d(feat, self.rgb_pool_to)
        return feat

    def _aggregate_layers(self, collected):
        """HDFR layer aggregation; 'wsum' is the paper's dimension-preserving weighted sum; the others are ablations."""
        mode = getattr(self, 'rgb_layer_agg', 'wsum')
        if mode == 'wsum':
            return sum(w * f for w, f in zip(self._dinov2_layer_weights, collected))
        if mode == 'mean':
            return sum(collected) / len(collected)
        if mode == 'max':
            return torch.stack(collected, 0).amax(0)
        cat = torch.cat(collected, dim=-1)
        if mode == 'concat':
            return cat
        if mode == 'concat_rp':
            if getattr(self, '_rp_matrix', None) is None or self._rp_matrix.shape[0] != cat.shape[-1]:
                g = torch.Generator().manual_seed(0)
                out_dim = collected[0].shape[-1]
                self._rp_matrix = (torch.randn(cat.shape[-1], out_dim, generator=g) / math.sqrt(out_dim))
            return cat @ self._rp_matrix.to(cat.device, cat.dtype)
        raise ValueError(f"Unknown rgb_layer_agg: {mode}")

    def forward(self, rgb=None, xyz=None, out_type='rgb+xyz'):
        if out_type == 'rgb+xyz':
            rgb_features = self.forward_rgb_features(rgb)  # [B, 768, 28, 28]
            xyz_features, center, ori_idx, center_idx = self.xyz_backbone(xyz)  # [B, 1152, 128]
            return rgb_features, xyz_features, center, ori_idx, center_idx
        elif out_type == 'rgb':
            rgb_features = self.forward_rgb_features(rgb)
            return rgb_features
        elif out_type == 'xyz':
            xyz_features, center, ori_idx, center_idx = self.xyz_backbone(xyz)
            return xyz_features, center, ori_idx, center_idx


def fps(data, number):
    global _WARNED_FPS_FALLBACK

    if _HAS_POINTNET2_OPS:
        try:
            fps_idx = _pointnet2_utils.furthest_point_sample(data, number)
            fps_data = _pointnet2_utils.gather_operation(
                data.transpose(1, 2).contiguous(), fps_idx
            ).transpose(1, 2).contiguous()
            return fps_data, fps_idx
        except Exception as exc:
            if not _WARNED_FPS_FALLBACK:
                print(f"[WARN] pointnet2_ops runtime failed, fallback to torch FPS: {exc}")
                _WARNED_FPS_FALLBACK = True
    else:
        if not _WARNED_FPS_FALLBACK:
            print(f"[WARN] pointnet2_ops not available, fallback to torch FPS: {_POINTNET2_IMPORT_ERROR}")
            _WARNED_FPS_FALLBACK = True

    return _fps_torch(data, number)


class Group(torch.nn.Module):
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        global _WARNED_KNN_FALLBACK
        if _HAS_KNN_CUDA:
            self.knn = _KNN_CUDA(k=self.group_size, transpose_mode=True)
        else:
            if not _WARNED_KNN_FALLBACK:
                print(f"[WARN] knn_cuda not available, fallback to torch KNN: {_KNN_CUDA_IMPORT_ERROR}")
                _WARNED_KNN_FALLBACK = True
            self.knn = _TorchKNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz):
        batch_size, num_points, _ = xyz.shape

        center, center_idx = fps(xyz.contiguous(), self.num_group)  # [B, G, 3]

        _, idx = self.knn(xyz, center)  # [B, G, M]
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        ori_idx = idx

        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)

        neighborhood = xyz.reshape(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.reshape(batch_size, self.num_group, self.group_size, 3).contiguous()

        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center, ori_idx, center_idx


class Mlp(torch.nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class Encoder(torch.nn.Module):
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = torch.nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)

        feature = self.first_conv(point_groups.transpose(2, 1))  # [bs*g, 256, n]
        feature_global = torch.max(feature, dim=2, keepdim=True)[0]

        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)  # [bs*g, 512, n]
        feature = self.second_conv(feature)

        feature_global = torch.max(feature, dim=2, keepdim=False)[0]
        return feature_global.reshape(bs, g, self.encoder_channel)


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., fetch_idx=None):
        super().__init__()
        self.fetch_idx = fetch_idx if fetch_idx is not None else [3, 11]

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])

    def forward(self, x, pos):
        feature_list = []
        continue_point = []
        for i, block in enumerate(self.blocks):
            x = block(x + pos)
            if i in self.fetch_idx:
                feature_list.append(x)
        return feature_list


class PointTransformer(torch.nn.Module):
    def __init__(self, group_size=128, num_group=1024, encoder_dims=384, xyz_fetch_layers=None):
        super().__init__()

        self.trans_dim = 384
        self.depth = 12
        self.drop_path_rate = 0.1
        self.num_heads = 6

        self.group_size = group_size
        self.num_group = num_group
        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)
        self.encoder_dims = encoder_dims
        if self.encoder_dims != self.trans_dim:
            self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, self.trans_dim))
            self.cls_pos = torch.nn.Parameter(torch.randn(1, 1, self.trans_dim))
            self.reduce_dim = torch.nn.Linear(self.encoder_dims, self.trans_dim)
        self.encoder = Encoder(encoder_channel=self.encoder_dims)
        # bridge encoder and transformer

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
            fetch_idx=xyz_fetch_layers if xyz_fetch_layers is not None else [3, 11]
        )

        self.norm = nn.LayerNorm(self.trans_dim)

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is None:
            return
        ckpt_path = Path(bert_ckpt_path)
        if not ckpt_path.is_file():
            print(f"[Transformer] Warning: checkpoint not found: {ckpt_path}. Skip loading.")
            return
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

        for k in list(base_ckpt.keys()):
            if k.startswith('MAE_encoder'):
                base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                del base_ckpt[k]
            elif k.startswith('base_model'):
                base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                del base_ckpt[k]

        incompatible = self.load_state_dict(base_ckpt, strict=False)

    def load_model_from_pb_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is None:
            return
        ckpt_path = Path(bert_ckpt_path)
        if not ckpt_path.is_file():
            print(f"[Transformer] Warning: checkpoint not found: {ckpt_path}. Skip loading.")
            return
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}
        for k in list(base_ckpt.keys()):
            if k.startswith('transformer_q') and not k.startswith('transformer_q.cls_head'):
                base_ckpt[k[len('transformer_q.'):]] = base_ckpt[k]
            elif k.startswith('base_model'):
                base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
            del base_ckpt[k]

        incompatible = self.load_state_dict(base_ckpt, strict=False)

        if incompatible.missing_keys:
            print('missing_keys')
            print(
                incompatible.missing_keys
            )
        if incompatible.unexpected_keys:
            print('unexpected_keys')
            print(
                incompatible.unexpected_keys

            )

        print(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}')

    def forward(self, pts):
        if self.encoder_dims != self.trans_dim:
            B, C, N = pts.shape  # 1 3 224*224-zero
            pts = pts.transpose(-1, -2)  # B N 3
            # divide the point cloud in the same form. This is important
            # nei= B G M C3 cen = B G C3 oriidx= B G M 1 center_idx B G 1
            neighborhood, center, ori_idx, center_idx = self.group_divider(pts)
            # generate mask
            # bool_masked_pos = self._mask_center(center, no_mask = False) # B G
            # encoder the input cloud blocks
            group_input_tokens = self.encoder(neighborhood)  # B G M C3 in B G N (B G encoToken)
            group_input_tokens = self.reduce_dim(group_input_tokens)  # (B G transToken)
            # prepare cls (1, 1, transToken) to (B, 1, transToken)
            cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
            cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)
            # add pos embedding from center position B G 3 to B G transToken
            pos = self.pos_embed(center)
            # final input
            x = torch.cat((cls_tokens, group_input_tokens), dim=1)  # (B G+1 transToken)
            pos = torch.cat((cls_pos, pos), dim=1)  # (B G+1 transToken)
            # transformer
            feature_list = self.blocks(x, pos)
            # pick feature without cls
            feature_list = [self.norm(x)[:, 1:].transpose(-1, -2).contiguous() for x in feature_list]
            # x = torch.cat((feature_list[0], feature_list[1], feature_list[2]), dim=1)  # 1152
            x = torch.cat((feature_list[0], feature_list[1]), dim=1)
            return x, center, ori_idx, center_idx
        else:
            B, C, N = pts.shape
            pts = pts.transpose(-1, -2)  # B N 3
            # divide the point clo  ud in the same form. This is important
            neighborhood, center, ori_idx, center_idx = self.group_divider(pts)

            group_input_tokens = self.encoder(neighborhood)  # B G N (B G Token)

            pos = self.pos_embed(center)
            # final input
            x = group_input_tokens
            # transformer
            feature_list = self.blocks(x, pos)
            feature_list = [self.norm(x).transpose(-1, -2).contiguous() for x in feature_list]
            # x=B C G, C=1152
            if getattr(self, 'layer_agg', 'concat') == 'wsum':
                # dimension-preserving weighted sum of the fetched layers, uniform unless weights are given
                weights = getattr(self, 'layer_weights', None) or [1.0 / len(feature_list)] * len(feature_list)
                x = sum(w * f for w, f in zip(weights, feature_list))
                return x, center, ori_idx, center_idx
            feature_list_num = len(feature_list)
            for i in range(feature_list_num):
                if i == 0:
                    x = feature_list[i]
                else:
                    x = torch.cat((x, feature_list[i]), dim=1)  # 1152
            return x, center, ori_idx, center_idx
