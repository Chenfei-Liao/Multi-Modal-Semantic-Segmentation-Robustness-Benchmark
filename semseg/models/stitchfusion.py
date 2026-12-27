"""DELIVER RGBDEL inference adapted from LiBingyu01/StitchFusion f04ecb7 (Apache-2.0).
Reuses local MiT layers; only stages 3 and 4 have pairwise adapters.
"""

from itertools import combinations
import torch
from torch import nn
from torch.nn import functional as F
from .backbones.cmnext import Attention, MLP, PatchEmbed
from .heads import SegFormerHead


class Adapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.adapter_down = nn.Linear(dim, 8)
        self.adapter_mid = nn.Linear(8, 8)
        self.adapter_up = nn.Linear(8, dim)

    def forward(self, x):
        return self.adapter_up(F.gelu(self.adapter_mid(self.adapter_down(x))))


class Block(nn.Module):
    def __init__(self, dim, heads, ratio, fuse):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, dim * 4)
        self.fuse = fuse
        if fuse:
            for i, j in combinations(range(1, 5), 2):
                for part in ("att", "mlp"):
                    self.add_module(f"adap_t_{part}{i}{j}", Adapter(dim))

    def _exchange(self, xs, norm, part):
        # Upstream updates targets sequentially. Later sources see earlier updates.
        for i in range(4):
            source = norm(xs[i])
            for j in range(4):
                if i != j:
                    a, b = sorted((i + 1, j + 1))
                    adapter = getattr(self, f"adap_t_{part}{a}{b}")
                    xs[j] = xs[j] + adapter(source)

    def forward(self, xs, h, w):
        xs = [x + self.attn(self.norm1(x), h, w) for x in xs]
        if self.fuse:
            self._exchange(xs, self.norm1, "att")
        xs = [x + self.mlp(self.norm2(x), h, w) for x in xs]
        if self.fuse:
            self._exchange(xs, self.norm2, "mlp")
        return xs


class StitchBackbone(nn.Module):
    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        prev = 3
        for i, (dim, depth, heads, ratio) in enumerate(
            zip(self.channels, (3, 4, 6, 3), (1, 2, 5, 8), (8, 4, 2, 1)), 1
        ):
            params = (7, 4, 3) if i == 1 else (3, 2, 1)
            self.add_module(f"patch_embed{i}", PatchEmbed(prev, dim, *params))
            self.add_module(
                f"block{i}",
                nn.ModuleList(Block(dim, heads, ratio, i > 2) for _ in range(depth)),
            )
            self.add_module(f"norm{i}", nn.LayerNorm(dim))
            prev = dim

    def forward(self, xs):
        features = []
        for i in range(1, 5):
            embed = getattr(self, f"patch_embed{i}")
            patches = [embed(x) for x in xs]
            _, h, w = patches[0]
            xs = [p[0] for p in patches]
            for block in getattr(self, f"block{i}"):
                xs = block(xs, h, w)
            norm = getattr(self, f"norm{i}")
            xs = [norm(x).reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2) for x in xs]
            features.append(torch.stack(xs).sum(0))
        return features


class StitchFusion(nn.Module):
    def __init__(self, backbone, num_classes, modals):
        super().__init__()
        if backbone != "StitchFusion-B2" or list(modals) != [
            "img",
            "depth",
            "event",
            "lidar",
        ]:
            raise ValueError(
                "StitchFusion requires StitchFusion-B2 and img depth event lidar"
            )
        self.backbone = StitchBackbone()
        self.decode_head = SegFormerHead(self.backbone.channels, 512, num_classes)

    def forward(self, x):
        return F.interpolate(
            self.decode_head(self.backbone(x)),
            size=x[0].shape[2:],
            mode="bilinear",
            align_corners=False,
        )
