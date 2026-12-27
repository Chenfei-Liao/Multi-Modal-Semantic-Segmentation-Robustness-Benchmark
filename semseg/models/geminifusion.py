"""DELIVER B2 inference adapter for JiaDingCN/GeminiFusion (5a3a723)."""

import torch
from torch import nn
from torch.nn import functional as F
from .backbones.geminifusion_backbone import GeminiFusionBackbone
from .heads import SegFormerHead


class GeminiFusion(nn.Module):
    def __init__(self, backbone, num_classes, modals):
        super().__init__()
        if backbone != "GeminiFusionBackbone-B2" or list(modals) != [
            "img",
            "depth",
            "event",
            "lidar",
        ]:
            raise ValueError(
                "GeminiFusion requires GeminiFusionBackbone-B2 and img depth event lidar"
            )
        self.backbone = GeminiFusionBackbone(
            "B2", modals, drop_path_rate=0.0, num_modal=len(modals)
        )
        self.decode_head = SegFormerHead(self.backbone.embed_dims, 512, num_classes)
        self.alpha = nn.Parameter(torch.ones(2))

    def forward(self, x):
        features = self.backbone(x)
        logits = [
            F.interpolate(
                self.decode_head(branch),
                size=x[0].shape[2:],
                mode="bilinear",
                align_corners=False,
            )
            for branch in features
        ]
        weights = self.alpha.softmax(0)
        return weights[0] * logits[0] + weights[1] * logits[1]
