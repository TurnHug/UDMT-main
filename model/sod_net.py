import math
import re

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class PVTEncoder(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.backbone = timm.create_model(
            "pvt_v2_b2", features_only=True, pretrained=False, out_indices=(0, 1, 2, 3)
        )
        if weights:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = state.get("state_dict", state.get("model", state))
            # timm features_only flattens the four encoder stages.
            state = {
                re.sub(r"^stages\.(\d+)\.", r"stages_\1.", k.removeprefix("module.")): v
                for k, v in state.items() if not k.removeprefix("module.").startswith("head.")
            }
            self.backbone.load_state_dict(state, strict=True)
        self.out_channels = self.backbone.feature_info.channels()

    def forward(self, x):
        return self.backbone(x)


class FPNDecoder(nn.Module):
    def __init__(self, in_channels, decoder_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(ch, decoder_channels, kernel_size=1, bias=False) for ch in in_channels])
        self.output_convs = nn.ModuleList(
            [ConvBNReLU(decoder_channels, decoder_channels, kernel_size=3, padding=1) for _ in in_channels])
        self.fuse = nn.Sequential(
            ConvBNReLU(decoder_channels * 4, decoder_channels, kernel_size=3, padding=1),
            ConvBNReLU(decoder_channels, decoder_channels // 2, kernel_size=3, padding=1),
            nn.Dropout2d(p=0.1),
        )
        self.head = nn.Conv2d(decoder_channels // 2, 2, kernel_size=1)
        mid = decoder_channels // 2
        self.evidence_head = nn.Sequential(
            nn.Conv2d(mid, mid // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid // 2, 1, kernel_size=1),
        )
        nn.init.zeros_(self.evidence_head[-1].weight)
        nn.init.constant_(self.evidence_head[-1].bias, math.log(math.e ** 2 - 1.0))

    def forward(self, features, output_size):
        c2, c3, c4, c5 = features
        p5 = self.lateral_convs[3](c5)
        p4 = self.lateral_convs[2](c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lateral_convs[1](c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lateral_convs[0](c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)

        p2 = self.output_convs[0](p2)
        p3 = self.output_convs[1](p3)
        p4 = self.output_convs[2](p4)
        p5 = self.output_convs[3](p5)

        fused = torch.cat(
            [
                p2,
                F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(p4, size=p2.shape[-2:], mode="bilinear", align_corners=False),
                F.interpolate(p5, size=p2.shape[-2:], mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        fused = self.fuse(fused)
        logits = self.head(fused)
        logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)

        # Deterministic 2-class softmax foreground logit / probability
        binary_logits = logits[:, 0:1, :, :] - logits[:, 1:2, :, :]
        binary_probs = torch.sigmoid(binary_logits)

        z_nu = F.interpolate(
            self.evidence_head(fused.detach()), size=output_size,
            mode="bilinear", align_corners=False,
        ).float()
        nu = F.softplus(z_nu)
        return {
            "logits": binary_logits, "probs": binary_probs,
            "nu": nu, "uncertainty": 1.0 / (1.0 + nu),
        }


class UDMT(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.encoder = PVTEncoder(weights)
        self.decoder = FPNDecoder(self.encoder.out_channels)

    def forward(self, x):
        return self.decoder(self.encoder(x), x.shape[-2:])
