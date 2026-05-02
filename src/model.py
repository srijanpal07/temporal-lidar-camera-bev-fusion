import torch
import torch.nn as nn


class _DSBlock(nn.Module):
    """Depthwise-separable conv block with BatchNorm and residual skip (#13, #16).

    Replaces a standard k×k Conv2d with:
      depthwise  — 3×3, groups=in_ch  (spatial mixing, one filter per channel)
      pointwise  — 1×1               (channel projection)
      BatchNorm  — after pointwise
      skip       — 1×1 conv if in_ch != out_ch, else identity

    Multiply-adds are ~8–9× fewer than an equivalent standard Conv2d(in_ch, out_ch, 3).
    bias=False on both convs because BatchNorm's learnable β makes the conv bias redundant.
    """

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch,  3, padding=1, groups=in_ch, bias=False),  # depthwise
            nn.Conv2d(in_ch, out_ch, 1,                           bias=False),  # pointwise
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (nn.Conv2d(in_ch, out_ch, 1, bias=False)
                     if in_ch != out_ch else nn.Identity())
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class BEVEncoder(nn.Module):
    """Lightweight BEV encoder: (in_ch, 500, 500) → (256,).

    Architecture (#13 revised — depthwise-separable + skip connections):
      stage1: DSBlock(in_ch→32) + MaxPool2 + Dropout2d  → (32, 250, 250)
      stage2: DSBlock(32→64)    + MaxPool2 + Dropout2d  → (64, 125, 125)
      stage3: DSBlock(64→128)   + MaxPool2 + Dropout2d  → (128,  62,  62)
      stage4: DSBlock(128→256)  + AdaptiveAvgPool(4,4)  → (256,   4,   4)
      fc:     4096 → 256
    """

    def __init__(self, dropout: float = 0.1, in_ch: int = 3):
        super().__init__()
        self.stage1 = nn.Sequential(
            _DSBlock(in_ch, 32),  nn.MaxPool2d(2), nn.Dropout2d(dropout))
        self.stage2 = nn.Sequential(
            _DSBlock(32,  64),  nn.MaxPool2d(2), nn.Dropout2d(dropout))
        self.stage3 = nn.Sequential(
            _DSBlock(64,  128), nn.MaxPool2d(2), nn.Dropout2d(dropout))
        self.stage4 = nn.Sequential(
            _DSBlock(128, 256), nn.AdaptiveAvgPool2d((4, 4)))
        self.fc = nn.Linear(256 * 4 * 4, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.fc(x.flatten(1))   # (B, 256)


class ResNet18BEVEncoder(nn.Module):
    """ResNet18 BEV encoder: (in_ch, 500, 500) → (256,).

    Uses torchvision ResNet18 (no pretrained weights — BEV is not natural images).
    Strips the original FC layer and replaces it with Linear(512, 256).
    When in_ch != 3 the stem conv is replaced to match the new channel count.
    """

    def __init__(self, in_ch: int = 3):
        super().__init__()
        import torchvision.models as tvm
        resnet = tvm.resnet18(weights=None)
        if in_ch != 3:
            resnet.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2,
                                     padding=3, bias=False)
        # Drop final FC; keep stem + 4 residual stages + avgpool → (B, 512, 1, 1)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(512, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.backbone(x).flatten(1))   # (B, 256)


class CropEncoder(nn.Module):
    """Lightweight crop encoder: (in_ch, 64, 64) → (128,).

    Architecture (#14 revised — original lightweight CNN + BN + Dropout):
      Conv(in_ch→32) + BN + ReLU + MaxPool2 + Dropout2d  → (32, 32, 32)
      Conv(32→64)    + BN + ReLU + MaxPool2 + Dropout2d  → (64, 16, 16)
      Conv(64→128)   + BN + ReLU + AdaptiveAvgPool(2,2)  → (128, 2,  2)
      fc: 512 → 128
    """

    def __init__(self, dropout: float = 0.1, in_ch: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32,  3, padding=1, bias=False),
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.MaxPool2d(2),     nn.Dropout2d(dropout),          # → 32×32

            nn.Conv2d(32, 64,  3, padding=1, bias=False),
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.MaxPool2d(2),     nn.Dropout2d(dropout),          # → 16×16

            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),                         # → 2×2
        )
        self.fc = nn.Linear(128 * 2 * 2, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).flatten(1))   # (B, 128)


class EfficientNetCropEncoder(nn.Module):
    """EfficientNet-B0 crop encoder: (in_ch, 64, 64) → (128,).

    Uses ImageNet-pretrained EfficientNet-B0. When in_ch != 3 the first conv
    is replaced (randomly initialised) to match the new channel count.
    Final classifier replaced with Linear(1280, 128).
    """

    def __init__(self, in_ch: int = 3):
        super().__init__()
        import torchvision.models as tvm
        eff = tvm.efficientnet_b0(weights='IMAGENET1K_V1')
        if in_ch != 3:
            old = eff.features[0][0]
            eff.features[0][0] = nn.Conv2d(
                in_ch, old.out_channels,
                kernel_size=old.kernel_size, stride=old.stride,
                padding=old.padding, bias=False,
            )
        self.features = eff.features   # outputs (B, 1280, H', W')
        self.avgpool  = eff.avgpool    # AdaptiveAvgPool2d((1, 1))
        self.fc       = nn.Linear(1280, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.avgpool(self.features(x)).flatten(1)   # (B, 1280)
        return self.fc(feat)   # (B, 128)


class TemporalVelocityPredictor(nn.Module):
    """Predicts vehicle velocity [vx, vy] from a temporal window of T BEV frames, crops, and box parameters.

    Per-frame features from a BEV encoder (→256), crop encoder (→128), and box MLP (→32) are
    concatenated into a (T, 416) sequence and processed by a GRU whose final hidden state is
    decoded to [vx, vy].

    Encoder variants:
      bev_encoder:  'lightweight' (DSBlock CNN, ~fast)  |  'resnet18' (torchvision ResNet18)
      crop_encoder: 'lightweight' (3-layer CNN, ~fast)  |  'efficientnet' (EfficientNet-B0, pretrained)

    Outputs are in normalized label space — denormalize with label_mean/label_std from the checkpoint.
    """

    def __init__(self, T: int = 3, box_dim: int = 7,
                 hidden_size: int = 256, dropout: float = 0.1,
                 bev_encoder: str = 'lightweight',
                 crop_encoder: str = 'lightweight',
                 bev_channels: int = 3,
                 crop_channels: int = 3):
        super().__init__()
        self.T             = T
        self.bev_channels  = bev_channels
        self.crop_channels = crop_channels

        if bev_encoder == 'resnet18':
            self.bev_encoder = ResNet18BEVEncoder(in_ch=bev_channels)
        else:
            self.bev_encoder = BEVEncoder(dropout=dropout, in_ch=bev_channels)

        if crop_encoder == 'efficientnet':
            self.crop_encoder = EfficientNetCropEncoder(in_ch=crop_channels)
        else:
            self.crop_encoder = CropEncoder(dropout=dropout, in_ch=crop_channels)

        self.box_proj = nn.Linear(box_dim, 32)

        # GRU input = 256 (bev) + 128 (crop) + 32 (box) = 416 per timestep
        self.gru = nn.GRU(
            input_size=416,
            hidden_size=hidden_size,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2),   # [vx, vy]
        )

    def forward(self, bev_stack: torch.Tensor,
                crop_stack: torch.Tensor,
                box_params: torch.Tensor) -> torch.Tensor:
        """
        bev_stack:  (B, T*bev_channels, 500, 500)
        crop_stack: (B, T*crop_channels, 64, 64)
        box_params: (B, T, box_dim)
        """
        B = bev_stack.shape[0]

        # Merge the T timesteps into the batch dim so both encoders run once
        # instead of T separate forward passes through the Python loop.
        bev_feats  = self.bev_encoder(
            bev_stack.view(B * self.T, self.bev_channels,
                           bev_stack.shape[2], bev_stack.shape[3])
        ).view(B, self.T, -1)                                        # (B, T, 256)

        crop_feats = self.crop_encoder(
            crop_stack.view(B * self.T, self.crop_channels, 64, 64)
        ).view(B, self.T, -1)                                        # (B, T, 128)
        box_feats  = self.box_proj(box_params)                       # (B, T, 32)

        combined = torch.cat([bev_feats, crop_feats, box_feats], dim=-1)  # (B, T, 416)

        _, hidden = self.gru(combined)   # (1, B, hidden_size)
        return self.head(hidden.squeeze(0))   # (B, 2)
