import torch
import torch.nn as nn


class BEVEncoder(nn.Module):
    """CNN that encodes one full-scene BEV frame (3, 500, 500) into a (256,) global context vector."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.ReLU(),
            nn.MaxPool2d(2),                  # 250x250
            nn.Conv2d(32, 64, 3, padding=1),  nn.ReLU(),
            nn.MaxPool2d(2),                  # 125x125
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),                  # 62x62
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))      # → 256*4*4 = 4096
        )
        self.fc = nn.Linear(256 * 4 * 4, 256)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))  # (B, 256)


class CropEncoder(nn.Module):
    """Lightweight CNN that encodes one vehicle-centred crop (3, 64, 64) into a (128,) local feature vector."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.ReLU(),
            nn.MaxPool2d(2),                  # 32x32
            nn.Conv2d(32, 64, 3, padding=1),  nn.ReLU(),
            nn.MaxPool2d(2),                  # 16x16
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2))      # → 128*2*2 = 512
        )
        self.fc = nn.Linear(128 * 2 * 2, 128)

    def forward(self, x):
        return self.fc(self.net(x).flatten(1))  # (B, 128)


class TemporalVelocityPredictor(nn.Module):
    """Predicts vehicle velocity [vx, vy] from a temporal window of T BEV frames, crops, and box parameters.

    Per-frame features from BEVEncoder (256), CropEncoder (128), and a box MLP (32) are concatenated
    into a (T, 416) sequence and processed by a GRU whose final hidden state is decoded to [vx, vy].
    Outputs are in normalized label space — denormalize with label_mean/label_std from the checkpoint.
    """

    def __init__(self, T=3, box_dim=7, hidden_size=256):
        super().__init__()
        self.T            = T
        self.bev_encoder  = BEVEncoder()   # full scene → (256,)
        self.crop_encoder = CropEncoder()  # local crop → (128,)
        self.box_proj     = nn.Linear(box_dim, 32)

        # GRU input = 256 + 128 + 32 = 416 per timestep
        self.gru = nn.GRU(
            input_size=416,
            hidden_size=hidden_size,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # [vx, vy]
        )

    def forward(self, bev_stack, crop_stack, box_params):
        """
        bev_stack:  (B, T*3, 500, 500)
        crop_stack: (B, T*3, 64, 64)
        box_params: (B, T, 7)
        """
        B = bev_stack.shape[0]

        # Encode each frame separately
        bev_frames  = bev_stack.view(B, self.T, 3, 
                                     bev_stack.shape[2], bev_stack.shape[3])
        crop_frames = crop_stack.view(B, self.T, 3, 64, 64)

        bev_feats  = torch.stack([self.bev_encoder(bev_frames[:, t])
                                  for t in range(self.T)], dim=1)  # (B, T, 256)
        crop_feats = torch.stack([self.crop_encoder(crop_frames[:, t])
                                  for t in range(self.T)], dim=1)  # (B, T, 128)
        box_feats  = self.box_proj(box_params)                      # (B, T, 32)

        # Concatenate all features per timestep → (B, T, 416)
        combined = torch.cat([bev_feats, crop_feats, box_feats], dim=-1)

        # GRU → last hidden state
        _, hidden = self.gru(combined)   # (1, B, 256)
        hidden    = hidden.squeeze(0)    # (B, 256)

        return self.head(hidden)         # (B, 2)