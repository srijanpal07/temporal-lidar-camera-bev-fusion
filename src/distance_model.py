import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassConditionedDistanceRegressor(nn.Module):
    """Predict object distance from 2D box geometry, class id, and camera id."""

    def __init__(
        self,
        feature_dim,
        num_classes,
        num_cameras,
        class_embed_dim=16,
        camera_embed_dim=8,
        hidden_dims=None,
        dropout=0.1,
    ):
        super().__init__()
        hidden_dims = hidden_dims or [128, 128, 64]
        self.class_embedding = nn.Embedding(num_classes, class_embed_dim)
        self.camera_embedding = nn.Embedding(num_cameras, camera_embed_dim)

        layers = []
        in_dim = feature_dim + class_embed_dim + camera_embed_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(in_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, features, class_idx, camera_idx):
        class_embed = self.class_embedding(class_idx)
        camera_embed = self.camera_embedding(camera_idx)
        x = torch.cat([features, class_embed, camera_embed], dim=-1)
        return self.mlp(x).squeeze(-1)

    def predict_distance(self, features, class_idx, camera_idx):
        log_distance = self.forward(features, class_idx, camera_idx)
        return log_distance.exp()


def log_distance_loss(pred_log_distance, target_log_distance, beta=0.1):
    return F.smooth_l1_loss(pred_log_distance, target_log_distance, beta=beta)


def distance_metrics(pred_distance, target_distance):
    error = pred_distance - target_distance
    abs_error = error.abs()
    squared_error = error.square()
    abs_rel = abs_error / target_distance.clamp(min=1e-3)
    return {
        "mae_m": float(abs_error.mean().item()),
        "rmse_m": float(squared_error.mean().sqrt().item()),
        "abs_rel": float(abs_rel.mean().item()),
        "median_ae_m": float(abs_error.median().item()),
    }
