import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        identity = self.skip(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class UpsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            ResidualBlock(out_channels, out_channels),
        )

    def forward(self, x):
        return self.block(x)


class FrameEncoder(nn.Module):
    def __init__(self, in_channels, base_channels):
        super().__init__()
        level1_channels = base_channels * 2
        level2_channels = base_channels * 4
        level3_channels = base_channels * 8
        level4_channels = base_channels * 8
        self.out_channels = (level1_channels, level2_channels, level3_channels, level4_channels)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(base_channels, level1_channels, stride=2)
        self.layer2 = ResidualBlock(level1_channels, level2_channels, stride=2)
        self.layer3 = ResidualBlock(level2_channels, level3_channels, stride=2)
        self.layer4 = ResidualBlock(level3_channels, level4_channels, stride=2)

    def forward(self, frame):
        x = self.stem(frame)
        level1 = self.layer1(x)
        level2 = self.layer2(level1)
        level3 = self.layer3(level2)
        level4 = self.layer4(level3)
        return level1, level2, level3, level4


class TemporalFusionBlock(nn.Module):
    def __init__(self, channels, num_frames):
        super().__init__()
        self.num_frames = num_frames
        self.frame_embed = nn.Parameter(torch.zeros(num_frames, channels))
        self.query_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.key_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.value_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.out_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        nn.init.normal_(self.frame_embed, std=0.02)

    def forward(self, x):
        # x: (B, T, C, H, W)
        b, t, c, h, w = x.shape
        embed = self.frame_embed.view(1, t, c, 1, 1)
        x = x + embed

        center_idx = t // 2
        query = self.query_proj(x[:, center_idx])
        keys = self.key_proj(x.view(b * t, c, h, w)).view(b, t, c, h, w)
        values = self.value_proj(x.view(b * t, c, h, w)).view(b, t, c, h, w)

        scores = (query.unsqueeze(1) * keys).sum(dim=2, keepdim=True) / (c ** 0.5)
        weights = torch.softmax(scores, dim=1)
        fused = (weights * values).sum(dim=1)
        fused = self.out_proj(fused)
        return self.norm(fused + x[:, center_idx])


class CameraBoxDetector(nn.Module):
    """Center-based image-only detector with temporal fusion and FPN skips."""

    def __init__(self, in_channels=9, base_channels=32, num_frames=3):
        super().__init__()
        if in_channels % 3 != 0:
            raise ValueError("in_channels must be divisible by 3 for RGB frame clips.")
        self.num_frames = num_frames
        self.channels_per_frame = in_channels // num_frames
        expected_channels = self.channels_per_frame * num_frames
        if in_channels != expected_channels:
            raise ValueError("in_channels must equal channels_per_frame * num_frames.")

        if base_channels < 8:
            raise ValueError("base_channels should be at least 8.")

        self.encoder = FrameEncoder(self.channels_per_frame, base_channels)
        level1_channels, level2_channels, level3_channels, level4_channels = self.encoder.out_channels

        self.temporal1 = TemporalFusionBlock(level1_channels, num_frames)
        self.temporal2 = TemporalFusionBlock(level2_channels, num_frames)
        self.temporal3 = TemporalFusionBlock(level3_channels, num_frames)
        self.temporal4 = TemporalFusionBlock(level4_channels, num_frames)

        self.reduce4 = ResidualBlock(level4_channels, level4_channels)
        self.up4 = UpsampleBlock(level4_channels, level3_channels)
        self.lat3 = nn.Conv2d(level3_channels, level3_channels, 1, bias=False)
        self.refine3 = ResidualBlock(level3_channels, level3_channels)

        self.up3 = UpsampleBlock(level3_channels, level2_channels)
        self.lat2 = nn.Conv2d(level2_channels, level2_channels, 1, bias=False)
        self.refine2 = ResidualBlock(level2_channels, level2_channels)

        self.up2 = UpsampleBlock(level2_channels, level1_channels)
        self.lat1 = nn.Conv2d(level1_channels, level1_channels, 1, bias=False)
        self.refine1 = ResidualBlock(level1_channels, level1_channels)

        self.head = nn.Sequential(
            ResidualBlock(level1_channels, level1_channels),
            nn.Conv2d(level1_channels, level1_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.heatmap_head = nn.Conv2d(level1_channels, 1, 1)
        self.size_head = nn.Conv2d(level1_channels, 2, 1)
        self.offset_head = nn.Conv2d(level1_channels, 2, 1)
        self.distance_head = nn.Conv2d(level1_channels, 1, 1)

        self.heatmap_head.bias.data.fill_(-4.0)
        self.size_head.bias.data.fill_(2.0)
        self.distance_head.bias.data.fill_(math.log(30.0))

    def forward(self, image):
        b, channels, h, w = image.shape
        expected_channels = self.num_frames * self.channels_per_frame
        if channels != expected_channels:
            raise ValueError(f"Expected {expected_channels} input channels, got {channels}.")

        frames = image.view(b, self.num_frames, self.channels_per_frame, h, w)

        levels = [[], [], [], []]
        for frame_idx in range(self.num_frames):
            encoded = self.encoder(frames[:, frame_idx])
            for level_idx, feature in enumerate(encoded):
                levels[level_idx].append(feature)

        level1 = self.temporal1(torch.stack(levels[0], dim=1))
        level2 = self.temporal2(torch.stack(levels[1], dim=1))
        level3 = self.temporal3(torch.stack(levels[2], dim=1))
        level4 = self.temporal4(torch.stack(levels[3], dim=1))

        x = self.reduce4(level4)
        x = self.refine3(_resize_like(self.up4(x), level3) + self.lat3(level3))
        x = self.refine2(_resize_like(self.up3(x), level2) + self.lat2(level2))
        x = self.refine1(_resize_like(self.up2(x), level1) + self.lat1(level1))

        x = self.head(x)
        return {
            "heatmap": self.heatmap_head(x),
            "size": self.size_head(x),
            "offset": self.offset_head(x),
            "distance": self.distance_head(x),
        }


def _resize_like(x, reference):
    if x.shape[-2:] == reference.shape[-2:]:
        return x
    return F.interpolate(x, size=reference.shape[-2:], mode="bilinear", align_corners=False)


def gather_feat(feat, ind):
    dim = feat.size(2)
    ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
    feat = feat.gather(1, ind)
    return feat


def transpose_and_gather_feat(feat, ind):
    feat = feat.permute(0, 2, 3, 1).contiguous()
    feat = feat.view(feat.size(0), -1, feat.size(3))
    feat = gather_feat(feat, ind)
    return feat


def focal_loss(pred, gt, empty_normalizer=256.0):
    pred = pred.sigmoid().clamp(min=1e-4, max=1 - 1e-4)
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()
    neg_weights = torch.pow(1 - gt, 4)

    pos_loss = -torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = -torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

    num_pos = pos_inds.sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        return neg_loss / max(float(empty_normalizer), 1.0)
    return (pos_loss + neg_loss) / num_pos


def masked_l1(pred, target, mask, loss_type="smooth_l1", beta=1.0):
    mask = mask.unsqueeze(2).float()
    if loss_type == "l1":
        loss = F.l1_loss(pred * mask, target * mask, reduction="sum")
    elif loss_type == "smooth_l1":
        loss = F.smooth_l1_loss(pred, target, reduction="none", beta=beta)
        loss = (loss * mask).sum()
    else:
        raise ValueError(f"Unsupported regression loss {loss_type!r}.")
    denom = mask.sum().clamp(min=1.0)
    return loss / denom


def detection_loss(
    pred,
    target,
    heatmap_weight=1.0,
    size_weight=0.25,
    offset_weight=1.0,
    distance_weight=0.3,
    regression_loss="smooth_l1",
    smooth_l1_beta=1.0,
    empty_heatmap_normalizer=256.0,
):
    hm_loss = focal_loss(pred["heatmap"], target["heatmap"], empty_normalizer=empty_heatmap_normalizer)
    ind = target["indices"]
    mask = target["mask"]

    size_pred = transpose_and_gather_feat(pred["size"], ind)
    offset_pred = transpose_and_gather_feat(pred["offset"], ind)
    distance_pred = transpose_and_gather_feat(pred["distance"], ind)

    size_loss = masked_l1(size_pred, target["size"], mask, loss_type=regression_loss, beta=smooth_l1_beta)
    offset_loss = masked_l1(offset_pred, target["offset"], mask, loss_type=regression_loss, beta=smooth_l1_beta)
    distance_loss = masked_l1(distance_pred, target["distance"], mask, loss_type=regression_loss, beta=smooth_l1_beta)

    total = (
        heatmap_weight * hm_loss
        + size_weight * size_loss
        + offset_weight * offset_loss
        + distance_weight * distance_loss
    )
    return total, {
        "total": float(total.item()),
        "heatmap": float(hm_loss.item()),
        "size": float(size_loss.item()),
        "offset": float(offset_loss.item()),
        "distance": float(distance_loss.item()),
    }


def decode_detections(
    pred,
    image_size=(640, 360),
    output_stride=4,
    conf_thresh=0.3,
    top_k=100,
    iou_nms_thresh=0.5,
):
    heat = pred["heatmap"].sigmoid()
    heat = _pool_nms(heat)
    top_k = min(top_k, heat.shape[-1] * heat.shape[-2])
    scores, inds, clses, ys, xs = _topk(heat, K=top_k)

    size = transpose_and_gather_feat(pred["size"], inds)
    offset = transpose_and_gather_feat(pred["offset"], inds)
    distance = transpose_and_gather_feat(pred["distance"], inds)

    xs = xs.view(1, top_k, 1) + offset[:, :, 0:1]
    ys = ys.view(1, top_k, 1) + offset[:, :, 1:2]
    max_log_size = math.log(max(image_size) / output_stride * 2.0)
    box_w = torch.exp(size[:, :, 0:1].clamp(min=-5.0, max=max_log_size))
    box_h = torch.exp(size[:, :, 1:2].clamp(min=-5.0, max=max_log_size))
    half_w = box_w / 2.0
    half_h = box_h / 2.0

    image_w, image_h = image_size
    x1 = (xs - half_w) * output_stride
    y1 = (ys - half_h) * output_stride
    x2 = (xs + half_w) * output_stride
    y2 = (ys + half_h) * output_stride

    detections = []
    for i in range(top_k):
        score = float(scores[0, i].item())
        if score < conf_thresh:
            continue
        box = {
            "score": score,
            "x1": float(x1[0, i, 0].clamp(0, image_w - 1).item()),
            "y1": float(y1[0, i, 0].clamp(0, image_h - 1).item()),
            "x2": float(x2[0, i, 0].clamp(0, image_w - 1).item()),
            "y2": float(y2[0, i, 0].clamp(0, image_h - 1).item()),
            "distance": float(torch.exp(distance[0, i, 0].clamp(min=math.log(1.0), max=math.log(120.0))).item()),
        }
        if box["x2"] <= box["x1"] or box["y2"] <= box["y1"]:
            continue
        detections.append(box)
    return _nms(detections, iou_thresh=iou_nms_thresh)


def bbox_iou(box_a, box_b):
    x1 = max(box_a["x1"], box_b["x1"])
    y1 = max(box_a["y1"], box_b["y1"])
    x2 = min(box_a["x2"], box_b["x2"])
    y2 = min(box_a["y2"], box_b["y2"])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, box_a["x2"] - box_a["x1"]) * max(0.0, box_a["y2"] - box_a["y1"])
    area_b = max(0.0, box_b["x2"] - box_b["x1"]) * max(0.0, box_b["y2"] - box_b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_center_error(box_a, box_b):
    ax = 0.5 * (box_a["x1"] + box_a["x2"])
    ay = 0.5 * (box_a["y1"] + box_a["y2"])
    bx = 0.5 * (box_b["x1"] + box_b["x2"])
    by = 0.5 * (box_b["y1"] + box_b["y2"])
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _pool_nms(heat, kernel=3):
    pad = (kernel - 1) // 2
    hmax = F.max_pool2d(heat, (kernel, kernel), stride=1, padding=pad)
    keep = (hmax == heat).float()
    return heat * keep


def _topk(scores, K=100):
    batch, cat, height, width = scores.size()
    topk_scores, topk_inds = torch.topk(scores.view(batch, cat, -1), K)
    topk_inds = topk_inds % (height * width)
    topk_ys = (topk_inds // width).int().float()
    topk_xs = (topk_inds % width).int().float()

    topk_score, topk_ind = torch.topk(topk_scores.view(batch, -1), K)
    topk_clses = (topk_ind // K).int()
    topk_inds = gather_feat(topk_inds.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_ys = gather_feat(topk_ys.view(batch, -1, 1), topk_ind).view(batch, K)
    topk_xs = gather_feat(topk_xs.view(batch, -1, 1), topk_ind).view(batch, K)
    return topk_score, topk_inds, topk_clses, topk_ys, topk_xs


def _nms(detections, iou_thresh):
    kept = []
    for det in sorted(detections, key=lambda item: item["score"], reverse=True):
        if any(bbox_iou(det, kept_det) >= iou_thresh for kept_det in kept):
            continue
        kept.append(det)
    return kept
