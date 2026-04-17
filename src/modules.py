"""
CropGuard-YOLO: Custom Neural Network Modules
===============================================
Implements the architectural modifications for CropGuard-YOLO:
1. CBAM (Convolutional Block Attention Module) - backbone enhancement
2. SE Block (Squeeze-and-Excitation) - SPPF enhancement
3. Efficient Multi-Head Self-Attention - head transformer fusion
4. Module wrappers for seamless integration with YOLOv8

References:
- CBAM: https://arxiv.org/abs/1807.06521
- SE-Net: https://arxiv.org/abs/1709.01507
- PVT: https://arxiv.org/abs/2102.12122
"""

import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# 1. CBAM - Convolutional Block Attention Module
# =============================================================================

class ChannelAttention(nn.Module):
    """Channel Attention sub-module of CBAM.

    Generates channel-wise attention weights using both average-pooled
    and max-pooled features passed through a shared MLP.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    """Spatial Attention sub-module of CBAM.

    Generates spatial attention weights from channel-wise statistics
    (mean and max along channel dimension).
    """

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        combined = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(combined))


class CBAM(nn.Module):
    """Convolutional Block Attention Module.

    Applies sequential channel attention and spatial attention to refine
    feature maps. Uses residual multiplication (element-wise) so gradients
    flow through both the attention branch and the identity path.

    Args:
        channels: Number of input/output channels.
        reduction: Channel reduction ratio for the channel attention MLP.
        kernel_size: Kernel size for spatial attention convolution.
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attention(x)
        x = x * self.spatial_attention(x)
        return x


# =============================================================================
# 2. SE Block - Squeeze-and-Excitation
# =============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block.

    Adaptively recalibrates channel-wise feature responses by modelling
    inter-channel dependencies through global average pooling and a
    two-layer fully-connected bottleneck.

    Args:
        channels: Number of input/output channels.
        reduction: Bottleneck reduction ratio.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.excitation(self.squeeze(x))
        return x * scale


# =============================================================================
# 3. Efficient Multi-Head Self-Attention (Transformer Fusion)
# =============================================================================

class EfficientMultiHeadAttention(nn.Module):
    """Efficient Multi-Head Self-Attention for feature maps.

    Uses spatial reduction (SR) on keys/values to reduce computational
    cost from O(N^2) to O(N * N/r^2), making self-attention tractable
    for high-resolution feature maps.

    Inspired by PVT (Pyramid Vision Transformer).

    Args:
        channels: Number of input channels.
        num_heads: Number of attention heads.
        sr_ratio: Spatial reduction ratio for K/V.
    """

    def __init__(self, channels: int, num_heads: int = 4, sr_ratio: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Conv2d(channels, channels, 1)
        self.kv = nn.Conv2d(channels, channels * 2, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

        # Spatial reduction for K, V
        if sr_ratio > 1:
            self.sr = nn.Sequential(
                nn.Conv2d(channels, channels, sr_ratio, stride=sr_ratio, groups=channels),
                nn.BatchNorm2d(channels),
            )
        else:
            self.sr = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        residual = x

        # Query from full-resolution features
        q = self.q(x).reshape(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)

        # Key, Value from spatially-reduced features
        x_sr = self.sr(x)
        _, _, Hs, Ws = x_sr.shape
        kv = self.kv(x_sr).reshape(B, 2, self.num_heads, self.head_dim, Hs * Ws)
        k = kv[:, 0].permute(0, 1, 3, 2)  # B, heads, Hs*Ws, head_dim
        v = kv[:, 1].permute(0, 1, 3, 2)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.proj(out)

        return residual + out


class TransformerFusionBlock(nn.Module):
    """Transformer Fusion Block with self-attention and FFN.

    Combines efficient multi-head self-attention with a convolutional
    feed-forward network. Includes residual connections for stable training.

    Args:
        channels: Number of input channels.
        num_heads: Number of attention heads.
        expansion: FFN hidden dimension expansion ratio.
        sr_ratio: Spatial reduction ratio for attention.
    """

    def __init__(self, channels: int, num_heads: int = 4, expansion: int = 2, sr_ratio: int = 2):
        super().__init__()
        self.attn = EfficientMultiHeadAttention(channels, num_heads, sr_ratio)
        hidden = channels * expansion
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1),
        )
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.attn(x)
        residual = x
        x = self.ffn(self.norm(x))
        return residual + x


# =============================================================================
# 4. Module Wrappers for YOLOv8 Integration
# =============================================================================

class C2fCBAM(nn.Module):
    """Wraps an existing C2f module with CBAM attention.

    Preserves the original C2f pretrained weights while adding a trainable
    attention mechanism on top. The CBAM is initialized fresh and learned
    during fine-tuning.
    """

    def __init__(self, c2f_module):
        super().__init__()
        self.c2f = c2f_module
        out_channels = c2f_module.cv2.conv.out_channels
        self.cbam = CBAM(out_channels)
        # Copy YOLOv8 routing attributes
        self.i = getattr(c2f_module, 'i', None)
        self.f = getattr(c2f_module, 'f', -1)
        self.type = type(self).__name__

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cbam(self.c2f(x))


class SPPFWithSE(nn.Module):
    """Wraps an existing SPPF module with SE channel attention.

    Adds Squeeze-and-Excitation after Spatial Pyramid Pooling for
    adaptive channel recalibration at the network bottleneck.
    """

    def __init__(self, sppf_module):
        super().__init__()
        self.sppf = sppf_module
        out_channels = sppf_module.cv2.conv.out_channels
        self.se = SEBlock(out_channels)
        # Copy YOLOv8 routing attributes
        self.i = getattr(sppf_module, 'i', None)
        self.f = getattr(sppf_module, 'f', -1)
        self.type = type(self).__name__

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.sppf(x))


class C2fTransformer(nn.Module):
    """Wraps an existing C2f module with Transformer self-attention.

    Adds efficient multi-head self-attention after C2f feature extraction,
    enabling the detection head to capture long-range spatial dependencies.
    """

    def __init__(self, c2f_module, num_heads: int = 4, sr_ratio: int = 2):
        super().__init__()
        self.c2f = c2f_module
        out_channels = c2f_module.cv2.conv.out_channels
        self.transformer = TransformerFusionBlock(
            out_channels, num_heads=num_heads, sr_ratio=sr_ratio
        )
        # Copy YOLOv8 routing attributes
        self.i = getattr(c2f_module, 'i', None)
        self.f = getattr(c2f_module, 'f', -1)
        self.type = type(self).__name__

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.c2f(x))


# =============================================================================
# 5. Architecture Modification Function
# =============================================================================

def apply_cropguard_modifications(model):
    """Apply CropGuard-YOLO modifications to a YOLOv8 model in-place.

    Modifications applied:
        1. CBAM attention on backbone C2f blocks at P3, P4, P5 scales
        2. SE block after SPPF (bottleneck channel recalibration)
        3. Transformer fusion on all detection head C2f blocks

    Args:
        model: ultralytics YOLO model object (e.g., YOLO('yolov8s.pt'))

    Returns:
        The same model object, modified in-place.
    """
    from ultralytics.nn.modules.block import C2f

    det_model = model.model   # DetectionModel
    layers = det_model.model   # nn.Sequential

    # --- Discover layer indices dynamically ---
    backbone_c2f_indices = []
    head_c2f_indices = []
    sppf_index = None

    # Backbone is typically layers 0-9, head is 10+
    backbone_end = 0
    for i, layer in enumerate(layers):
        if type(layer).__name__ == 'SPPF':
            sppf_index = i
            backbone_end = i
        if type(layer).__name__ == 'Detect':
            break

    for i, layer in enumerate(layers):
        if isinstance(layer, C2f):
            if i <= backbone_end:
                backbone_c2f_indices.append(i)
            else:
                head_c2f_indices.append(i)

    logger.info(f"Backbone C2f indices: {backbone_c2f_indices}")
    logger.info(f"Head C2f indices: {head_c2f_indices}")
    logger.info(f"SPPF index: {sppf_index}")

    # Determine target device from existing model parameters
    device = next(det_model.parameters()).device

    # 1. CBAM on backbone C2f (skip first C2f at P2, apply to P3/P4/P5)
    cbam_targets = backbone_c2f_indices[1:] if len(backbone_c2f_indices) > 1 else backbone_c2f_indices
    for idx in cbam_targets:
        original = layers[idx]
        layers[idx] = C2fCBAM(original).to(device)
        logger.info(f"  Layer {idx}: C2f -> C2fCBAM (channels={original.cv2.conv.out_channels})")

    # 2. SE block after SPPF
    if sppf_index is not None:
        original = layers[sppf_index]
        layers[sppf_index] = SPPFWithSE(original).to(device)
        logger.info(f"  Layer {sppf_index}: SPPF -> SPPFWithSE")

    # 3. Transformer fusion on head C2f blocks
    for idx in head_c2f_indices:
        original = layers[idx]
        ch = original.cv2.conv.out_channels
        # Use larger sr_ratio for larger feature maps (lower resolution needs less reduction)
        sr = 2 if ch <= 256 else 1
        layers[idx] = C2fTransformer(original, num_heads=4, sr_ratio=sr).to(device)
        logger.info(f"  Layer {idx}: C2f -> C2fTransformer (channels={ch}, sr_ratio={sr})")

    # Count new parameters
    total_params = sum(p.numel() for p in det_model.parameters())
    trainable_params = sum(p.numel() for p in det_model.parameters() if p.requires_grad)
    logger.info(f"CropGuard-YOLO: {total_params:,} total params, {trainable_params:,} trainable")

    return model
