"""Compact EEG-oriented ViT with learned spatial-power patch tokenization.

This is a study-developed hybrid, not the published EEG-Conformer model.
Temporal filtering, learned spatial projections and local log-power precede
a temporal patch Transformer. No target-specific statistics are fitted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class NeuroViTConfig:
    patch_size: int = 16
    embedding_dim: int = 64
    temporal_depth: int = 2
    attention_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1
    stem_kernel_size: int = 63
    stem_filters: int = 8
    spatial_filters_per_band: int = 2
    power_floor: float = 1e-6
    independent_encoder_layers: bool = True
    max_channels: int = 128
    max_temporal_patches: int = 64
    num_classes: int = 2

    def validate(self) -> None:
        integer_fields = (
            self.patch_size, self.embedding_dim, self.temporal_depth,
            self.attention_heads, self.stem_filters, self.spatial_filters_per_band,
            self.max_channels, self.max_temporal_patches, self.stem_kernel_size, self.num_classes,
        )
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in integer_fields):
            raise ValueError("Patch, width, depth, attention_heads, filters and token capacities must be positive integers")
        if self.stem_kernel_size < 3 or self.stem_kernel_size % 2 == 0:
            raise ValueError("EEG temporal filtering requires an odd kernel >= 3")
        if self.embedding_dim % self.attention_heads:
            raise ValueError("embedding_dim must be divisible by attention_heads")
        if not math.isfinite(self.mlp_ratio) or int(self.embedding_dim * self.mlp_ratio) < 1:
            raise ValueError("mlp_ratio must define a positive feedforward width")
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be finite and in [0, 1)")
        if not math.isfinite(self.power_floor) or self.power_floor <= 0:
            raise ValueError("power_floor must be positive and finite")
        if self.num_classes != 2:
            raise ValueError("This implementation is configured for binary EEG decoding")
        if not isinstance(self.independent_encoder_layers, bool):
            raise ValueError("independent_encoder_layers must be boolean")

    def validate_input_shape(self, channels: int, samples: int) -> int:
        if channels < 1 or channels > self.max_channels:
            raise ValueError(
                f"Input has {channels} channels; channel-token capacity is 1..{self.max_channels}"
            )
        if samples < 1 or samples % self.patch_size:
            raise ValueError(
                f"Input length {samples} must be positive and divisible by patch_size "
                f"({self.patch_size}); implicit input-window padding is disabled"
            )
        patches = samples // self.patch_size
        if patches > self.max_temporal_patches:
            raise ValueError("Input exceeds the configured temporal patch capacity")
        return patches


def _encoder(config: NeuroViTConfig, depth: int) -> nn.TransformerEncoder:
    kwargs = dict(
        d_model=config.embedding_dim, nhead=config.attention_heads,
        dim_feedforward=int(config.embedding_dim * config.mlp_ratio),
        dropout=config.dropout, activation="gelu", batch_first=True, norm_first=True,
    )
    layer = nn.TransformerEncoderLayer(**kwargs)
    try:
        encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
    except TypeError:
        encoder = nn.TransformerEncoder(layer, num_layers=depth)
    if config.independent_encoder_layers:
        for index in range(1, depth):
            encoder.layers[index] = nn.TransformerEncoderLayer(**kwargs)
    return encoder


class NeuroViT(nn.Module):
    """Learned temporal/spatial filters -> log-power patches -> temporal ViT.

    Spatial weights use the dataset's preserved electrode order, not physical
    scalp coordinates. Models are fitted separately for each dataset. The
    declared channel/position capacities are sliced to the actual input shape.
    BatchNorm is fitted by source-training batches and frozen during evaluation.
    Local learned-filter power is not predefined mu/beta power and does not
    guarantee phase invariance for finite event windows.
    """

    def __init__(self, config: NeuroViTConfig):
        super().__init__()
        config.validate()
        self.config = config
        components = config.stem_filters * config.spatial_filters_per_band
        self.temporal_filter = nn.Conv2d(
            1, config.stem_filters, (1, config.stem_kernel_size),
            padding=(0, config.stem_kernel_size // 2), bias=False,
        )
        self.spatial_weight = nn.Parameter(torch.empty(
            config.stem_filters, config.spatial_filters_per_band, config.max_channels
        ))
        nn.init.normal_(self.spatial_weight, std=config.max_channels ** -0.5)
        self.component_norm = nn.BatchNorm1d(components, eps=1e-5, momentum=0.1)
        self.patch_projection = nn.Linear(components, config.embedding_dim)
        self.position = nn.Parameter(torch.empty(
            1, config.max_temporal_patches, config.embedding_dim
        ))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.temporal_encoder = _encoder(config, config.temporal_depth)
        self.output_norm = nn.LayerNorm(config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

    def _power_patches(self, spatial: torch.Tensor) -> torch.Tensor:
        # FP32 square/pooling/log prevent FP16 overflow. No data-dependent
        # statistics are estimated here. Every retained sample belongs to a
        # complete patch; only the temporal convolution uses internal padding.
        power = F.avg_pool1d(
            spatial.float().square(), self.config.patch_size,
            stride=self.config.patch_size,
        )
        return torch.log(power.clamp_min(self.config.power_floor)).transpose(1, 2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("NeuroViT expects [batch, channels, time] input")
        self.config.validate_input_shape(x.shape[1], x.shape[2])
        filtered = self.temporal_filter(x.unsqueeze(1))
        spatial = torch.einsum(
            "bfct,fdc->bfdt", filtered, self.spatial_weight[:, :, :x.shape[1]]
        ).flatten(1, 2)
        spatial = self.component_norm(spatial)
        tokens = self.patch_projection(self._power_patches(spatial))
        tokens = self.dropout(tokens + self.position[:, :tokens.shape[1]])
        return self.output_norm(self.temporal_encoder(tokens).mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(self.forward_features(x)))

    def export_config(self) -> dict:
        return asdict(self.config)
