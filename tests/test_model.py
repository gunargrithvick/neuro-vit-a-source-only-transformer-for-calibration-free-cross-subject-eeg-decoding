from dataclasses import asdict

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neurovit.model import NeuroViT, NeuroViTConfig, _encoder

# Immutable reference from the completed source-only T4 experiment. This is
# a test fixture, never imported by training or inference.
SOURCE_TESTED_REFERENCE = '''
class SpatialPowerCandidate(nn.Module):
    def __init__(self, config):
        super().__init__()
        config.validate()
        self.config = config
        filters, depth_multiplier = config.stem_filters, 2
        components = filters * depth_multiplier
        self.temporal_filter = nn.Conv2d(1, filters, (1, config.stem_kernel_size),
                                         padding=(0, config.stem_kernel_size//2), bias=False)
        self.spatial_weight = nn.Parameter(torch.empty(filters, depth_multiplier, config.max_channels))
        nn.init.normal_(self.spatial_weight, std=config.max_channels**-0.5)
        self.component_norm = nn.BatchNorm1d(components)
        self.patch_projection = nn.Linear(components, config.embedding_dim)
        self.position = nn.Parameter(torch.empty(1, config.max_temporal_patches, config.embedding_dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.temporal_encoder = _encoder(config, config.temporal_depth)
        self.output_norm = nn.LayerNorm(config.embedding_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.embedding_dim, config.num_classes)

    def forward_features(self, x):
        if x.ndim != 3:
            raise ValueError('Expected [batch, channels, samples]')
        self.config.validate_input_shape(x.shape[1], x.shape[2])
        filtered = self.temporal_filter(x.unsqueeze(1))
        spatial = torch.einsum('bfct,fdc->bfdt', filtered,
                               self.spatial_weight[:, :, :x.shape[1]]).flatten(1, 2)
        spatial = self.component_norm(spatial)
        power = F.avg_pool1d(spatial.float().square(), self.config.patch_size,
                             stride=self.config.patch_size)
        tokens = self.patch_projection(torch.log(power.clamp_min(1e-6)).transpose(1, 2))
        tokens = self.dropout(tokens + self.position[:, :tokens.shape[1]])
        return self.output_norm(self.temporal_encoder(tokens).mean(dim=1))

    def forward(self, x):
        return self.classifier(self.dropout(self.forward_features(x)))

    def export_config(self):
        return dict(asdict(self.config), diagnostic_candidate='spatial_power')'''


def _small_model():
    return NeuroViT(NeuroViTConfig(
        patch_size=8, embedding_dim=16, temporal_depth=1, attention_heads=4,
        max_channels=8, max_temporal_patches=8, stem_kernel_size=7, stem_filters=4,
    ))


def test_neurovit_forward_shape_and_finite_values():
    logits = _small_model().eval()(torch.randn(3, 4, 32))
    assert logits.shape == (3, 2)
    assert torch.isfinite(logits).all()


def test_neurovit_rejects_nondivisible_trial_length():
    with pytest.raises(ValueError, match="divisible"):
        _small_model()(torch.randn(2, 4, 30))


def test_neurovit_rejects_excess_channel_count():
    with pytest.raises(ValueError, match="channel-token capacity"):
        _small_model()(torch.randn(2, 9, 32))


def test_input_shape_validation_accepts_both_frozen_epoch_lengths():
    config = NeuroViTConfig(max_channels=64)
    assert config.validate_input_shape(64, 384) == 24
    assert config.validate_input_shape(62, 512) == 32


def test_input_shape_validation_rejects_non_divisible_epoch():
    with pytest.raises(ValueError, match="divisible"):
        NeuroViTConfig().validate_input_shape(64, 385)


@pytest.mark.parametrize("settings", [
    {"attention_heads": 0}, {"stem_kernel_size": 16}, {"dropout": 1.0},
    {"dropout": float("nan")}, {"power_floor": 0.0}, {"mlp_ratio": -1.0},
    {"spatial_filters_per_band": 0},
])
def test_model_rejects_invalid_settings(settings):
    with pytest.raises(ValueError):
        NeuroViTConfig(**settings).validate()


def test_spatial_power_patches_and_filter_gradients_are_finite():
    model = _small_model()
    logits = model(torch.randn(3, 4, 32))
    F.cross_entropy(logits, torch.tensor([0, 1, 0])).backward()
    for parameter in (model.temporal_filter.weight, model.spatial_weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    responses = torch.randn(3, 8, 32)
    assert model._power_patches(responses).shape == (3, 4, 8)
    torch.testing.assert_close(model._power_patches(responses), model._power_patches(-responses))
    assert torch.isfinite(model._power_patches(torch.zeros_like(responses))).all()
    assert torch.isfinite(model._power_patches(torch.full_like(responses, 500).half())).all()
    # This concerns squared response patches, not phase invariance of the full model.


def test_encoder_blocks_initialize_independently_and_reproducibly():
    config = NeuroViTConfig(embedding_dim=16, attention_heads=4, temporal_depth=2)
    torch.manual_seed(42)
    first = NeuroViT(config)
    left, right = first.temporal_encoder.layers
    assert not torch.equal(left.self_attn.in_proj_weight, right.self_attn.in_proj_weight)
    assert not torch.equal(left.linear1.weight, right.linear1.weight)
    torch.manual_seed(42)
    second = NeuroViT(config)
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)


def test_prediction_does_not_refit_source_batchnorm():
    from neurovit.training import _loader, _predict
    import numpy as np
    model = _small_model()
    model(torch.randn(4, 4, 32))
    before = {name: value.clone() for name, value in model.component_norm.state_dict().items()}
    x = np.full((4, 4, 32), 100, dtype=np.float32)
    _predict(model, _loader(x, None, 2, False, 1), torch.device("cpu"))
    for name, value in model.component_norm.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_deployed_model_matches_source_tested_candidate_exactly():
    # The source-tested class text is immutable evidence, not a second model
    # implementation imported by the experiment.
    namespace = {"torch": torch, "nn": nn, "F": F, "_encoder": _encoder, "asdict": asdict}
    exec(SOURCE_TESTED_REFERENCE, namespace)
    config = NeuroViTConfig()
    torch.manual_seed(2042)
    tested = namespace["SpatialPowerCandidate"](config).eval()
    torch.manual_seed(2042)
    deployed = NeuroViT(config).eval()
    assert sum(p.numel() for p in deployed.parameters()) == 74970
    for name, value in tested.state_dict().items():
        torch.testing.assert_close(value, deployed.state_dict()[name], rtol=0, atol=0)
    with torch.inference_mode():
        x = torch.randn(2, 64, 384)
        torch.testing.assert_close(tested(x), deployed(x), rtol=0, atol=0)
