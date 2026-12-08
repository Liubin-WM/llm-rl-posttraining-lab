import pytest
import torch
from torch import nn

from components.attention import CausalAttention, KVCache
from components.flow_matching_toy import VelocityField, sample, training_batch
from components.grpo_loss import group_advantages, grpo_loss
from components.lora import LoRALinear


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_cached_attention_matches_full_sequence(kv_heads):
    torch.manual_seed(8)
    attention = CausalAttention(32, 4, kv_heads)
    inputs = torch.randn(2, 7, 32)
    full, expected_cache = attention(inputs)
    prefix, cache = attention(inputs[:, :3])
    rest, cache = attention(inputs[:, 3:], cache)
    assert cache.key.shape == (2, kv_heads, 7, 8)
    torch.testing.assert_close(torch.cat((prefix, rest), dim=1), full)
    torch.testing.assert_close(cache.key, expected_cache.key)


def test_future_tokens_cannot_change_prefix():
    attention = CausalAttention(16, 2, 1)
    inputs = torch.randn(1, 8, 16)
    changed = inputs.clone()
    changed[:, 4:] = 100
    torch.testing.assert_close(attention(inputs)[0][:, :4], attention(changed)[0][:, :4])


def test_attention_rejects_incompatible_cache():
    attention = CausalAttention(16, 2, 1)
    x = torch.randn(1, 3, 16)
    with pytest.raises(ValueError, match="Cache"):
        attention(x, KVCache(torch.zeros(1, 2, 3, 8), torch.zeros(1, 2, 3, 8)))


@pytest.mark.parametrize("bias", [True, False])
def test_lora_initialization_gradient_and_merge(bias):
    base = nn.Linear(5, 3, bias=bias, dtype=torch.float64)
    layer = LoRALinear(base, rank=2, alpha=4)
    values = torch.randn(9, 5, dtype=torch.float64)
    torch.testing.assert_close(layer(values), base(values))
    layer(values).square().sum().backward()
    assert layer.up.grad is not None
    assert layer.up.grad.abs().sum() > 0
    assert layer.weight.grad is None
    assert base.weight.requires_grad
    with torch.no_grad():
        layer.up.add_(0.07)
    torch.testing.assert_close(layer(values), layer.merged()(values))


def test_group_advantages_are_local_and_constant_groups_have_zero_weight():
    rewards = torch.tensor([[0., 2., 4.], [10., 10., 10.], [102., 104., 106.]])
    advantages = group_advantages(rewards)
    torch.testing.assert_close(advantages[0], advantages[-1])
    torch.testing.assert_close(advantages.mean(-1), torch.zeros(3))
    assert advantages[1].count_nonzero() == 0


def test_grpo_clips_both_sides_and_ignores_padding():
    policy = torch.tensor([[[0.5, float("nan")], [-0.5, 6.0]]], requires_grad=True)
    zeros = torch.zeros_like(policy)
    mask = torch.tensor([[[True, False], [True, False]]])
    loss = grpo_loss(policy, zeros, zeros, torch.tensor([[1., -1.]]), mask, beta=0)
    torch.testing.assert_close(loss, torch.tensor(-0.2))
    loss.backward()
    torch.testing.assert_close(policy.grad, torch.zeros_like(policy))


def test_grpo_kl_and_empty_mask():
    policy = torch.tensor([[[0.2, 0.4]]], requires_grad=True)
    reference = torch.zeros_like(policy, requires_grad=True)
    zeros = torch.zeros(1, 1)
    mask = torch.ones_like(policy, dtype=torch.bool)
    output = grpo_loss(policy, reference, reference, zeros, mask, beta=0.1)
    expected = 0.1 * (torch.expm1(-policy) + policy).mean()
    torch.testing.assert_close(output, expected)
    output.backward()
    assert policy.grad.abs().sum() > 0
    assert reference.grad is None
    with pytest.raises(ValueError, match="unmasked"):
        grpo_loss(policy, reference, reference, zeros, ~mask)


def test_flow_training_batch_is_reproducible_and_differentiable():
    batch = training_batch(16, torch.Generator().manual_seed(42))
    for a, b in zip(batch, training_batch(16, torch.Generator().manual_seed(42))):
        torch.testing.assert_close(a, b)
    model = VelocityField(12)
    points, times, velocity = batch
    (model(points, times) - velocity).square().mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_flow_euler_integrates_constant_velocity():
    class Constant(nn.Module):
        def forward(self, points, times):
            return torch.ones_like(points) * 2

    output = sample(Constant(), torch.zeros(4, 2), steps=8)
    torch.testing.assert_close(output, torch.full((4, 2), 2.0))
