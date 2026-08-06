"""CPU contract test for MoE models with distinct router and expert inputs."""

import torch
from torch import nn

from neuronx_distributed.modules.moe.model import MoE
from neuronx_distributed.modules.moe.model_utils import ACT2FN


class _RecordingRouter(nn.Module):
    sequence_parallel_enabled = False

    def __init__(self):
        super().__init__()
        self.seen = None

    def forward(self, hidden_states):
        self.seen = hidden_states
        tokens = hidden_states.numel() // hidden_states.shape[-1]
        logits = torch.zeros(tokens, 2)
        affinities = torch.tensor([[1.0, 0.0]]).expand(tokens, -1)
        indices = torch.zeros(tokens, 1, dtype=torch.long)
        return logits, affinities, indices


class _RecordingExperts(nn.Module):
    return_bias = False

    def __init__(self):
        super().__init__()
        self.seen = None

    def use_index_calc_kernel(self, _total_tokens):
        return False

    def forward(self, hidden_states, **_kwargs):
        self.seen = hidden_states
        return hidden_states + 1


def test_compute_bound_routes_and_executes_experts_from_distinct_inputs(monkeypatch):
    from neuronx_distributed.modules.moe import model as moe_model

    monkeypatch.setattr(
        moe_model.mappings, "copy_to_tensor_model_parallel_region", lambda tensor: tensor
    )
    monkeypatch.setattr(
        moe_model.mappings,
        "reduce_from_tensor_model_parallel_region",
        lambda tensor, process_group=None: tensor,
    )

    moe = MoE.__new__(MoE)
    nn.Module.__init__(moe)
    moe.rmsnorm = None
    moe.token_shuffle_group_size = 1
    moe.sequence_parallel_enabled = False
    moe.sequence_dimension = 1
    moe.router = _RecordingRouter()
    moe.expert_mlps = _RecordingExperts()
    moe.shared_experts = None
    moe.ep_enabled = False
    moe.return_router_logits = False
    moe.return_expert_index = False
    moe.tensor_parallel_group = None

    expert_input = torch.full((1, 2, 4), 3.0)
    router_input = torch.full((1, 2, 4), 7.0)
    output = moe._forward_compute_bound(
        expert_input, router_hidden_states=router_input
    )[0]

    torch.testing.assert_close(moe.router.seen, router_input)
    torch.testing.assert_close(moe.expert_mlps.seen, expert_input.reshape(-1, 4))
    torch.testing.assert_close(output, expert_input + 1)


def test_gelu_tanh_approx_matches_gemma_activation():
    values = torch.linspace(-4, 4, 33)
    expected = torch.nn.functional.gelu(values, approximate="tanh")
    torch.testing.assert_close(ACT2FN["gelu_tanh_approx"](values), expected)
