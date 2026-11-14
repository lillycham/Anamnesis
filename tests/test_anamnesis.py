from __future__ import annotations

import random

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from anamnesis.memory import FastWeightMemory
from anamnesis.model import AnamnesisConfig, AnamnesisModel
from anamnesis.tasks import StateTrackingConfig, extract_answer_int, generate_example


def _tiny_qwen3() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg)


def test_task_generator_determinism() -> None:
    cfg = StateTrackingConfig(num_vars=4, mod=97, min_steps=3, max_steps=6)
    ex1 = generate_example(random.Random(123), cfg)
    ex2 = generate_example(random.Random(123), cfg)
    assert ex1 == ex2
    assert 0 <= ex1.target_val < 97
    assert extract_answer_int(f" {ex1.answer}\n") == ex1.target_val


def test_fast_weight_batch_independence() -> None:
    torch.manual_seed(0)
    mem = FastWeightMemory(d_model=16, d_mem=8, d_hidden=16, inner_loss_mode="predictive")
    state = mem.init_state(batch_size=2)
    h_curr = torch.randn(2, 16)
    h_next = torch.randn(2, 16)

    next_state, _ = mem.inner_step(state, h_curr, h_next, create_graph=True)
    # Perturbing item 0's h_next must not alter item 1's fast weights.
    h_next_perturbed = h_next.clone()
    h_next_perturbed[0] = torch.randn(16)
    next_state_p, _ = mem.inner_step(state, h_curr, h_next_perturbed, create_graph=True)

    assert not torch.allclose(next_state.w1[0], next_state_p.w1[0])
    assert torch.allclose(next_state.w1[1], next_state_p.w1[1])


def test_second_order_grad_flow() -> None:
    torch.manual_seed(0)
    mem = FastWeightMemory(d_model=16, d_mem=8, d_hidden=16, inner_loss_mode="predictive")
    state = mem.init_state(batch_size=2)
    h0 = torch.randn(2, 16, requires_grad=True)
    h1 = torch.randn(2, 16, requires_grad=True)
    q = torch.randn(2, 16)

    state1, _ = mem.inner_step(state, h0, h1, create_graph=True)
    readout = mem.read(state1, q)
    outer_loss = readout.pow(2).sum()
    outer_loss.backward()

    assert mem.w1_init.grad is not None and mem.w1_init.grad.abs().sum() > 0
    assert mem.eta_logit.grad is not None and mem.eta_logit.grad.abs().sum() > 0
    assert mem.proj_in.weight.grad is not None and mem.proj_in.weight.grad.abs().sum() > 0
    assert h0.grad is not None and h0.grad.abs().sum() > 0


def test_all_ablation_modes_forward_backward() -> None:
    torch.manual_seed(0)
    p_ids = torch.randint(2, 100, (2, 12))
    p_mask = torch.ones_like(p_ids)
    # Left-pad item 0 across the first 4-token chunk to verify masked chunk updates.
    p_mask[0, :4] = 0
    a_ids = torch.randint(2, 100, (2, 3))
    a_mask = torch.ones_like(a_ids)

    for mode, inner_mode, latent_steps in [
        ("baseline", "predictive", 2),
        ("recurrent", "predictive", 2),
        ("anamnesis", "predictive", 2),
        ("anamnesis", "associative", 2),
        ("anamnesis", "associative", 0),
    ]:
        backbone = _tiny_qwen3()
        model = AnamnesisModel(
            backbone,
            AnamnesisConfig(
                mode=mode,  # type: ignore[arg-type]
                latent_steps=latent_steps,
                chunk_size=4,
                d_mem=8,
                d_hidden=16,
                inner_loss_mode=inner_mode,  # type: ignore[arg-type]
            ),
        )
        loss, _ = model.forward_and_loss(p_ids, p_mask, a_ids, a_mask)
        loss.backward()
        assert torch.isfinite(loss)

        gen = model.generate_answer(p_ids, p_mask, max_new_tokens=3, eos_token_id=1)
        assert gen.shape == (2, 3)
