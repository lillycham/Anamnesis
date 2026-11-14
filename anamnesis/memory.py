from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

InnerLossMode = Literal["predictive", "associative"]


@dataclass
class FastWeightState:
    """Per-example fast weights phi_t for a 2-layer MLP memory organ."""

    w1: torch.Tensor  # (B, d_mem, d_hidden)
    b1: torch.Tensor  # (B, d_hidden)
    w2: torch.Tensor  # (B, d_hidden, d_mem)
    b2: torch.Tensor  # (B, d_mem)


class FastWeightMemory(nn.Module):
    """Test-time plastic MLP memory organ updated via in-graph gradient descent."""

    def __init__(
        self,
        d_model: int,
        d_mem: int = 128,
        d_hidden: int = 256,
        inner_loss_mode: InnerLossMode = "predictive",
        max_eta: float = 0.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_mem = d_mem
        self.d_hidden = d_hidden
        self.inner_loss_mode = inner_loss_mode
        self.max_eta = max_eta

        # Learned initial fast weights phi_0 (outer parameters).
        self.w1_init = nn.Parameter(torch.randn(d_mem, d_hidden) * (d_mem ** -0.5))
        self.b1_init = nn.Parameter(torch.zeros(d_hidden))
        self.w2_init = nn.Parameter(torch.randn(d_hidden, d_mem) * (d_hidden ** -0.5))
        self.b2_init = nn.Parameter(torch.zeros(d_mem))

        self.proj_in = nn.Linear(d_model, d_mem, bias=False)
        self.proj_val = nn.Linear(d_model, d_mem, bias=False)
        self.proj_q = nn.Linear(d_model, d_mem, bias=False)
        self.out_norm = nn.LayerNorm(d_mem)
        self.proj_out = nn.Linear(d_mem, d_model, bias=False)

        # Start gate at ~0.18 so the memory organ is audible to the residual stream from step 0.
        self.gate_logit = nn.Parameter(torch.tensor(-1.5))
        self.eta_logit = nn.Parameter(torch.tensor(0.0))
        # Learned forget factor alpha in (0, 1) so overwritten state can decay.
        self.alpha_logit = nn.Parameter(torch.tensor(-3.0))

    @property
    def gate(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logit)

    @property
    def eta(self) -> torch.Tensor:
        return self.max_eta * torch.sigmoid(self.eta_logit)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logit)

    def init_state(self, batch_size: int) -> FastWeightState:
        """Broadcast learned phi_0 across the batch so each example adapts independently."""
        return FastWeightState(
            w1=self.w1_init.unsqueeze(0).expand(batch_size, -1, -1).clone(),
            b1=self.b1_init.unsqueeze(0).expand(batch_size, -1).clone(),
            w2=self.w2_init.unsqueeze(0).expand(batch_size, -1, -1).clone(),
            b2=self.b2_init.unsqueeze(0).expand(batch_size, -1).clone(),
        )

    def _mlp_forward(self, state: FastWeightState, x: torch.Tensor) -> torch.Tensor:
        """Run batched fast-weight MLP on x of shape (B, ..., d_mem)."""
        orig_shape = x.shape
        flat = x.reshape(orig_shape[0], -1, self.d_mem)  # (B, N, d_mem)
        h = F.silu(torch.bmm(flat, state.w1) + state.b1.unsqueeze(1))
        out = torch.bmm(h, state.w2) + state.b2.unsqueeze(1)
        return out.reshape(orig_shape)

    def read(self, state: FastWeightState, h: torch.Tensor) -> torch.Tensor:
        """Query M_{phi_t} from hidden state h (B, ..., d_model) and return gated residual."""
        h_in = h.to(self.proj_q.weight.dtype)
        q = F.normalize(self.proj_q(h_in), dim=-1)
        mem_out = q + self._mlp_forward(state, q)
        return (self.gate * self.proj_out(self.out_norm(mem_out))).to(h.dtype)

    def inner_step(
        self,
        state: FastWeightState,
        h_curr: torch.Tensor,
        h_next: torch.Tensor | None = None,
        create_graph: bool = True,
        mask: torch.Tensor | None = None,
    ) -> tuple[FastWeightState, torch.Tensor]:
        """Perform one test-time gradient step phi_{t+1} = phi_t - eta * grad_{phi_t} L_t."""
        batch_size = h_curr.shape[0]
        mem_dtype = self.proj_in.weight.dtype
        h_curr_in = h_curr.to(mem_dtype)
        if h_curr_in.dim() == 2:
            h_curr_in = h_curr_in.unsqueeze(1)
        h_next_in = h_next.to(mem_dtype) if h_next is not None else None
        if h_next_in is not None and h_next_in.dim() == 2:
            h_next_in = h_next_in.unsqueeze(1)

        with torch.enable_grad():
            if not state.w1.requires_grad:
                state = FastWeightState(
                    w1=state.w1.detach().requires_grad_(True),
                    b1=state.b1.detach().requires_grad_(True),
                    w2=state.w2.detach().requires_grad_(True),
                    b2=state.b2.detach().requires_grad_(True),
                )
            if self.inner_loss_mode == "predictive":
                if h_next_in is None:
                    raise ValueError("predictive inner_loss_mode requires h_next")
                z_curr = F.normalize(self.proj_in(h_curr_in), dim=-1)
                # Stop-gradient on target z_{t+1} prevents trivial constant-state collapse.
                z_next = F.normalize(self.proj_in(h_next_in), dim=-1).detach()
                pred = z_curr + self._mlp_forward(state, z_curr)
                per_tok_loss = (pred - z_next).pow(2).mean(dim=-1)
            elif self.inner_loss_mode == "associative":
                k = F.normalize(self.proj_in(h_curr_in), dim=-1)
                v = F.normalize(self.proj_val(h_curr_in), dim=-1)
                pred = self._mlp_forward(state, k)
                per_tok_loss = (pred - v).pow(2).mean(dim=-1)
            else:
                raise ValueError(f"Unknown inner_loss_mode: {self.inner_loss_mode}")

            if mask is not None:
                m = (mask.unsqueeze(1) if mask.dim() == 1 else mask).to(per_tok_loss.dtype)
                per_item_loss = (per_tok_loss * m).sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
            else:
                per_item_loss = per_tok_loss.mean(dim=-1)
            # Sum across batch so per-example inner gradient magnitude is batch-size invariant.
            inner_loss = per_item_loss.sum()

            params = (state.w1, state.b1, state.w2, state.b2)
            grads = torch.autograd.grad(
                inner_loss,
                params,
                create_graph=create_graph,
                retain_graph=create_graph,
            )
            eta = self.eta
            decay = 1.0 - self.alpha
            next_state = FastWeightState(
                w1=decay * state.w1 - eta * grads[0],
                b1=decay * state.b1 - eta * grads[1],
                w2=decay * state.w2 - eta * grads[2],
                b2=decay * state.b2 - eta * grads[3],
            )
        return next_state, (inner_loss / batch_size)
