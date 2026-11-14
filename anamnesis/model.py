from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from anamnesis.memory import FastWeightMemory, FastWeightState, InnerLossMode

ModelMode = Literal["baseline", "recurrent", "anamnesis"]


@dataclass
class AnamnesisConfig:
    """Configuration for the grafted memory-organ model."""

    mode: ModelMode = "anamnesis"
    latent_steps: int = 4
    chunk_size: int = 16
    graft_layer: int | None = None  # Defaults to middle layer of the backbone
    d_mem: int = 128
    d_hidden: int = 256
    inner_loss_mode: InnerLossMode = "predictive"
    max_eta: float = 0.5
    aux_inner_weight: float = 0.1


def _find_decoder_layers(backbone: nn.Module) -> nn.ModuleList:
    """Locate the transformer block list across common HF causal LM architectures."""
    for attr_path in ("model.layers", "transformer.h", "gpt_neox.layers", "base_model.model.model.layers"):
        cur: Any = backbone
        ok = True
        for part in attr_path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError("Could not locate decoder layers on backbone; unsupported architecture.")


class AnamnesisModel(nn.Module):
    """Causal LM augmented with latent recurrence and a test-time fast-weight memory organ."""

    def __init__(self, backbone: nn.Module, cfg: AnamnesisConfig) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg

        layers = _find_decoder_layers(backbone)
        num_layers = len(layers)
        self.graft_layer = cfg.graft_layer if cfg.graft_layer is not None else num_layers // 2
        if not (0 <= self.graft_layer < num_layers):
            raise ValueError(f"graft_layer={self.graft_layer} out of range [0, {num_layers})")

        d_model = backbone.config.hidden_size
        self.d_model = d_model

        # Learned projection + norm to feed top-layer hidden state back as a latent input embedding.
        if cfg.mode in ("recurrent", "anamnesis"):
            self.latent_norm = nn.LayerNorm(d_model)
            self.latent_proj = nn.Linear(d_model, d_model, bias=False)
            # Scale down initial latent step embeddings to match typical token embedding norms.
            nn.init.normal_(self.latent_proj.weight, std=0.02)

        self.memory: FastWeightMemory | None = None
        if cfg.mode == "anamnesis":
            self.memory = FastWeightMemory(
                d_model=d_model,
                d_mem=cfg.d_mem,
                d_hidden=cfg.d_hidden,
                inner_loss_mode=cfg.inner_loss_mode,
                max_eta=cfg.max_eta,
            )

        self._active_state: FastWeightState | None = None
        self._captured_mid_h: torch.Tensor | None = None
        self._captured_mid_seq: torch.Tensor | None = None
        self._hook_handle = layers[self.graft_layer].register_forward_hook(self._graft_hook)

    def _graft_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> Any:
        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        self._captured_mid_seq = hidden
        self._captured_mid_h = hidden[:, -1, :]

        if self.memory is not None and self._active_state is not None:
            hidden = hidden + self.memory.read(self._active_state, hidden)
            if is_tuple:
                return (hidden,) + output[1:]
            return hidden
        return output

    def _next_latent_embed(self, h_last: torch.Tensor) -> torch.Tensor:
        h_in = h_last.to(self.latent_norm.weight.dtype)
        return self.latent_proj(self.latent_norm(h_in)).to(h_last.dtype).unsqueeze(1)

    def forward_and_loss(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        answer_ids: torch.Tensor,
        answer_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run prompt -> optional latent steps (with fast-weight updates) -> answer CE loss."""
        # Flash/mem-efficient SDPA kernels lack double-backward; math SDPA supports create_graph=True.
        ctx = sdpa_kernel(SDPBackend.MATH) if (self.cfg.mode == "anamnesis" and self.training) else nullcontext()
        with ctx:
            return self._forward_and_loss_impl(prompt_ids, prompt_mask, answer_ids, answer_mask)

    def _maybe_update_memory(
        self,
        state: FastWeightState | None,
        h_mid_prev: torch.Tensor | None,
        h_mid_curr: torch.Tensor | None,
        create_graph: bool,
        mask: torch.Tensor | None = None,
    ) -> tuple[FastWeightState | None, torch.Tensor | None]:
        if self.memory is None or state is None or h_mid_curr is None:
            return state, None
        if self.cfg.inner_loss_mode == "predictive":
            if h_mid_prev is None:
                return state, None
            return self.memory.inner_step(
                state,
                h_curr=h_mid_prev,
                h_next=h_mid_curr,
                create_graph=create_graph,
                mask=mask,
            )
        return self.memory.inner_step(
            state,
            h_curr=h_mid_curr,
            create_graph=create_graph,
            mask=mask,
        )

    def _run_prompt_and_latent(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        create_graph: bool,
    ) -> tuple[Any, torch.Tensor, torch.Tensor, FastWeightState | None, list[torch.Tensor]]:
        """Process prompt in chunks (updating fast weights per chunk) then run K latent steps."""
        batch_size, prompt_len = prompt_ids.shape
        device = prompt_ids.device

        state: FastWeightState | None = (
            self.memory.init_state(batch_size) if self.memory is not None else None
        )
        past_kv = None
        h_top = None
        last_logits = None
        h_mid_prev: torch.Tensor | None = None
        prev_valid: torch.Tensor | None = None
        inner_losses: list[torch.Tensor] = []

        step = self.cfg.chunk_size if (self.memory is not None and self.cfg.chunk_size > 0) else prompt_len
        for start in range(0, prompt_len, step):
            end = min(start + step, prompt_len)
            self._active_state = state
            chunk_out = self.backbone(
                input_ids=prompt_ids[:, start:end],
                attention_mask=prompt_mask[:, :end],
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = chunk_out.past_key_values
            h_top = chunk_out.hidden_states[-1][:, -1, :]
            last_logits = chunk_out.logits[:, -1:, :]

            h_mid_curr = self._captured_mid_h
            h_mid_seq = self._captured_mid_seq
            chunk_mask = prompt_mask[:, start:end]
            valid = prompt_mask[:, end - 1]
            if self.memory is not None and chunk_mask.any():
                if self.cfg.inner_loss_mode == "associative":
                    # Write across all valid tokens in the chunk in parallel.
                    state, iloss = self._maybe_update_memory(
                        state, None, h_mid_seq, create_graph=create_graph, mask=chunk_mask
                    )
                    if iloss is not None:
                        inner_losses.append(iloss)
                else:
                    update_mask = valid * prev_valid if prev_valid is not None else None
                    if update_mask is not None and update_mask.any():
                        state, iloss = self._maybe_update_memory(
                            state, h_mid_prev, h_mid_curr, create_graph=create_graph, mask=update_mask
                        )
                        if iloss is not None:
                            inner_losses.append(iloss)
                h_mid_prev = h_mid_curr
                prev_valid = valid

        assert h_top is not None and last_logits is not None
        cur_mask = prompt_mask
        ones_col = torch.ones((batch_size, 1), dtype=cur_mask.dtype, device=device)

        for _ in range(self.cfg.latent_steps):
            self._active_state = state
            latent_embed = self._next_latent_embed(h_top)
            cur_mask = torch.cat([cur_mask, ones_col], dim=1)
            step_out = self.backbone(
                inputs_embeds=latent_embed,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = step_out.past_key_values
            h_top = step_out.hidden_states[-1][:, -1, :]
            last_logits = step_out.logits[:, -1:, :]

            h_mid_curr = self._captured_mid_h
            state, iloss = self._maybe_update_memory(
                state, h_mid_prev, h_mid_curr, create_graph=create_graph
            )
            if iloss is not None:
                inner_losses.append(iloss)
            h_mid_prev = h_mid_curr

        return past_kv, cur_mask, last_logits, state, inner_losses

    def _forward_and_loss_impl(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        answer_ids: torch.Tensor,
        answer_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Inner implementation of forward_and_loss."""
        metrics: dict[str, float] = {}

        if self.cfg.mode == "baseline":
            self._active_state = None
            full_ids = torch.cat([prompt_ids, answer_ids], dim=1)
            full_mask = torch.cat([prompt_mask, answer_mask], dim=1)
            out = self.backbone(input_ids=full_ids, attention_mask=full_mask)

            prompt_len = prompt_ids.shape[1]
            ans_len = answer_ids.shape[1]
            ans_logits = out.logits[:, prompt_len - 1 : prompt_len - 1 + ans_len, :]
            labels = answer_ids.masked_fill(answer_mask == 0, -100)
            loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), labels.reshape(-1))
            return loss, metrics

        past_kv, cur_mask, last_logits, state, inner_losses = self._run_prompt_and_latent(
            prompt_ids, prompt_mask, create_graph=self.training
        )

        # Answer pass using final fast-weight state phi_K.
        self._active_state = state
        ans_len = answer_ids.shape[1]
        if ans_len > 1:
            ans_in_ids = answer_ids[:, :-1]
            ans_in_mask = answer_mask[:, :-1]
            full_mask = torch.cat([cur_mask, ans_in_mask], dim=1)
            ans_out = self.backbone(
                input_ids=ans_in_ids,
                attention_mask=full_mask,
                past_key_values=past_kv,
                use_cache=False,
            )
            ans_logits = torch.cat([last_logits, ans_out.logits], dim=1)
        else:
            ans_logits = last_logits

        self._active_state = None
        labels = answer_ids.masked_fill(answer_mask == 0, -100)
        loss = F.cross_entropy(ans_logits.reshape(-1, ans_logits.shape[-1]), labels.reshape(-1))

        if self.memory is not None:
            metrics["gate"] = float(self.memory.gate.detach().item())
            metrics["eta"] = float(self.memory.eta.detach().item())
            metrics["alpha"] = float(self.memory.alpha.detach().item())
            if inner_losses:
                mean_inner = torch.stack(inner_losses).mean()
                metrics["inner_loss"] = float(mean_inner.detach().item())
                if self.cfg.aux_inner_weight > 0:
                    loss = loss + self.cfg.aux_inner_weight * mean_inner

        return loss, metrics

    @torch.no_grad()
    def generate_answer(
        self,
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        max_new_tokens: int = 8,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Greedy-decode answer tokens after running the chunked prompt + latent memory loop."""
        batch_size = prompt_ids.shape[0]
        device = prompt_ids.device

        if self.cfg.mode == "baseline":
            self._active_state = None
            out = self.backbone.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=eos_token_id,
            )
            return out[:, prompt_ids.shape[1] :]

        past_kv, cur_mask, last_logits, state, _ = self._run_prompt_and_latent(
            prompt_ids, prompt_mask, create_graph=False
        )
        next_logits = last_logits[:, -1, :]
        ones_col = torch.ones((batch_size, 1), dtype=cur_mask.dtype, device=device)

        self._active_state = state
        generated: list[torch.Tensor] = []
        for _ in range(max_new_tokens):
            next_tok = next_logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break
            cur_mask = torch.cat([cur_mask, ones_col], dim=1)
            step_out = self.backbone(
                input_ids=next_tok,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = step_out.past_key_values
            next_logits = step_out.logits[:, -1, :]

        self._active_state = None
        return torch.cat(generated, dim=1)
