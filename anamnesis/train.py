from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from anamnesis.model import AnamnesisConfig, AnamnesisModel, ModelMode
from anamnesis.tasks import StateTrackingConfig, extract_answer_int, generate_batch


@dataclass
class TrainConfig:
    model_name: str = "Qwen/Qwen3-0.6B"
    mode: ModelMode = "anamnesis"
    inner_loss_mode: str = "predictive"
    latent_steps: int = 4
    chunk_size: int = 16
    d_mem: int = 128
    d_hidden: int = 256
    lora_r: int = 16
    steps: int = 200
    batch_size: int = 8
    lr: float = 2e-4
    organ_lr_mult: float = 5.0
    num_vars: int = 4
    min_trace_steps: int = 3
    max_trace_steps: int = 8
    freeze_backbone: bool = False
    aux_inner_weight: float = 0.1
    max_eta: float = 0.5
    eval_every: int = 50
    eval_batches: int = 8
    seed: int = 42
    smoke_test: bool = False


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def collate_examples(
    examples: list,
    tokenizer,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pad prompts and right-pad answers so prompt[:, -1] is always the last real token."""
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id

    prompt_seqs = [tokenizer.encode(ex.prompt, add_special_tokens=False) for ex in examples]
    ans_seqs = [tokenizer.encode(ex.answer, add_special_tokens=False) + [eos_id] for ex in examples]

    max_p = max(len(s) for s in prompt_seqs)
    max_a = max(len(s) for s in ans_seqs)

    p_ids = torch.full((len(examples), max_p), pad_id, dtype=torch.long, device=device)
    p_mask = torch.zeros((len(examples), max_p), dtype=torch.long, device=device)
    a_ids = torch.full((len(examples), max_a), pad_id, dtype=torch.long, device=device)
    a_mask = torch.zeros((len(examples), max_a), dtype=torch.long, device=device)

    for i, (p, a) in enumerate(zip(prompt_seqs, ans_seqs)):
        p_ids[i, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
        p_mask[i, max_p - len(p) :] = 1
        a_ids[i, : len(a)] = torch.tensor(a, dtype=torch.long, device=device)
        a_mask[i, : len(a)] = 1

    return p_ids, p_mask, a_ids, a_mask


class _CharTokenizer:
    """Minimal ASCII tokenizer for --smoke-test without downloading HF weights."""

    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 130

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [min(ord(ch) + 2, 129) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for idx in ids:
            if skip_special_tokens and idx in (self.pad_token_id, self.eos_token_id):
                continue
            if idx >= 2:
                chars.append(chr(idx - 2))
        return "".join(chars)


def build_backbone_and_tokenizer(cfg: TrainConfig, device: torch.device):
    if cfg.smoke_test:
        tok = _CharTokenizer()
        qwen_cfg = Qwen3Config(
            vocab_size=tok.vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        backbone = Qwen3ForCausalLM(qwen_cfg).to(device)
        return backbone, tok

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    backbone = AutoModelForCausalLM.from_pretrained(cfg.model_name, dtype=dtype).to(device)
    if cfg.freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad_(False)
        return backbone, tok

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_r * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    return backbone, tok


def evaluate(
    model: AnamnesisModel,
    tokenizer,
    rng: random.Random,
    task_cfg: StateTrackingConfig,
    batch_size: int,
    num_batches: int,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for _ in range(num_batches):
        examples = generate_batch(rng, batch_size, task_cfg)
        p_ids, p_mask, _, _ = collate_examples(examples, tokenizer, device)
        gen_ids = model.generate_answer(
            p_ids, p_mask, max_new_tokens=6, eos_token_id=tokenizer.eos_token_id
        )
        for i, ex in enumerate(examples):
            pred_text = tokenizer.decode(gen_ids[i].tolist(), skip_special_tokens=True)
            if extract_answer_int(pred_text) == ex.target_val:
                correct += 1
            total += 1
    model.train()
    return correct / max(total, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/evaluate Anamnesis grafted memory organ.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--mode", choices=["baseline", "recurrent", "anamnesis"], default="anamnesis")
    parser.add_argument("--inner-loss", choices=["predictive", "associative"], default="predictive")
    parser.add_argument("--latent-steps", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--d-mem", type=int, default=128)
    parser.add_argument("--d-hidden", type=int, default=256)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--organ-lr-mult", type=float, default=5.0)
    parser.add_argument("--num-vars", type=int, default=4)
    parser.add_argument("--min-steps", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--aux-inner-weight", type=float, default=0.1)
    parser.add_argument("--max-eta", type=float, default=0.5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = TrainConfig(
        model_name=args.model_name,
        mode=args.mode,
        inner_loss_mode=args.inner_loss,
        latent_steps=args.latent_steps,
        chunk_size=args.chunk_size,
        d_mem=16 if args.smoke_test else args.d_mem,
        d_hidden=32 if args.smoke_test else args.d_hidden,
        steps=10 if args.smoke_test else args.steps,
        batch_size=4 if args.smoke_test else args.batch_size,
        lr=args.lr,
        organ_lr_mult=args.organ_lr_mult,
        num_vars=args.num_vars,
        min_trace_steps=args.min_steps,
        max_trace_steps=args.max_steps,
        freeze_backbone=args.freeze_backbone,
        aux_inner_weight=args.aux_inner_weight,
        max_eta=args.max_eta,
        eval_every=5 if args.smoke_test else 50,
        eval_batches=2 if args.smoke_test else 8,
        smoke_test=args.smoke_test,
    )

    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    eval_rng = random.Random(cfg.seed + 999)
    device = pick_device()
    print(f"device={device} mode={cfg.mode} inner_loss={cfg.inner_loss_mode} smoke_test={cfg.smoke_test}")

    backbone, tokenizer = build_backbone_and_tokenizer(cfg, device)
    anamnesis_cfg = AnamnesisConfig(
        mode=cfg.mode,
        latent_steps=cfg.latent_steps,
        chunk_size=cfg.chunk_size,
        d_mem=cfg.d_mem,
        d_hidden=cfg.d_hidden,
        inner_loss_mode=cfg.inner_loss_mode,  # type: ignore[arg-type]
        max_eta=cfg.max_eta,
        aux_inner_weight=cfg.aux_inner_weight,
    )
    model = AnamnesisModel(backbone, anamnesis_cfg).to(device)

    organ_no_decay = []
    organ_decay = []
    backbone_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(("memory.", "latent_")):
            if name.endswith(("gate_logit", "eta_logit", "alpha_logit")):
                organ_no_decay.append(param)
            else:
                organ_decay.append(param)
        else:
            backbone_params.append(param)

    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": cfg.lr, "weight_decay": 0.01})
    if organ_decay:
        param_groups.append({"params": organ_decay, "lr": cfg.lr * cfg.organ_lr_mult, "weight_decay": 0.01})
    if organ_no_decay:
        param_groups.append({"params": organ_no_decay, "lr": cfg.lr * cfg.organ_lr_mult, "weight_decay": 0.0})

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(param_groups)
    task_cfg = StateTrackingConfig(
        num_vars=cfg.num_vars,
        min_steps=cfg.min_trace_steps,
        max_steps=cfg.max_trace_steps,
    )

    model.train()
    for step in range(1, cfg.steps + 1):
        examples = generate_batch(rng, cfg.batch_size, task_cfg)
        p_ids, p_mask, a_ids, a_mask = collate_examples(examples, tokenizer, device)

        optimizer.zero_grad(set_to_none=True)
        loss, metrics = model.forward_and_loss(p_ids, p_mask, a_ids, a_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step == 1 or step % 10 == 0 or step == cfg.steps:
            extras = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"step={step:04d} loss={loss.item():.4f} {extras}".strip())

        if step % cfg.eval_every == 0:
            acc = evaluate(
                model, tokenizer, eval_rng, task_cfg, cfg.batch_size, cfg.eval_batches, device
            )
            print(f"eval@step={step:04d} exact_acc={acc:.3f}")


if __name__ == "__main__":
    main()
