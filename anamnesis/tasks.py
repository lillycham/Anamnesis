from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class StateTrackingConfig:
    """Configuration for synthetic modular state-tracking problems."""

    num_vars: int = 4
    mod: int = 97
    min_steps: int = 3
    max_steps: int = 8


@dataclass(frozen=True)
class StateTrackingExample:
    """A single variable-length state-tracking prompt and its ground-truth answer."""

    prompt: str
    answer: str
    num_steps: int
    target_val: int


_VAR_NAMES = ("a", "b", "c", "d", "e", "f", "g", "h")


def generate_example(rng: random.Random, cfg: StateTrackingConfig) -> StateTrackingExample:
    """Generate one modular register-machine trace without chain-of-thought."""
    if cfg.num_vars < 2 or cfg.num_vars > len(_VAR_NAMES):
        raise ValueError(f"num_vars must be between 2 and {len(_VAR_NAMES)}")

    names = _VAR_NAMES[: cfg.num_vars]
    state = {name: rng.randrange(cfg.mod) for name in names}
    lines = ["; ".join(f"{name}={state[name]}" for name in names)]

    num_steps = rng.randint(cfg.min_steps, cfg.max_steps)
    for _ in range(num_steps):
        dst = rng.choice(names)
        src1 = rng.choice(names)
        op = rng.choice(("add_var", "sub_var", "add_const", "mul_const"))
        if op == "add_var":
            src2 = rng.choice(names)
            state[dst] = (state[src1] + state[src2]) % cfg.mod
            lines.append(f"{dst} = {src1} + {src2}")
        elif op == "sub_var":
            src2 = rng.choice(names)
            state[dst] = (state[src1] - state[src2]) % cfg.mod
            lines.append(f"{dst} = {src1} - {src2}")
        elif op == "add_const":
            c = rng.randint(1, min(19, cfg.mod - 1))
            state[dst] = (state[src1] + c) % cfg.mod
            lines.append(f"{dst} = {src1} + {c}")
        else:
            c = rng.randint(2, min(9, cfg.mod - 1))
            state[dst] = (state[src1] * c) % cfg.mod
            lines.append(f"{dst} = {src1} * {c}")

    query_var = rng.choice(names)
    target_val = state[query_var]
    lines.append(f"mod {cfg.mod} | query: {query_var}")
    lines.append("answer:")
    return StateTrackingExample(
        prompt="\n".join(lines) + " ",
        answer=str(target_val),
        num_steps=num_steps,
        target_val=target_val,
    )


def generate_batch(
    rng: random.Random,
    batch_size: int,
    cfg: StateTrackingConfig,
) -> list[StateTrackingExample]:
    """Generate a batch of state-tracking examples."""
    return [generate_example(rng, cfg) for _ in range(batch_size)]


def extract_answer_int(text: str) -> int | None:
    """Parse the first integer from a generated answer string."""
    match = re.search(r"-?\d+", text.strip())
    if match is None:
        return None
    return int(match.group(0))
