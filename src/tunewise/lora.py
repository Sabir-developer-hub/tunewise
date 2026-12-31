"""LoRA, written out: low-rank adapters on a frozen model.

A linear layer y = W x is replaced by y = W x + (alpha / r) * B (A x), where A is r x in and
B is out x r. W stays frozen; only A and B train. B starts at zero, so at step 0 the adapted
model is exactly the base model. After training, B A can be folded into W ("merging"), and
the result is an ordinary model with no extra cost at inference.
"""

from __future__ import annotations

import math

import torch
from torch import nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        dev, dtype = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))  # same as nn.Linear's default
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.dropout(x) @ self.lora_A.T @ self.lora_B.T) * self.scale

    def delta(self) -> torch.Tensor:
        """The weight change B A * scale, shaped like the base weight."""
        return (self.lora_B @ self.lora_A) * self.scale

    def merged(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None,
                        device=self.base.weight.device, dtype=self.base.weight.dtype)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + self.delta())
            if self.base.bias is not None:
                out.bias.copy_(self.base.bias)
        return out


def _replace(model: nn.Module, fn) -> int:
    n = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            new = fn(child_name, child)
            if new is not None:
                setattr(module, child_name, new)
                n += 1
    return n


def apply_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
               targets: tuple[str, ...] = DEFAULT_TARGETS) -> int:
    """Freezes the model and wraps every target linear layer. Returns the number wrapped."""
    for p in model.parameters():
        p.requires_grad_(False)
    n = _replace(model, lambda name, m: LoRALinear(m, r, alpha, dropout)
                 if name in targets and isinstance(m, nn.Linear) else None)
    if n == 0:
        raise ValueError(f"no layers named {targets} found")
    return n


def merge_lora(model: nn.Module) -> int:
    """Folds every adapter into its base weight, leaving plain nn.Linear layers."""
    return _replace(model, lambda name, m: m.merged() if isinstance(m, LoRALinear) else None)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items() if ".lora_" in k}


def load_lora(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    lora_missing = [k for k in missing if ".lora_" in k]
    if lora_missing or unexpected:
        raise ValueError(f"adapter does not fit the model: missing {lora_missing[:3]}, unexpected {unexpected[:3]}")


def count_params(model: nn.Module) -> tuple[int, int]:
    """(trainable, total)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
