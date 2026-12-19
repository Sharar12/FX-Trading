"""Binary BUY/SELL decision policy (no HOLD, no abstention).

Every completed decision candle produces exactly one action:

* BUY  (+1, long)  when the BUY expected value >= SELL expected value.
* SELL (-1, short) when the SELL expected value >  BUY expected value.

Expected values already include the configured transaction costs.  A negative
selected EV does not suppress the decision; it is reported for research and
evaluation.
"""

from __future__ import annotations

import torch

ACTION_SELL = -1
ACTION_BUY = 1


def select_direction_action(
    ev_long: torch.Tensor,
    ev_short: torch.Tensor,
) -> torch.Tensor:
    """Return +1 (BUY) where ``ev_long >= ev_short`` else -1 (SELL)."""
    if ev_long.shape != ev_short.shape:
        raise ValueError(f"EV shapes differ: {tuple(ev_long.shape)} vs {tuple(ev_short.shape)}")
    one = torch.ones_like(ev_long, dtype=torch.long)
    minus_one = -one
    return torch.where(ev_long >= ev_short, one, minus_one)


def direction_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Binary direction label from ``(..., 2)`` SELL/BUY logits (0 SELL, 1 BUY)."""
    if logits.shape[-1] != 2:
        raise ValueError(f"binary direction logits must have 2 classes, got {tuple(logits.shape)}")
    return logits.argmax(dim=-1)
