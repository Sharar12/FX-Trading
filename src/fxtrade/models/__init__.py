"""Model zoo (built from scratch in PyTorch). Every model maps (B, W, F) -> (B,) logit."""

from __future__ import annotations

from .baselines import LogitBaseline, MLPBaseline
from .recurrent import RecurrentModel
from .tcn import TCNModel
from .transformer import TransformerModel

_REGISTRY = {
    "logit": LogitBaseline,
    "mlp": MLPBaseline,
    "lstm": RecurrentModel,
    "gru": RecurrentModel,
    "tcn": TCNModel,
    "transformer": TransformerModel,
}


def build_model(cfg, n_features: int):
    name = str(cfg.model.name).lower()
    if name not in _REGISTRY:
        raise ValueError(f"unknown model '{name}'; choose from {sorted(_REGISTRY)}")
    kwargs = cfg.model.to_dict()
    kwargs.pop("name", None)
    kwargs["window"] = int(cfg.data.window)
    if name in ("lstm", "gru"):
        kwargs["cell"] = name
    return _REGISTRY[name](n_features=n_features, **kwargs)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
