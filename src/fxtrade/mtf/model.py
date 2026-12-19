"""Custom multi-timeframe Transformer with learned pattern experts and learned gating.

Input
-----
For each of the six timeframes ``tf`` the model receives the normalized
feature window ``(B, L_tf, F)`` produced by the Phase 2 GPU stores.  Every bar
in these windows is a *completed* candle (``available_at <= decision_time``),
so the network itself needs no masking for look-ahead: the information-set
guarantee is enforced upstream and tested in ``tests/test_mtf.py``.

Architecture
------------
1. **Per-timeframe patch tokenizer.** Each window is split into
   ``tokens_per_tf`` contiguous patches (lookback is power-of-two and divisible
   by the patch length: 2048/64, 1024/32, 512/16, 512/16, 256/8, 128/4 -> 32
   tokens per timeframe, 192 tokens total).  Each patch is linearly projected
   to ``d_model``, plus a shared within-timeframe positional embedding and a
   timeframe embedding.
2. **Cross-timeframe Transformer encoder.** Standard pre-LN Transformer layers
   attend jointly over all timeframe tokens, learning cross-timeframe
   interactions (e.g. a 1m breakout conditioned on the completed 4h trend).
3. **Shared representation.** Mean-pooled encoder output ``h`` plus the mean
   token of each timeframe.
4. **Learned pattern experts + learned MoE gate.** ``n_experts`` identical
   expert MLPs consume the pooled causal feature window across timeframes.
   They have no hardcoded technical-indicator identities; each starts from a
   different random initialisation and the context-dependent softmax gate
   over ``h`` learns to route and differentiate the experts during training.
5. **Heads.** For each timeframe and each horizon (own-timeframe candles) a
   quantile head outputs P10/P50/P90 forward cumulative log returns in bps
   (sorted to enforce monotonic quantiles).  A binary direction head outputs
   2-class (SELL / BUY) logits on the anchor timeframe.  There is no HOLD
   class or abstention output.

Everything runs on CUDA; there is no CPU fallback.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn


class MultiTimeframeTransformer(nn.Module):
    def __init__(
        self,
        *,
        timeframes: Sequence[str],
        lookbacks: Mapping[str, int],
        horizons: Mapping[str, Sequence[int]],
        feature_names: Sequence[str],
        anchor: str = "1m",
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_dim: int = 256,
        dropout: float = 0.1,
        tokens_per_tf: int = 32,
        expert_hidden: int = 128,
        n_experts: int = 7,
        trade_head: bool = False,
        direction_classes: int = 2,
        n_pairs: int = 1,
        use_session: bool = False,
    ) -> None:
        super().__init__()
        self.timeframes = [str(tf) for tf in timeframes]
        if not self.timeframes:
            raise ValueError("at least one timeframe is required")
        if anchor not in self.timeframes:
            raise ValueError(f"anchor {anchor!r} not in timeframes {self.timeframes}")
        self.anchor = str(anchor)
        self.lookbacks = {tf: int(lookbacks[tf]) for tf in self.timeframes}
        self.horizons = {tf: [int(h) for h in horizons[tf]] for tf in self.timeframes}
        self.feature_names = [str(n) for n in feature_names]
        self.n_features = len(self.feature_names)
        if tokens_per_tf < 1:
            raise ValueError("tokens_per_tf must be >= 1")
        self.d_model = int(d_model)
        self.tokens_per_tf = int(tokens_per_tf)
        self._n_heads = int(n_heads)
        self._n_layers = int(n_layers)
        self._ff_dim = int(ff_dim)
        self._dropout = float(dropout)
        self._expert_hidden = int(expert_hidden)
        self.use_trade_head = bool(trade_head)
        self.direction_classes = int(direction_classes)
        if self.direction_classes != 2:
            raise ValueError(
                f"direction_classes must be 2 (SELL/BUY); HOLD is not supported, got {self.direction_classes}"
            )
        self._n_experts = int(n_experts)
        if self._n_experts < 1:
            raise ValueError(f"n_experts must be >= 1, got {self._n_experts}")
        self.n_pairs = int(n_pairs)
        if self.n_pairs < 1:
            raise ValueError(f"n_pairs must be >= 1, got {self.n_pairs}")
        self.use_session = bool(use_session)

        if self.d_model % self._n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self._n_heads}")
        # ---- patch geometry per timeframe --------------------------------
        self.patch_len: dict[str, int] = {}
        self.n_tokens: dict[str, int] = {}
        for tf in self.timeframes:
            L = self.lookbacks[tf]
            if L < tokens_per_tf:
                p = 1
                nt = L
            else:
                p = max(1, L // tokens_per_tf)
                nt = L // p
            self.patch_len[tf] = int(p)
            self.n_tokens[tf] = int(nt)
        self.total_tokens = sum(self.n_tokens.values())
        self.max_tokens = max(self.n_tokens.values())

        # ---- per-timeframe patch projections -----------------------------
        self.patch_proj = nn.ModuleDict(
            {
                tf: nn.Linear(self.patch_len[tf] * self.n_features, d_model)
                for tf in self.timeframes
            }
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, self.max_tokens, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.tf_emb = nn.Embedding(len(self.timeframes), d_model)
        # Optional pooled-dataset conditioning: pair identity embedding and
        # causal UTC session features (time-of-day / weekday).  Kept absent for
        # legacy single-pair checkpoints so their state_dict still loads.
        self.pair_emb = nn.Embedding(self.n_pairs, d_model) if self.n_pairs > 1 else None
        if self.pair_emb is not None:
            nn.init.normal_(self.pair_emb.weight, mean=0.0, std=0.02)
        self.session_proj = nn.Linear(4, d_model) if self.use_session else None
        if self.session_proj is not None:
            nn.init.normal_(self.session_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.session_proj.bias)

        # ---- cross-timeframe Transformer encoder -------------------------
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=int(n_heads),
            dim_feedforward=int(ff_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(n_layers), enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        # ---- learned pattern experts (no hardcoded indicator identities) --
        # Every expert consumes the full pooled causal feature window; experts
        # differ only by random initialisation and by what the learned gate
        # routes to them during training.
        n_tf = len(self.timeframes)
        expert_in = self.n_features * 2 * n_tf
        self.expert_names: list[str] = [f"pattern_expert_{i}" for i in range(self._n_experts)]
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(expert_in),
                    nn.Linear(expert_in, int(expert_hidden)),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(int(expert_hidden), d_model),
                    nn.GELU(),
                )
                for _ in range(self._n_experts)
            ]
        )
        self.n_experts = len(self.experts)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.n_experts),
        )
        self.fuse_norm = nn.LayerNorm(d_model)

        # ---- probabilistic heads ------------------------------------------
        self.n_quantiles = 3
        self.tf_heads = nn.ModuleDict(
            {
                tf: nn.Sequential(
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(d_model, len(self.horizons[tf]) * self.n_quantiles),
                )
                for tf in self.timeframes
            }
        )
        self.dir_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_model, self.direction_classes),
        )
        # Start near the zero-forecast baseline for stable optimisation.
        for tf in self.timeframes:
            last = self.tf_heads[tf][-1]
            assert isinstance(last, nn.Linear)
            nn.init.normal_(last.weight, mean=0.0, std=0.01)
            nn.init.zeros_(last.bias)
        last_dir = self.dir_head[-1]
        assert isinstance(last_dir, nn.Linear)
        nn.init.normal_(last_dir.weight, mean=0.0, std=0.01)
        nn.init.zeros_(last_dir.bias)

        # ---- optional TP/SL trade heads ----------------------------------
        # Predict (a) triple-barrier outcome logits for LONG/SHORT brackets:
        # SL_FIRST / TIMEOUT / TP_FIRST, and (b) TP/SL excursion distances in
        # bps (LONG/SHORT x TP,SL) through a softplus to keep them positive.
        if self.use_trade_head:
            self.trade_trunk = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            self.trade_outcome = nn.Linear(d_model, 2 * 3)
            self.trade_level = nn.Linear(d_model, 2 * 2)
            nn.init.normal_(self.trade_outcome.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.trade_outcome.bias)
            nn.init.normal_(self.trade_level.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.trade_level.bias)

    # ------------------------------------------------------------------ #
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_kwargs(self) -> dict:
        """Constructor arguments needed to rebuild the model for test loading."""
        return {
            "timeframes": self.timeframes,
            "lookbacks": self.lookbacks,
            "horizons": self.horizons,
            "feature_names": self.feature_names,
            "anchor": self.anchor,
            "d_model": self.d_model,
            "n_heads": self._n_heads,
            "n_layers": self._n_layers,
            "ff_dim": self._ff_dim,
            "dropout": self._dropout,
            "tokens_per_tf": self.tokens_per_tf,
            "expert_hidden": self._expert_hidden,
            "n_experts": self.n_experts,
            "trade_head": self.use_trade_head,
            "direction_classes": self.direction_classes,
            "n_pairs": self.n_pairs,
            "use_session": self.use_session,
        }

    def _conditioning(
        self,
        B: int,
        pair_id: torch.Tensor | None,
        session: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor | int:
        cond: torch.Tensor | int = 0
        if self.pair_emb is not None:
            if pair_id is None:
                raise ValueError("pair_id is required when the model has pair embeddings")
            pid = pair_id.to(device=device, dtype=torch.long).reshape(-1)
            if int(pid.numel()) != B:
                raise ValueError(f"pair_id must have shape ({B},), got {tuple(pid.shape)}")
            if bool((pid < 0).any()) or bool((pid >= self.n_pairs).any()):
                raise ValueError(f"pair_id out of range [0, {self.n_pairs})")
            cond = self.pair_emb(pid)
        if self.session_proj is not None:
            if session is None:
                raise ValueError("session features are required when use_session is enabled")
            s = session.to(device=device, dtype=torch.float32)
            if tuple(s.shape) != (B, 4):
                raise ValueError(f"session must have shape ({B}, 4), got {tuple(s.shape)}")
            ses = self.session_proj(s)
            cond = ses if isinstance(cond, int) else cond + ses
        return cond

    def forward(
        self,
        windows: Mapping[str, torch.Tensor],
        pair_id: torch.Tensor | None = None,
        session: torch.Tensor | None = None,
    ) -> dict:
        tfs = self.timeframes
        missing = [tf for tf in tfs if tf not in windows]
        if missing:
            raise ValueError(f"missing timeframe windows: {missing}")
        B = int(windows[tfs[0]].shape[0])

        # 1) patch tokenisation per timeframe
        seq_parts = []
        for i, tf in enumerate(tfs):
            x = windows[tf]
            if x.dim() != 3 or int(x.shape[0]) != B or int(x.shape[2]) != self.n_features:
                raise ValueError(
                    f"{tf}: expected (B={B}, L, F={self.n_features}), got {tuple(x.shape)}"
                )
            L = int(x.shape[1])
            p = self.patch_len[tf]
            nt = self.n_tokens[tf]
            if L < nt * p:
                raise ValueError(f"{tf}: window length {L} shorter than required {nt * p}")
            x = x[:, L - nt * p :, :].reshape(B, nt, p * self.n_features)
            tok = self.patch_proj[tf](x)
            tok = tok + self.pos_emb[:, :nt, :] + self.tf_emb.weight[i].view(1, 1, -1)
            seq_parts.append(tok)
        seq = torch.cat(seq_parts, dim=1)                      # (B, total_tokens, d)

        # 2) cross-timeframe attention + 3) shared representation
        seq = self.final_norm(self.encoder(seq))
        h = seq.mean(dim=1)                                    # (B, d)
        cond = self._conditioning(B, pair_id, session, seq.device)
        if isinstance(cond, torch.Tensor):
            h = h + cond
        tf_h: dict[str, torch.Tensor] = {}
        offset = 0
        for tf in tfs:
            nt = self.n_tokens[tf]
            tf_h[tf] = seq[:, offset : offset + nt, :].mean(dim=1)
            offset += nt

        # 4) learned pattern experts pooled from the causal window features
        last = torch.stack([windows[tf][:, -1, :] for tf in tfs], dim=1)       # (B, n_tf, F)
        mean = torch.stack([windows[tf].mean(dim=1) for tf in tfs], dim=1)     # (B, n_tf, F)
        pool = torch.stack([mean, last], dim=2)                                # (B, n_tf, 2, F)
        pooled = pool.reshape(B, -1)
        expert_outs = [net(pooled) for net in self.experts]
        exp_stack = torch.stack(expert_outs, dim=1)            # (B, K, d)
        gate = torch.softmax(self.gate(h), dim=-1)             # (B, K)
        z = torch.einsum("bk,bkd->bd", gate, exp_stack)
        fused = self.fuse_norm(h + z)

        # 5) per-timeframe multi-horizon quantiles + anchor direction logits
        quantiles: dict[str, torch.Tensor] = {}
        for tf in tfs:
            raw = self.tf_heads[tf](fused + tf_h[tf])
            raw = raw.view(B, len(self.horizons[tf]), self.n_quantiles)
            quantiles[tf] = torch.sort(raw, dim=-1).values
        direction_logits = self.dir_head(fused + tf_h[self.anchor])
        out = {"quantiles": quantiles, "direction_logits": direction_logits, "gate": gate}
        if self.use_trade_head:
            zt = self.trade_trunk(fused + tf_h[self.anchor])
            out["trade_logits"] = self.trade_outcome(zt).view(B, 2, 3)
            out["trade_levels"] = F.softplus(self.trade_level(zt)).view(B, 2, 2)
        return out
