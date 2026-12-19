"""Synchronized multi-timeframe dataset preparation on the GPU (Phase 2).

The dataset for one pair is a :class:`MultiTimeframeStore` whose timeframes are
normalised with training-period statistics only, plus the valid anchor index
sets for the chronological train / validation / test splits.

Labels (multi-horizon forward log returns and validity masks) are attached
in :meth:`MTFDataset.gather_batch` using the raw closes kept on the GPU by
:class:`TimeframeStore`.  Direction labels and triple-barrier variants are
derived from these returns in Phase 3 code.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..data.ingestion import load_market
from ..data.synchronization import interval_seconds
from ..env import require_cuda
from .labels import forward_returns_bps
from .store import MultiTimeframeStore, TimeframeStore, build_timeframe_store
from .trade import trade_settings, triple_barrier_outcomes

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _epoch_iso(sec: int) -> str:
    return str(pd.Timestamp(int(sec), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M UTC"))


def session_features(tau: torch.Tensor) -> torch.Tensor:
    """Cyclical UTC time-of-day and weekday features ``(B, 4)`` from epoch sec.

    Features are causal: they depend only on the decision timestamp ``tau``
    (bar close), never on future bars.
    """
    tau = tau.to(dtype=torch.long)
    sec_day = torch.remainder(tau, 86400).to(torch.float32)
    day_frac = sec_day / 86400.0
    days = torch.div(tau, 86400, rounding_mode="floor")
    # 1970-01-01 was a Thursday; Monday=0 -> +3.
    dow = torch.remainder(days + 3, 7).to(torch.float32) / 7.0
    two_pi = 2.0 * math.pi
    return torch.stack(
        [
            torch.sin(two_pi * day_frac),
            torch.cos(two_pi * day_frac),
            torch.sin(two_pi * dow),
            torch.cos(two_pi * dow),
        ],
        dim=-1,
    ).to(torch.float32).contiguous()


@dataclass
class MTFDataset:
    pair: str
    anchor: str
    source: str
    store: MultiTimeframeStore
    anchor_bar_ts: torch.Tensor            # (T,) int64 CUDA
    decision_tau: torch.Tensor             # (T,) int64 CUDA
    train_end_tau: int
    split_ranges: dict[str, tuple[int, int]]   # anchor row ranges [lo, hi)
    split_anchors: dict[str, torch.Tensor]     # valid anchor bar indices per split
    embargo_sec: int
    split_info: dict[str, dict] = field(default_factory=dict)
    seconds: float = 0.0
    horizons: dict[str, list[int]] = field(default_factory=dict)
    trade_cfg: dict = field(default_factory=dict)
    non_overlap_anchors: dict[str, torch.Tensor] = field(default_factory=dict)
    non_overlap_stride: int = 1
    pair_id: int = 0                      # model embedding index (pooled checkpoints)

    @property
    def timeframes(self) -> list[str]:
        return list(self.store.timeframes)

    @property
    def lookbacks(self) -> dict[str, int]:
        return dict(self.store.lookbacks)

    @property
    def anchor_rows(self) -> int:
        return int(self.anchor_bar_ts.numel())

    @property
    def pairs(self) -> list[str]:
        return [self.pair]

    @property
    def feature_names(self) -> list[str]:
        return list(self.store.timeframes[self.anchor].feature_names)

    @property
    def device(self) -> torch.device:
        return self.decision_tau.device

    @property
    def anchor_duration_sec(self) -> int:
        return int(self.store.timeframes[self.anchor].duration_sec)

    def is_non_overlapping(self, split: str, anchors: torch.Tensor) -> torch.Tensor:
        """True for anchors in the fixed non-overlapping subset of ``split``."""
        pool = self.non_overlap_anchors.get(split)
        if pool is None or pool.numel() == 0:
            return torch.zeros_like(anchors, dtype=torch.bool)
        a = anchors.to(device=pool.device, dtype=torch.long)
        # Pool tensors are chronological/sorted; membership via searchsorted
        # avoids a large (N x pool) mask on GPU.
        idx = torch.searchsorted(pool, a).clamp_max(int(pool.numel()) - 1)
        return pool[idx] == a

    def summary(self) -> dict:
        return {
            "task": "multi-timeframe synchronized feature dataset (Phases 1-2)",
            "pair": self.pair,
            "anchor": self.anchor,
            "source": self.source,
            "anchor_rows": self.anchor_rows,
            "timeframes": self.timeframes,
            "lookbacks": self.lookbacks,
            "samples_per_split": {k: int(v.numel()) for k, v in self.split_anchors.items()},
            "splits": self.split_info,
            "embargo_sec": int(self.embargo_sec),
            "train_end_utc": _epoch_iso(self.train_end_tau),
            "trade": dict(self.trade_cfg),
            "store": self.store.meta(),
        }

    def batch_anchors(self, split: str, batch_size: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Random anchor bar indices for one optimisation/evaluation batch."""
        pool = self.split_anchors[split]
        if pool.numel() == 0:
            raise ValueError(f"split '{split}' has no valid anchors")
        n = min(int(batch_size), int(pool.numel()))
        pos = torch.randint(0, int(pool.numel()), (n,), device=pool.device, generator=generator)
        return pool[pos]

    def get_batch(self, split: str, batch_size: int, generator: torch.Generator | None = None) -> dict:
        """Synchronized per-timeframe windows for a random batch of anchors."""
        anchor_idx = self.batch_anchors(split, batch_size, generator)
        windows, asof, tau = self.store.gather_sample(anchor_idx)
        return {"anchor_idx": anchor_idx, "tau": tau, "asof": asof, "windows": windows,
                "pair_id": torch.zeros_like(anchor_idx), "session": session_features(tau)}

    def _gather_labels_from_tau(
        self, anchor_idx: torch.Tensor, tau: torch.Tensor, *, with_trade: bool | None = None
    ) -> dict:
        dev = tau.device
        out: dict = {
            "anchor_idx": anchor_idx,
            "tau": tau,
            "pair_id": torch.zeros_like(anchor_idx, dtype=torch.long),
        }
        labels: dict[str, torch.Tensor] = {}
        valid: dict[str, torch.Tensor] = {}
        for tf, s in self.store.timeframes.items():
            if s.close is None:
                raise RuntimeError(f"{tf}: store has no close prices; cannot compute labels")
            asof = s.asof_indices(tau)
            hor = self.horizons.get(tf) or [1, 3, 6, 12, 24]
            rets, ok = forward_returns_bps(s.close, asof, hor)
            labels[tf] = rets
            valid[tf] = ok
        out["labels"] = labels
        out["valid"] = valid
        tset = self.trade_cfg or {}
        use_trade = bool(tset.get("enabled")) if with_trade is None else bool(with_trade)
        if use_trade:
            st = self.store.timeframes[self.anchor]
            if st.high is None or st.low is None or st.close is None:
                raise RuntimeError(f"{self.anchor}: store has no high/low/close; cannot compute trade labels")
            asof_anchor = st.asof_indices(tau)
            out["trade"] = triple_barrier_outcomes(
                st.high,
                st.low,
                st.close,
                asof_anchor,
                horizon=int(tset["horizon_candles"]),
                tp_bps=float(tset["tp_bps"]),
                sl_bps=float(tset["sl_bps"]),
            )
        return out

    def gather_labels(self, anchor_idx: torch.Tensor, *, with_trade: bool | None = None) -> dict:
        """Forward-return labels, validity masks and optional TP/SL trade labels."""
        dev = self.decision_tau.device
        anchor_idx = anchor_idx.to(dev, dtype=torch.long)
        tau = self.decision_tau[anchor_idx]
        return self._gather_labels_from_tau(anchor_idx, tau, with_trade=with_trade)

    def sample_anchors(
        self,
        split: str,
        n: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Deterministic (without replacement) subset of ``n`` valid split anchors.

        If ``n`` is at least the split size, the full split is returned in
        chronological order.  Used for per-epoch training subsets and for
        reproducible validation/test samples.
        """
        pool = self.split_anchors[split]
        total = int(pool.numel())
        if total == 0:
            raise ValueError(f"split '{split}' has no valid anchors")
        n = int(n)
        if n <= 0:
            raise ValueError("n must be >= 1")
        if n >= total:
            return pool.clone()
        if generator is None:
            generator = torch.Generator(device=pool.device)
            generator.manual_seed(int(seed if seed is not None else 0))
        perm = torch.randperm(total, device=pool.device, generator=generator)[:n]
        return pool[perm.sort().values].contiguous()

    def gather_batch(self, anchor_idx: torch.Tensor, *, with_labels: bool = True) -> dict:
        """Gather synchronized windows and (optionally) forward-return labels.

        ``labels[tf]`` is ``(B, H_tf)`` forward cumulative log returns in bps;
        ``valid[tf]`` is ``(B, H_tf)`` bool, False where the future candle is
        not available yet.
        """
        dev = self.decision_tau.device
        anchor_idx = anchor_idx.to(dev, dtype=torch.long)
        windows, asof, tau = self.store.gather_sample(anchor_idx)
        out: dict = {
            "anchor_idx": anchor_idx,
            "tau": tau,
            "asof": asof,
            "windows": windows,
            "pair_id": torch.full_like(anchor_idx, int(self.pair_id), dtype=torch.long),
            "session": session_features(tau),
        }
        if with_labels:
            lab = self._gather_labels_from_tau(anchor_idx, tau)
            out["labels"] = lab["labels"]
            out["valid"] = lab["valid"]
            if "trade" in lab:
                out["trade"] = lab["trade"]
        return out


def prepare_mtf_dataset(
    cfg,
    pair: str | None = None,
    timeframes: list[str] | None = None,
    anchor: str | None = None,
    *,
    verbose: bool = True,
) -> MTFDataset:
    """Load, clean, featurise, normalise and split all timeframes for one pair."""
    t0 = time.time()
    dev = require_cuda()
    pair = (pair or cfg.mtf.pairs[0]).upper()
    tfs = [str(t) for t in (timeframes or cfg.mtf.timeframes)]
    anchor = str(anchor or cfg.mtf.get("anchor", "1m"))
    if anchor not in tfs:
        raise ValueError(f"anchor {anchor!r} must be one of timeframes {tfs}")
    source = str(cfg.data.get("source", "dukascopy"))
    blocks = tuple(str(b) for b in cfg.mtf.get("feature_blocks", ["technical", "price_action", "market_structure", "volatility"]))
    lookbacks = {tf: int(cfg.mtf.lookbacks[tf]) for tf in tfs}
    tset = trade_settings(cfg)
    fd_raw = str(cfg.mtf.get("feature_dtype", "float32")).lower()
    feature_dtype = {
        "float32": torch.float32, "fp32": torch.float32,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
        "float16": torch.float16, "fp16": torch.float16,
    }.get(fd_raw)
    if feature_dtype is None:
        raise ValueError(f"mtf.feature_dtype must be float32/bf16/float16, got {fd_raw!r}")

    # ---- split fractions must sum to 1 -------------------------------------
    fr = cfg.mtf.splits
    tr_f, va_f, te_f = float(fr["train"]), float(fr["val"]), float(fr["test"])
    if abs(tr_f + va_f + te_f - 1.0) > 1e-6 or min(tr_f, va_f, te_f) <= 0:
        raise ValueError(f"mtf.splits must be positive and sum to 1, got {tr_f}+{va_f}+{te_f}")
    embargo_sec = int(round(float(cfg.mtf.get("embargo_days", 0.0)) * 86400.0))
    fh = cfg.mtf.get("forecast_horizons", {}) or {}
    horizons: dict[str, list[int]] = {}
    for tf in tfs:
        hs = fh.get(tf) if hasattr(fh, "get") else None
        hs = list(hs) if hs else [1, 3, 6, 12, 24]
        if any(int(h) < 1 for h in hs) or len(hs) == 0:
            raise ValueError(f"mtf.forecast_horizons.{tf} must be positive integers, got {hs!r}")
        horizons[tf] = [int(h) for h in hs]

    # ---- anchor timestamp range + training cutoff --------------------------
    # The anchor frame is read here only to derive its decision clock and the
    # training cutoff; features are built below inside build_timeframe_store.
    anchor_loaded = load_market(pair, anchor, source, clean=True, compute_hash=False)
    anchor_open = _anchor_epoch(anchor_loaded.df["timestamp"])
    anchor_avail = anchor_open + int(interval_seconds(anchor))
    T_a = int(anchor_open.numel())
    a = int(T_a * tr_f)
    b = int(T_a * (tr_f + va_f))
    if a < 2 or b <= a or T_a <= b:
        raise ValueError(f"split fractions produce empty segments for T={T_a} anchor rows")
    train_end_tau = int(anchor_avail[a - 1].item())

    # ---- build per-timeframe GPU feature stores (train-only normalisation) --
    stores: dict[str, TimeframeStore] = {}
    for tf in tfs:
        store, _ = build_timeframe_store(
            pair,
            tf,
            source=source,
            blocks=blocks,
            train_cutoff_epoch=train_end_tau,
            device=dev,
            feature_dtype=feature_dtype,
        )
        stores[tf] = store

    store_all = MultiTimeframeStore(pair=pair, anchor=anchor, timeframes=stores, lookbacks=lookbacks)
    decision_tau = anchor_avail.to(dev)

    # ---- chronological ranges + embargo purge -------------------------------
    gap_tau_va = int(decision_tau[a - 1].item()) + embargo_sec
    gap_tau_te = int(decision_tau[b - 1].item()) + embargo_sec

    ranges = {"train": (0, a), "val": (a, b), "test": (b, T_a)}
    split_anchors: dict[str, torch.Tensor] = {}
    split_info: dict[str, dict] = {}
    min_valid_tau = int(store_all.earliest_valid_epoch())
    for name, (lo, hi) in ranges.items():
        rows = torch.arange(lo, hi, device=dev, dtype=torch.long)
        tau = decision_tau[rows]
        keep = tau >= min_valid_tau
        if name == "val":
            keep = keep & (tau >= gap_tau_va)
        elif name == "test":
            keep = keep & (tau >= gap_tau_te)
        # Verify the full lookback exists for every timeframe (defensive).
        if keep.any():
            keep2 = store_all.valid_anchor_mask(rows)
            keep = keep & keep2
        sel = rows[keep]
        if sel.numel() == 0:
            raise ValueError(
                f"split '{name}' has no valid synchronized anchors (rows {lo}:{hi}, lookbacks={lookbacks}, "
                f"embargo_days={cfg.mtf.get('embargo_days', 0.0)}). Use longer history or smaller lookbacks."
            )
        split_anchors[name] = sel.contiguous()
        first_tau = int(decision_tau[int(sel[0])].item())
        last_tau = int(decision_tau[int(sel[-1])].item())
        split_info[name] = {
            "row_range": [int(lo), int(hi)],
            "rows": int(hi - lo),
            "anchors": int(sel.numel()),
            "first_decision_utc": _epoch_iso(first_tau),
            "last_decision_utc": _epoch_iso(last_tau),
        }

    # Fixed non-overlapping evaluation subsets: step through each split's
    # chronological valid anchors (rank stride >= label horizon in bars).
    direction_h = int(cfg.mtf.train.get("direction_horizon", 1))
    trade_h = int(tset["horizon_candles"]) if tset.get("enabled") else 1
    non_overlap_stride = max(1, direction_h, trade_h)
    non_overlap_anchors = {
        name: sel[::non_overlap_stride].contiguous()
        for name, sel in split_anchors.items()
    }

    ds = MTFDataset(
        pair=pair,
        anchor=anchor,
        source=source,
        store=store_all,
        anchor_bar_ts=anchor_open.to(dev),
        decision_tau=decision_tau,
        train_end_tau=train_end_tau,
        split_ranges=ranges,
        split_anchors=split_anchors,
        embargo_sec=embargo_sec,
        split_info=split_info,
        seconds=time.time() - t0,
        horizons=horizons,
        trade_cfg=tset,
        non_overlap_anchors=non_overlap_anchors,
        non_overlap_stride=non_overlap_stride,
    )

    if verbose:
        print(
            f"[mtf] {pair} anchor={anchor} tfs={tfs} anchor_rows={T_a} "
            f"features={ {tf: stores[tf].n_features for tf in tfs} } "
            f"feat_dtype={str(feature_dtype).replace('torch.', '')} ({ds.seconds:.1f}s)"
        )
        for name, info in split_info.items():
            print(
                f"      {name:5s}: {info['anchors']:7d} anchors  "
                f"{info['first_decision_utc']} .. {info['last_decision_utc']}  "
                f"non-overlap={int(non_overlap_anchors[name].numel()):,}"
            )
        if tset["enabled"]:
            print(
                f"      trade: TP +{tset['tp_bps']:.2f} / SL -{tset['sl_bps']:.2f} bps over "
                f"{tset['horizon_candles']} x {anchor} candles; round-trip cost {tset['cost_bps']:.2f} bps"
            )
    return ds


class MultiPairMTFDataset:
    """Pooled GPU dataset over several single-pair :class:`MTFDataset` objects.

    Anchors are encoded as ``pair_index * offset + local_anchor_index`` so the
    pooled split tensors, sampling and evaluation loops work exactly like the
    single-pair dataset.  Each pair keeps its own chronological splits,
    train-only normalisation and embargo; batches carry ``pair_id`` (for the
    model's pair embedding) and cyclical UTC session features.
    """

    def __init__(self, datasets: list[MTFDataset], pair_ids: list[int] | None = None):
        if not datasets:
            raise ValueError("MultiPairMTFDataset requires at least one pair dataset")
        self.datasets = list(datasets)
        self.pairs = [str(d.pair).upper() for d in self.datasets]
        if len(set(self.pairs)) != len(self.pairs):
            raise ValueError(f"duplicate pairs in MultiPairMTFDataset: {self.pairs}")
        if pair_ids is None:
            self.pair_ids = list(range(len(self.datasets)))
        else:
            self.pair_ids = [int(i) for i in pair_ids]
            if len(self.pair_ids) != len(self.datasets) or min(self.pair_ids) < 0:
                raise ValueError(f"pair_ids must be {len(self.datasets)} non-negative ints, got {pair_ids!r}")
            if len(set(self.pair_ids)) != len(self.pair_ids):
                raise ValueError(f"duplicate pair_ids in MultiPairMTFDataset: {self.pair_ids}")
        self._pair_id_lut = torch.tensor(self.pair_ids, dtype=torch.long)
        first = self.datasets[0]
        self.pair = "MULTI"
        self.anchor = str(first.anchor)
        self.source = str(first.source)
        self.timeframes = list(first.timeframes)
        self.lookbacks = dict(first.lookbacks)
        self.horizons = {tf: list(first.horizons[tf]) for tf in self.timeframes}
        self.trade_cfg = dict(first.trade_cfg)
        self.embargo_sec = int(first.embargo_sec)
        self.train_end_tau = int(first.train_end_tau)
        self.seconds = float(sum(d.seconds for d in self.datasets))
        self.non_overlap_stride = int(first.non_overlap_stride)
        self.offset = int(max(d.anchor_rows for d in self.datasets)) + 1

        first_feats = list(first.feature_names)
        for d in self.datasets:
            if d.anchor != self.anchor or list(d.timeframes) != self.timeframes:
                raise ValueError("all pair datasets must share anchor and timeframes")
            if dict(d.lookbacks) != self.lookbacks or d.horizons != self.horizons:
                raise ValueError("all pair datasets must share lookbacks and horizons")
            if list(d.feature_names) != first_feats:
                raise ValueError("all pair datasets must share identical feature names")
            if bool((d.trade_cfg or {}).get("enabled")) != bool((self.trade_cfg or {}).get("enabled")):
                raise ValueError("all pair datasets must share trade-head enabled state")

        self.feature_names = first_feats
        self.split_anchors: dict[str, torch.Tensor] = {}
        self.non_overlap_anchors: dict[str, torch.Tensor] = {}
        self.per_pair_split_counts: dict[str, dict[str, int]] = {}
        self.split_info: dict[str, dict] = {}
        for split in ("train", "val", "test"):
            flat_parts, nonflat_parts = [], []
            counts: dict[str, int] = {}
            per_pair_info: dict[str, dict] = {}
            firsts, lasts = [], []
            rows_total = 0
            for pid, d in enumerate(self.datasets):
                a = d.split_anchors[split]
                na = d.non_overlap_anchors.get(split, a[:: self.non_overlap_stride])
                flat_parts.append(a + pid * self.offset)
                nonflat_parts.append(na + pid * self.offset)
                counts[d.pair] = int(a.numel())
                info = dict(d.split_info.get(split, {}) or {})
                per_pair_info[d.pair] = info
                rows_total += int(info.get("rows", 0))
                if info.get("first_decision_utc"):
                    firsts.append(info["first_decision_utc"])
                if info.get("last_decision_utc"):
                    lasts.append(info["last_decision_utc"])
            self.split_anchors[split] = torch.cat(flat_parts).contiguous()
            self.non_overlap_anchors[split] = torch.cat(nonflat_parts).contiguous()
            self.per_pair_split_counts[split] = counts
            self.split_info[split] = {
                "pairs": per_pair_info,
                "rows": int(rows_total),
                "anchors": int(self.split_anchors[split].numel()),
                "non_overlap_anchors": int(self.non_overlap_anchors[split].numel()),
                "first_decision_utc": min(firsts) if firsts else "",
                "last_decision_utc": max(lasts) if lasts else "",
            }

    @property
    def anchor_rows(self) -> int:
        return int(sum(d.anchor_rows for d in self.datasets))

    @property
    def device(self) -> torch.device:
        return self.datasets[0].device

    @property
    def anchor_duration_sec(self) -> int:
        return int(self.datasets[0].anchor_duration_sec)

    def summary(self) -> dict:
        return {
            "task": "multi-pair synchronized feature dataset",
            "pair": self.pair,
            "pairs": list(self.pairs),
            "anchor": self.anchor,
            "source": self.source,
            "anchor_rows": self.anchor_rows,
            "timeframes": list(self.timeframes),
            "lookbacks": dict(self.lookbacks),
            "samples_per_split": {k: int(v.numel()) for k, v in self.split_anchors.items()},
            "per_pair_split_counts": self.per_pair_split_counts,
            "pair_ids": list(self.pair_ids),
            "non_overlap_stride": int(self.non_overlap_stride),
            "splits": self.split_info,
            "embargo_sec": int(self.embargo_sec),
        }

    def is_non_overlapping(self, split: str, anchors: torch.Tensor) -> torch.Tensor:
        pool = self.non_overlap_anchors.get(split)
        if pool is None or pool.numel() == 0:
            return torch.zeros_like(anchors, dtype=torch.bool)
        a = anchors.to(device=pool.device, dtype=torch.long)
        idx = torch.searchsorted(pool, a).clamp_max(int(pool.numel()) - 1)
        return pool[idx] == a

    def _map_pids(self, pid: torch.Tensor) -> torch.Tensor:
        return self._pair_id_lut.to(device=pid.device)[pid]

    def _decode(self, anchors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gids = anchors.to(self.device, dtype=torch.long)
        pid = torch.div(gids, int(self.offset), rounding_mode="floor")
        local = torch.remainder(gids, int(self.offset))
        return gids, pid, local

    def sample_anchors(
        self,
        split: str,
        n: int,
        *,
        seed: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        pool = self.split_anchors[split]
        total = int(pool.numel())
        if total == 0:
            raise ValueError(f"split '{split}' has no valid anchors")
        n = int(n)
        if n <= 0:
            raise ValueError("n must be >= 1")
        if n >= total:
            return pool.clone()
        if generator is None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(int(seed if seed is not None else 0))
        perm = torch.randperm(total, device=self.device, generator=generator)[:n]
        return pool[perm.sort().values].contiguous()

    def gather_labels(self, anchor_idx: torch.Tensor, *, with_trade: bool | None = None) -> dict:
        gids, pid, local = self._decode(anchor_idx)
        parts: list[tuple[torch.Tensor, dict]] = []
        order_parts: list[torch.Tensor] = []
        for p, d in enumerate(self.datasets):
            sel = (pid == p).nonzero(as_tuple=False).squeeze(1)
            if sel.numel() == 0:
                continue
            parts.append((sel, d.gather_labels(local[sel], with_trade=with_trade)))
            order_parts.append(sel)
        if not parts:
            raise ValueError("empty anchor batch")
        inv = torch.argsort(torch.cat(order_parts))

        def merge_tensor(key: str) -> torch.Tensor:
            return torch.cat([sub[key] for _, sub in parts], dim=0)[inv]

        out: dict = {
            "anchor_idx": gids,
            "tau": merge_tensor("tau"),
            "pair_id": self._map_pids(pid),
            "labels": {},
            "valid": {},
        }
        for tf in self.timeframes:
            out["labels"][tf] = torch.cat([sub["labels"][tf] for _, sub in parts], dim=0)[inv]
            out["valid"][tf] = torch.cat([sub["valid"][tf] for _, sub in parts], dim=0)[inv]
        if all("trade" in sub for _, sub in parts):
            keys = list(parts[0][1]["trade"].keys())
            out["trade"] = {
                k: torch.cat([sub["trade"][k] for _, sub in parts], dim=0)[inv]
                for k in keys
            }
        return out

    def gather_batch(self, anchor_idx: torch.Tensor, *, with_labels: bool = True) -> dict:
        gids, pid, local = self._decode(anchor_idx)
        parts: list[tuple[torch.Tensor, dict]] = []
        order_parts: list[torch.Tensor] = []
        for p, d in enumerate(self.datasets):
            sel = (pid == p).nonzero(as_tuple=False).squeeze(1)
            if sel.numel() == 0:
                continue
            parts.append((sel, d.gather_batch(local[sel], with_labels=with_labels)))
            order_parts.append(sel)
        if not parts:
            raise ValueError("empty anchor batch")
        inv = torch.argsort(torch.cat(order_parts))

        def merge_dict(key: str) -> dict[str, torch.Tensor]:
            return {
                tf: torch.cat([sub[key][tf] for _, sub in parts], dim=0)[inv]
                for tf in self.timeframes
            }

        tau = torch.cat([sub["tau"] for _, sub in parts], dim=0)[inv]
        out: dict = {
            "anchor_idx": gids,
            "tau": tau,
            "asof": merge_dict("asof"),
            "windows": merge_dict("windows"),
            "pair_id": self._map_pids(pid),
            "session": session_features(tau),
        }
        if with_labels:
            out["labels"] = merge_dict("labels")
            out["valid"] = merge_dict("valid")
            if all("trade" in sub for _, sub in parts):
                keys = list(parts[0][1]["trade"].keys())
                out["trade"] = {
                    k: torch.cat([sub["trade"][k] for _, sub in parts], dim=0)[inv]
                    for k in keys
                }
        return out

    def get_batch(self, split: str, batch_size: int, generator: torch.Generator | None = None) -> dict:
        anchors = self.sample_anchors(split, min(int(batch_size), int(self.split_anchors[split].numel())),
                                      generator=generator)
        return self.gather_batch(anchors)


def prepare_dataset(
    cfg,
    pairs: str | list[str] | tuple[str, ...] | None = None,
    *,
    pair_ids: list[int] | None = None,
    verbose: bool = True,
) -> MTFDataset | MultiPairMTFDataset:
    """Prepare a single-pair or pooled multi-pair dataset from ``cfg``.

    ``pair_ids`` optionally maps each selected pair to its model embedding
    index (used by step3 when evaluating a subset of pooled checkpoint pairs).
    """
    if pairs is None:
        plist = [str(p).upper() for p in cfg.mtf.pairs]
    elif isinstance(pairs, str):
        plist = [pairs.upper()]
    else:
        plist = [str(p).upper() for p in pairs]
    if not plist:
        raise ValueError("at least one pair is required")
    ids = list(range(len(plist))) if pair_ids is None else [int(i) for i in pair_ids]
    if len(ids) != len(plist):
        raise ValueError(f"pair_ids length {len(ids)} != pairs length {len(plist)}")
    if len(plist) == 1:
        ds = prepare_mtf_dataset(cfg, pair=plist[0], verbose=verbose)
        ds.pair_id = ids[0]
        return ds
    datasets = [prepare_mtf_dataset(cfg, pair=p, verbose=verbose) for p in plist]
    ds = MultiPairMTFDataset(datasets, pair_ids=ids)
    if verbose:
        print(
            f"[mtf] multi-pair pooled {len(ds.pairs)} pairs: {', '.join(ds.pairs)} | "
            f"train={int(ds.split_anchors['train'].numel()):,} "
            f"val={int(ds.split_anchors['val'].numel()):,} "
            f"test={int(ds.split_anchors['test'].numel()):,} anchors total "
            f"({ds.seconds:.1f}s)"
        )
    return ds


def _anchor_epoch(ts: pd.Series) -> torch.Tensor:
    arr = np.asarray(pd.to_datetime(ts).to_numpy(dtype="datetime64[s]"), dtype="int64")
    return torch.from_numpy(arr.copy())
