"""GPU multi-timeframe feature stores with point-in-time as-of indexing."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.cleaning import CleaningReport
from ..data.ingestion import LoadedMarket, load_market
from ..data.synchronization import INTERVAL_SECONDS, interval_seconds
from ..env import require_cuda
from ..features.feature_pipeline import DEFAULT_BLOCKS, extract_timeframe_features

OHLC = ("open", "high", "low", "close")


def _to_epoch_sec(series) -> torch.Tensor:
    arr = np.asarray(series.to_numpy(dtype="datetime64[s]"), dtype="int64")
    return torch.from_numpy(arr.copy())


@dataclass
class TimeframeStore:
    """Cleaned raw bars + GPU causal features for one pair and one timeframe.

    ``X`` is normalised with training-period statistics only.  ``avail`` holds
    the UTC epoch second at which each bar's close became known; as-of lookups
    use ``searchsorted(avail, tau, right=True) - 1`` so only completed bars are
    ever selected.
    """

    name: str
    pair: str
    source: str
    X: torch.Tensor                     # (T, F) float32 CUDA, normalised
    bar_ts: torch.Tensor                # (T,) int64 CUDA, bar open epoch sec
    avail: torch.Tensor                 # (T,) int64 CUDA, bar close epoch sec
    feature_names: list[str]
    norm_mean: torch.Tensor             # (F,) float32 CUDA (raw units)
    norm_std: torch.Tensor              # (F,) float32 CUDA (raw units)
    norm_rows: int
    clean_df: object = field(default=None, repr=False)  # keep for metadata only
    cleaning: CleaningReport | None = None
    source_path: str = ""
    raw_rows: int = 0
    # Price columns kept on GPU for causal label computation (optional so that
    # lightweight unit-test stores can omit them).
    high: torch.Tensor | None = None      # (T,) float32 CUDA raw price
    low: torch.Tensor | None = None       # (T,) float32 CUDA raw price
    close: torch.Tensor | None = None     # (T,) float32 CUDA raw price

    @property
    def rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def duration_sec(self) -> int:
        return interval_seconds(self.name)

    def asof_indices(self, tau_epoch: torch.Tensor) -> torch.Tensor:
        """Index of the latest bar with ``avail <= tau`` for every tau (-1 if none)."""
        if tau_epoch.device != self.avail.device:
            tau_epoch = tau_epoch.to(self.avail.device)
        idx = torch.searchsorted(self.avail, tau_epoch.contiguous(), right=True) - 1
        return idx

    def gather_windows(self, anchor_bar_idx: torch.Tensor, lookback: int, tau_epoch: torch.Tensor | None = None) -> torch.Tensor:
        """Gather ``(B, lookback, F)`` windows ending at the latest bar available at each tau.

        If ``tau_epoch`` is provided, each anchor's bar index is resolved through
        the as-of rule (point-in-time).  Otherwise ``anchor_bar_idx`` is used
        directly.  Windows that reach before the first bar are left-padded by
        repeating the earliest available bar (callers that need strict history
        should filter with :meth:`valid_anchor_mask`).
        """
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        if tau_epoch is not None:
            end_idx = self.asof_indices(tau_epoch)
        else:
            end_idx = anchor_bar_idx.to(self.avail.device)
        if (end_idx < 0).any():
            raise ValueError("as-of lookup produced no available bar for some anchors")
        offsets = torch.arange(-(lookback - 1), 1, device=end_idx.device, dtype=torch.long)
        rows = end_idx[:, None] + offsets[None, :]
        valid = rows >= 0
        safe = rows.clamp_min(0)
        w = self.X[safe]
        # Replace invalid leading positions with the first valid row of the window.
        first_valid = valid.to(torch.int64).argmax(dim=1)          # (B,)
        first_rows = w[torch.arange(w.shape[0], device=w.device), first_valid]  # (B, F)
        w = torch.where(valid.unsqueeze(-1), w, first_rows.unsqueeze(1))
        return w.contiguous()

    def meta(self) -> dict:
        return {
            "name": self.name,
            "pair": self.pair,
            "source": self.source,
            "source_path": self.source_path,
            "rows": self.rows,
            "raw_rows": self.raw_rows,
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "duration_sec": self.duration_sec,
            "norm_rows": self.norm_rows,
            "norm_mean": [float(v) for v in self.norm_mean.detach().cpu()],
            "norm_std": [float(v) for v in self.norm_std.detach().cpu()],
            "first_bar_utc": _epoch_to_iso(int(self.bar_ts[0].item())),
            "last_bar_utc": _epoch_to_iso(int(self.bar_ts[-1].item())),
            "cleaning": self.cleaning.to_dict() if self.cleaning is not None else None,
        }


def _epoch_to_iso(sec: int) -> str:
    import pandas as pd

    return str(pd.Timestamp(int(sec), unit="s", tz="UTC").tz_localize(None))


def build_timeframe_store(
    pair: str,
    timeframe: str,
    *,
    source: str = "dukascopy",
    blocks: tuple[str, ...] = DEFAULT_BLOCKS,
    train_cutoff_epoch: int | None = None,
    device: torch.device | str | None = None,
    clean: bool = True,
    feature_dtype: torch.dtype = torch.float32,
) -> tuple[TimeframeStore, LoadedMarket]:
    """Load one timeframe, compute causal GPU features, normalise on train rows.

    ``train_cutoff_epoch`` is the decision timestamp (UTC epoch seconds) at the
    end of the training period.  Normalisation statistics use only bars whose
    ``available_at <= train_cutoff_epoch`` (all rows if omitted).
    """
    dev = torch.device(device) if device is not None else require_cuda()
    if dev.type != "cuda":
        raise RuntimeError("multi-timeframe feature store is GPU-only")
    if timeframe not in INTERVAL_SECONDS:
        raise ValueError(f"unknown timeframe {timeframe!r}")

    loaded = load_market(pair, timeframe, source, clean=clean, compute_hash=False)
    df = loaded.df
    if len(df) < 2:
        raise ValueError(f"{pair} {timeframe}: not enough rows ({len(df)}) for features")

    o = torch.from_numpy(df["open"].to_numpy(dtype=np.float64, copy=True)).to(dev)
    h = torch.from_numpy(df["high"].to_numpy(dtype=np.float64, copy=True)).to(dev)
    l = torch.from_numpy(df["low"].to_numpy(dtype=np.float64, copy=True)).to(dev)
    c = torch.from_numpy(df["close"].to_numpy(dtype=np.float64, copy=True)).to(dev)
    v = (
        torch.from_numpy(df["volume"].to_numpy(dtype=np.float64, copy=True)).to(dev)
        if "volume" in df.columns
        else None
    )
    X_raw, names = extract_timeframe_features(o, h, l, c, blocks=blocks, v=v)
    # Keep positive raw prices on GPU for forward-return labels; the input
    # tensors are intentionally freed before normalisation below.
    high32 = h.to(torch.float32).contiguous()
    low32 = l.to(torch.float32).contiguous()
    close32 = c.to(torch.float32).contiguous()
    del o, h, l, c, v

    bar_ts = _to_epoch_sec(df["timestamp"]).to(dev)
    avail = bar_ts + int(interval_seconds(timeframe))
    if train_cutoff_epoch is None:
        n_rows = len(df)
    else:
        n_rows = int((avail <= int(train_cutoff_epoch)).sum().item())
    if n_rows < 2:
        n_rows = len(df)
    train_slice = X_raw[:n_rows].to(torch.float64)
    mean64 = train_slice.mean(dim=0)
    std64 = train_slice.std(dim=0, unbiased=False)
    std64 = torch.where(std64 < 1e-8, torch.ones_like(std64), std64)
    mean = mean64.to(torch.float32)
    std = std64.to(torch.float32)
    X = ((X_raw - mean) / std).clamp(-8.0, 8.0).to(feature_dtype).contiguous()
    del X_raw

    store = TimeframeStore(
        name=timeframe,
        pair=pair.upper(),
        source=str(source).lower(),
        X=X,
        bar_ts=bar_ts,
        avail=avail,
        feature_names=names,
        norm_mean=mean,
        norm_std=std,
        norm_rows=n_rows,
        cleaning=loaded.report,
        source_path=loaded.path,
        raw_rows=len(df),
        high=high32,
        low=low32,
        close=close32,
    )
    return store, loaded


@dataclass
class MultiTimeframeStore:
    """All configured timeframe stores for one pair."""

    pair: str
    anchor: str
    timeframes: dict[str, TimeframeStore]
    lookbacks: dict[str, int]

    @property
    def anchor_store(self) -> TimeframeStore:
        return self.timeframes[self.anchor]

    def feature_names(self, tf: str) -> list[str]:
        return self.timeframes[tf].feature_names

    def decision_epoch(self, anchor_idx: torch.Tensor | None = None) -> torch.Tensor:
        s = self.anchor_store
        if anchor_idx is None:
            return s.avail
        return s.avail[anchor_idx.to(s.avail.device)]

    def earliest_valid_epoch(self) -> int:
        """Minimum decision timestamp for which every timeframe has a full lookback window."""
        req = []
        for tf, s in self.timeframes.items():
            lb = int(self.lookbacks[tf])
            if lb > s.rows:
                raise ValueError(f"lookback {lb} exceeds available rows {s.rows} for {tf}")
            req.append(int(s.avail[lb - 1].item()))
        return max(req)

    def valid_anchor_mask(self, anchor_idx: torch.Tensor) -> torch.Tensor:
        """True where every timeframe has at least ``lookback`` completed bars."""
        tau = self.decision_epoch(anchor_idx)
        mask = torch.ones_like(anchor_idx, dtype=torch.bool)
        for tf, s in self.timeframes.items():
            idx = s.asof_indices(tau)
            mask = mask & (idx >= int(self.lookbacks[tf]) - 1)
        return mask

    def gather_sample(
        self, anchor_idx: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        """Gather synchronized windows for a batch of anchor bar indices.

        Returns ``windows[tf] : (B, L_tf, F_tf)``, ``asof[tf] : (B,)`` and the
        decision epoch timestamps ``tau : (B,)`` (all CUDA tensors).
        """
        tau = self.decision_epoch(anchor_idx)
        windows: dict[str, torch.Tensor] = {}
        asof: dict[str, torch.Tensor] = {}
        for tf, s in self.timeframes.items():
            end_idx = s.asof_indices(tau)
            if (end_idx < 0).any():
                raise ValueError(f"{tf}: no completed bar available at some anchor times")
            asof[tf] = end_idx
            windows[tf] = s.gather_windows(end_idx, int(self.lookbacks[tf]))
        return windows, asof, tau

    def meta(self) -> dict:
        return {
            "pair": self.pair,
            "anchor": self.anchor,
            "lookbacks": {k: int(v) for k, v in self.lookbacks.items()},
            "timeframes": {tf: s.meta() for tf, s in self.timeframes.items()},
        }


def timeout_from_interval(interval: str) -> int:
    return INTERVAL_SECONDS[interval]
