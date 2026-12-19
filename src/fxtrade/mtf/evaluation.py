"""Losses, GPU metrics and chronological split evaluation for the MTF model."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from .decision import ACTION_SELL, select_direction_action
from .labels import direction_class_names, direction_labels, forward_returns_bps
from .trade import (
    LONG,
    SHORT,
    SL,
    TIMEOUT,
    TP,
    TRADE_CLASSES,
    TRADE_DIRECTIONS,
    trade_settings,
    triple_barrier_outcomes,
)


def to_float_tree(obj: Any) -> Any:
    """Recursively cast tensors in model outputs to float32 for stable losses."""
    if isinstance(obj, torch.Tensor):
        return obj.float()
    if isinstance(obj, dict):
        return {k: to_float_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_float_tree(v) for v in obj)
    return obj


def training_settings(cfg) -> dict:
    t = cfg.mtf.train
    qs = [float(q) for q in t.get("quantiles", [0.1, 0.5, 0.9])]
    if len(qs) != 3 or not (qs[0] < qs[1] < qs[2]):
        raise ValueError(f"mtf.train.quantiles must be 3 strictly increasing values, got {qs}")
    n_classes = 2  # SELL / BUY only; HOLD is not a supported class
    cw = [float(w) for w in t.get("direction_class_weights", [1.0] * n_classes)]
    if len(cw) != n_classes or any(w < 0.0 for w in cw) or sum(cw) <= 0.0:
        raise ValueError(
            f"mtf.train.direction_class_weights must be {n_classes} non-negative weights "
            f"[SELL, BUY], got {cw}"
        )
    if bool(t.get("direction_include_hold", False)):
        raise ValueError("mtf.train.direction_include_hold is not supported: there is no HOLD class")
    return {
        "quantiles": qs,
        "pinball_weight": float(t.get("pinball_weight", 1.0)),
        "direction_weight": float(t.get("direction_weight", 1.0)),
        "direction_class_weights": cw,
        "direction_classes": n_classes,
        "balanced_direction_sampling": bool(t.get("balanced_direction_sampling", False)),
        "gate_entropy_weight": float(t.get("gate_entropy_weight", 0.01)),
        "direction_horizon": int(t.get("direction_horizon", 12)),
        "direction_cost_bps": float(
            t.get("direction_cost_bps", 2.0 * float(cfg.research.get("cost_bps_per_leg", 0.6)))
        ),
    }


def direction_index(cfg, horizons: Mapping[str, Sequence[int]]) -> tuple[int, int]:
    """Return (horizon_in_candles, index_in_anchor_horizon_list)."""
    anchor = str(cfg.mtf.anchor)
    dh = int(cfg.mtf.train.get("direction_horizon", 12))
    hs = [int(h) for h in horizons[anchor]]
    if dh not in hs:
        raise ValueError(f"mtf.train.direction_horizon={dh} is not in anchor horizons {hs}")
    return dh, hs.index(dh)


@torch.no_grad()
def training_label_baselines(ds, cfg, *, n_anchors: int | None = None) -> dict:
    """Unconditional baselines estimated from TRAINING-split labels only.

    Returns
    -------
    clim_quantiles : dict[tf, Tensor(H, Q)]
        Training-set quantiles of forward returns for each timeframe and
        horizon (the "climatology" quantitative forecast).
    direction_prior : Tensor(3,)
        Training-set class frequencies for the anchor direction label.
    """
    tcfg = cfg.mtf.train
    s = training_settings(cfg)
    tset = trade_settings(cfg)
    n_classes = int(s["direction_classes"])
    qs = s["quantiles"]
    dev = ds.device
    q_t = torch.tensor(qs, device=dev, dtype=torch.float32)
    n = int(n_anchors if n_anchors is not None else tcfg.get("baseline_samples", 65536))
    base_seed = int(cfg.research.get("seed", 1337)) + 17
    anchors = ds.sample_anchors("train", n, seed=base_seed)
    anchor = str(cfg.mtf.anchor)
    _, h_idx = direction_index(cfg, ds.horizons)
    tfs = list(ds.timeframes)
    tf_vals = {tf: [[] for _ in ds.horizons[tf]] for tf in tfs}
    dir_counts = torch.zeros(n_classes, device=dev, dtype=torch.float64)
    dir_total = 0
    trade_counts = torch.zeros((2, 3), device=dev, dtype=torch.float64)
    trade_level_sum = torch.zeros((2, 2), device=dev, dtype=torch.float64)
    trade_total = 0
    use_trade = bool(tset["enabled"])
    for chunk in anchors.split(16384):
        lab = ds.gather_labels(chunk, with_trade=use_trade)
        for tf in tfs:
            rets = lab["labels"][tf]
            ok = lab["valid"][tf]
            if tf == anchor:
                dl = direction_labels(rets[:, h_idx].float(), s["direction_cost_bps"])
                dv = ok[:, h_idx]
                if dv.any():
                    dir_counts += torch.bincount(dl[dv], minlength=n_classes).to(torch.float64)
                    dir_total += int(dv.sum().item())
                if use_trade:
                    tr = lab.get("trade")
                    if tr is None:
                        raise RuntimeError("mtf.trade.enabled is true but gathered labels have no trade outcomes")
                    tv = tr["valid"].bool()
                    if tv.any():
                        y = tr["outcomes"].long()
                        for d in (LONG, SHORT):
                            trade_counts[d] += torch.bincount(y[tv, d], minlength=3).to(torch.float64)
                        tgt = torch.stack(
                            [tr["tp_targets_bps"][tv].float(), tr["sl_targets_bps"][tv].float()], dim=-1
                        )
                        trade_level_sum += tgt.sum(dim=0).to(torch.float64)
                        trade_total += int(tv.sum().item())
            for j in range(len(ds.horizons[tf])):
                vals = rets[:, j][ok[:, j]]
                if vals.numel():
                    tf_vals[tf][j].append(vals.float())

    clim_q: dict[str, torch.Tensor] = {}
    for tf in tfs:
        rows = []
        for j in range(len(ds.horizons[tf])):
            v = torch.cat(tf_vals[tf][j]) if tf_vals[tf][j] else torch.zeros(1, device=dev)
            rows.append(torch.quantile(v, q_t))
        clim_q[tf] = torch.stack(rows, dim=0)                      # (H, Q)

    if dir_total > 0:
        prior = (dir_counts / float(dir_total)).float()
    else:
        prior = torch.full((n_classes,), 1.0 / float(n_classes), device=dev, dtype=torch.float32)
    if trade_total > 0:
        trade_prior = (trade_counts / float(trade_total)).float()
        trade_level_means = (trade_level_sum / float(trade_total)).float()
    else:
        trade_prior = torch.full((2, 3), 1.0 / 3.0, device=dev, dtype=torch.float32)
        trade_level_means = torch.zeros((2, 2), device=dev, dtype=torch.float32)
    return {
        "clim_quantiles": clim_q,
        "direction_prior": prior,
        "direction_class_names": direction_class_names(),
        "n_anchors": int(anchors.numel()),
        "direction_n": int(dir_total),
        "trade_prior": trade_prior,
        "trade_level_means": trade_level_means,
        "trade_n": int(trade_total),
    }


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
def compute_losses(model_out: dict, batch: dict, cfg, horizons: Mapping[str, Sequence[int]]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Combined pinball + direction cross-entropy + gate entropy regulariser."""
    s = training_settings(cfg)
    qs = s["quantiles"]
    first = next(iter(model_out["quantiles"].values()))
    q_t = torch.tensor(qs, device=first.device, dtype=torch.float32)

    pin_terms = []
    for tf, pred in model_out["quantiles"].items():
        y = batch["labels"][tf].float()
        valid = batch["valid"][tf].bool()
        err = y.unsqueeze(-1) - pred.float()
        qloss = torch.maximum(q_t * err, (q_t - 1.0) * err)          # (B, H, Q)
        mask = valid.unsqueeze(-1).expand_as(qloss) & torch.isfinite(y).unsqueeze(-1)
        if mask.any():
            pin_terms.append((qloss * mask).sum() / mask.sum())
    if pin_terms:
        pin = torch.stack(pin_terms).mean()
    else:
        pin = sum(p.sum() for p in model_out["quantiles"].values()) * 0.0

    anchor = str(cfg.mtf.anchor)
    _, h_idx = direction_index(cfg, horizons)
    d_valid = batch["valid"][anchor][:, h_idx].bool()
    d_labels = direction_labels(
        batch["labels"][anchor][:, h_idx].float(),
        s["direction_cost_bps"],
    )
    logits = model_out["direction_logits"].float()
    if d_valid.any():
        cw = torch.tensor(s["direction_class_weights"], device=logits.device, dtype=torch.float32)
        ce = F.cross_entropy(logits[d_valid], d_labels[d_valid], weight=cw)
    else:
        ce = logits.sum() * 0.0

    gate = model_out["gate"].float().clamp_min(1e-9)
    n_experts = int(gate.shape[-1])
    entropy = -(gate * gate.log()).sum(dim=-1)                       # (B,)
    gate_penalty = (math.log(max(n_experts, 1)) - entropy.mean()).clamp_min(0.0)

    total = (
        s["pinball_weight"] * pin
        + s["direction_weight"] * ce
        + s["gate_entropy_weight"] * gate_penalty
    )
    parts = {"pinball": pin.detach(), "direction_ce": ce.detach(), "gate_entropy_penalty": gate_penalty.detach()}

    tset = trade_settings(cfg)
    if tset["enabled"]:
        if "trade_logits" not in model_out or "trade_levels" not in model_out:
            raise ValueError("mtf.trade.enabled is true but the model has no trade head")
        tr = batch.get("trade")
        if tr is None:
            raise ValueError("mtf.trade.enabled is true but the batch has no trade labels")
        trade_logits = model_out["trade_logits"].float()
        trade_levels = model_out["trade_levels"].float()
        tv = tr["valid"].bool()
        if tv.any():
            y = tr["outcomes"].long()
            ce_terms = [F.cross_entropy(trade_logits[tv, d, :], y[tv, d]) for d in (LONG, SHORT)]
            trade_ce = torch.stack(ce_terms).mean()
            tgt = torch.stack([tr["tp_targets_bps"].float(), tr["sl_targets_bps"].float()], dim=-1)
            trade_level = F.smooth_l1_loss(trade_levels[tv], tgt[tv], beta=tset["level_beta"])
        else:
            trade_ce = trade_logits.sum() * 0.0
            trade_level = trade_levels.sum() * 0.0
        total = total + tset["outcome_weight"] * trade_ce + tset["level_weight"] * trade_level
        parts["trade_ce"] = trade_ce.detach()
        parts["trade_level"] = trade_level.detach()
    return total, parts


# --------------------------------------------------------------------------- #
# Metrics (pure GPU tensor ops; only final scalars are copied to host)
# --------------------------------------------------------------------------- #
def _ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    ece = probs.new_tensor(0.0)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf >= lo) & (conf <= hi) if i == 0 else (conf > lo) & (conf <= hi)
        if m.any():
            ece = ece + m.float().mean() * (conf[m].mean() - correct[m].mean()).abs()
    return float(ece.item())


def _quantile_stats(
    pred: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
    qs: torch.Tensor,
    clim: torch.Tensor | None = None,
) -> dict | None:
    """pred (N,H,Q), y (N,H), valid (N,H) -> pooled metrics across all valid entries.

    ``clim`` is an optional unconditional (training-set quantile) forecast of
    shape ``(Q,)``, ``(H,Q)`` or broadcastable to ``pred``.
    """
    v = valid.bool()
    if not v.any():
        return None
    p = pred[v]                                     # (M, Q)
    t = y[v]                                        # (M,)
    err = t.unsqueeze(-1) - p
    ql = torch.maximum(qs * err, (qs - 1.0) * err)
    pinball = ql.mean()
    err0 = t.unsqueeze(-1)                          # zero-forecast residual
    ql0 = torch.maximum(qs * err0, (qs - 1.0) * err0)
    zero_pinball = ql0.mean()
    median = p[:, 1]
    rmse = torch.sqrt(torch.mean((t - median) ** 2))
    mae = torch.mean((t - median).abs())
    zero_rmse = torch.sqrt(torch.mean(t ** 2))
    coverage = ((t >= p[:, 0]) & (t <= p[:, 2])).float().mean()
    width = (p[:, 2] - p[:, 0]).mean()
    skill = 1.0 - pinball / zero_pinball.clamp_min(1e-12)
    out = {
        "n": int(t.numel()),
        "pinball": float(pinball.item()),
        "zero_pinball": float(zero_pinball.item()),
        "pinball_skill_vs_zero": float(skill.item()),
        "median_rmse": float(rmse.item()),
        "zero_rmse": float(zero_rmse.item()),
        "rmse_skill_vs_zero": float((1.0 - rmse / zero_rmse.clamp_min(1e-12)).item()),
        "median_mae": float(mae.item()),
        "coverage": float(coverage.item()),
        "interval_width": float(width.item()),
    }
    if clim is not None:
        c = clim.to(device=pred.device, dtype=torch.float32)
        if pred.dim() == 3:
            if c.dim() == 1:
                c = c.view(1, 1, -1)
            elif c.dim() == 2:
                c = c.unsqueeze(0)
        else:                                       # pred (N, Q): single horizon
            c = c.reshape(1, -1)
        c_flat = c.expand_as(pred)[v]               # (M, Q)
        err_c = t.unsqueeze(-1) - c_flat
        ql_c = torch.maximum(qs * err_c, (qs - 1.0) * err_c)
        clim_pinball = ql_c.mean()
        out["clim_pinball"] = float(clim_pinball.item())
        out["pinball_skill_vs_clim"] = float((1.0 - pinball / clim_pinball.clamp_min(1e-12)).item())
    return out


def _tf_metrics(
    pred: torch.Tensor,
    y: torch.Tensor,
    valid: torch.Tensor,
    horizons: Sequence[int],
    qs: Sequence[float],
    clim: torch.Tensor | None = None,
) -> dict:
    q_t = torch.tensor(qs, device=pred.device, dtype=torch.float32)
    pooled = _quantile_stats(pred, y, valid, q_t, clim=clim) or {}
    per_h = []
    for j, h in enumerate(horizons):
        st = _quantile_stats(
            pred[:, j, :], y[:, j], valid[:, j], q_t,
            clim=None if clim is None else clim[j],
        )
        entry = {"horizon": int(h)}
        if st is not None:
            entry.update({k: v for k, v in st.items()})
        per_h.append(entry)
    return {"pooled": pooled, "per_horizon": per_h}


def _binary_roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Rank-based ROC-AUC for binary labels (0/1) with average-rank ties."""
    s = scores.reshape(-1).float()
    y = labels.reshape(-1).bool()
    n = int(y.numel())
    if n == 0:
        return None
    n1 = int(y.sum().item())
    n0 = n - n1
    if n1 == 0 or n0 == 0:
        return None
    s64 = s.to(torch.float64)
    order = torch.argsort(s64, stable=True)
    s_sorted = s64[order]
    y_sorted = y[order]
    change = torch.ones(n, device=s.device, dtype=torch.bool)
    if n > 1:
        change[1:] = s_sorted[1:] != s_sorted[:-1]
    gid = torch.cumsum(change.to(torch.long), dim=0) - 1
    n_groups = int(gid[-1].item()) + 1
    counts = torch.bincount(gid, minlength=n_groups).to(torch.float64)
    ends = torch.cumsum(counts, dim=0)
    starts = ends - counts
    avg_ranks = (starts + 1.0 + ends) * 0.5
    ranks = avg_ranks[gid]
    pos_sum = ranks[y_sorted].sum()
    auc = (pos_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return float(auc.item())


def _direction_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    valid: torch.Tensor,
    prior: torch.Tensor | None = None,
) -> dict:
    m = valid.bool()
    if not m.any():
        return {}
    names = direction_class_names()
    n_classes = len(names)
    z = logits[m].float()
    y = labels[m].long()
    p = torch.softmax(z, dim=-1)
    pred = p.argmax(dim=-1)
    acc = (pred == y).float().mean()
    classes = []
    recalls, f1s = [], []
    for k in range(n_classes):
        tp = ((pred == k) & (y == k)).sum().float()
        fp = ((pred == k) & (y != k)).sum().float()
        fn = ((pred != k) & (y == k)).sum().float()
        support = int((y == k).sum().item())
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else tp.new_tensor(0.0)
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else tp.new_tensor(0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else tp.new_tensor(0.0)
        classes.append({
            "class": names[k],
            "precision": float(precision.item()),
            "recall": float(recall.item()),
            "f1": float(f1.item()),
            "support": support,
        })
        if support > 0:
            recalls.append(float(recall.item()))
            f1s.append(float(f1.item()))
    onehot = F.one_hot(y, n_classes).float()
    brier = ((p - onehot) ** 2).sum(dim=-1).mean()
    nll = -(p.gather(1, y[:, None]).clamp_min(1e-12).log()).mean()
    ece = _ece(p, y, 15)
    support = [int((y == k).sum().item()) for k in range(n_classes)]
    pred_counts = [int((pred == k).sum().item()) for k in range(n_classes)]
    n_all = int(y.numel())
    roc_ovr = {
        names[k]: _binary_roc_auc(p[:, k], (y == k).long()) for k in range(n_classes)
    }
    roc_auc = roc_ovr[names[1]]
    out = {
        "n": n_all,
        "n_classes": n_classes,
        "class_names": list(names),
        "accuracy": float(acc.item()),
        "balanced_accuracy": float(sum(recalls) / max(len(recalls), 1)),
        "macro_f1": float(sum(f1s) / max(len(f1s), 1)),
        "roc_auc": roc_auc,
        "roc_auc_ovr": roc_ovr,
        "brier": float(brier.item()),
        "log_loss": float(nll.item()),
        "ece_15bin": ece,
        "baseline_majority_accuracy": float(max(support) / max(n_all, 1)),
        "class_support": dict(zip(names, support)),
        "class_support_pct": {k: 100.0 * s / max(n_all, 1) for k, s in zip(names, support)},
        "predicted_counts": dict(zip(names, pred_counts)),
        "predicted_pct": {k: 100.0 * c / max(n_all, 1) for k, c in zip(names, pred_counts)},
        "per_class": classes,
    }
    if prior is not None:
        pr = prior.to(device=p.device, dtype=torch.float32).clamp_min(1e-9)
        pr = pr / pr.sum()
        prior_pred = int(pr.argmax().item())
        prior_acc = (y == prior_pred).float().mean()
        pr_row = pr.unsqueeze(0).expand_as(onehot)
        prior_brier = ((pr_row - onehot) ** 2).sum(dim=-1).mean()
        prior_nll = -(pr[y].clamp_min(1e-12).log()).mean()
        prior_ovr = {
            names[k]: _binary_roc_auc(pr[k].expand(n_all), (y == k).long())
            for k in range(n_classes)
        }
        prior_auc = prior_ovr[names[1]]
        out.update({
            "train_class_prior": dict(zip(names, [float(v) for v in pr])),
            "train_majority_class": names[prior_pred],
            "baseline_prior_accuracy": float(prior_acc.item()),
            "baseline_prior_balanced_accuracy": float(1.0 / max(n_classes, 1)),
            "baseline_prior_roc_auc": prior_auc,
            "baseline_prior_roc_auc_ovr": prior_ovr,
            "baseline_prior_brier": float(prior_brier.item()),
            "baseline_prior_log_loss": float(prior_nll.item()),
            "accuracy_gain_vs_prior_pp": float((acc - prior_acc).item() * 100.0),
            "roc_auc_gain_vs_prior": (
                None if (roc_auc is None or prior_auc is None) else float(roc_auc - prior_auc)
            ),
            "brier_improvement_vs_prior": float((1.0 - brier / prior_brier.clamp_min(1e-12)).item()),
            "log_loss_improvement_vs_prior": float((1.0 - nll / prior_nll.clamp_min(1e-12)).item()),
        })
    return out


# --------------------------------------------------------------------------- #
# Trade (TP/SL) metrics
# --------------------------------------------------------------------------- #
def _trade_direction_stats(
    p: torch.Tensor,
    y: torch.Tensor,
    levels: torch.Tensor,
    tp_tgt: torch.Tensor,
    sl_tgt: torch.Tensor,
    prior: torch.Tensor | None,
    level_mean: torch.Tensor | None,
) -> dict:
    """Metrics for one direction: p (M,3) probs, y (M,) labels, levels (M,2)."""
    onehot = F.one_hot(y, 3).float()
    pred = p.argmax(dim=-1)
    n = int(y.numel())
    acc3 = (pred == y).float().mean()
    resolved = y != TIMEOUT
    has_res = bool(resolved.any().item())
    acc_res = (pred[resolved] == y[resolved]).float().mean() if has_res else None
    base_res_win = (y[resolved] == TP).float().mean() if has_res else None
    brier = ((p - onehot) ** 2).sum(dim=-1).mean()
    nll = -(p.gather(1, y[:, None]).clamp_min(1e-12).log()).mean()
    out: dict = {
        "n": n,
        "accuracy_3class": float(acc3.item()),
        "accuracy_resolved": None if acc_res is None else float(acc_res.item()),
        "resolved_win_rate": None if base_res_win is None else float(base_res_win.item()),
        "sl_rate": float((y == SL).float().mean().item()),
        "timeout_rate": float((y == TIMEOUT).float().mean().item()),
        "tp_rate": float((y == TP).float().mean().item()),
        "resolved_share": float(resolved.float().mean().item()),
        "mean_probs": dict(zip(TRADE_CLASSES, [float(v) for v in p.mean(dim=0)])),
        "brier": float(brier.item()),
        "log_loss": float(nll.item()),
    }
    if prior is not None:
        pr = prior.to(device=p.device, dtype=torch.float32).clamp_min(1e-9)
        pr = pr / pr.sum()
        pr_row = pr.unsqueeze(0).expand_as(onehot)
        prior_brier = ((pr_row - onehot) ** 2).sum(dim=-1).mean()
        prior_nll = -(pr[y].clamp_min(1e-12).log()).mean()
        majority = int(pr.argmax().item())
        out.update({
            "baseline_prior": dict(zip(TRADE_CLASSES, [float(v) for v in pr])),
            "baseline_majority_class": TRADE_CLASSES[majority],
            "baseline_prior_accuracy": float((y == majority).float().mean().item()),
            "baseline_prior_brier": float(prior_brier.item()),
            "baseline_prior_log_loss": float(prior_nll.item()),
            "brier_improvement_vs_prior": float((1.0 - brier / prior_brier.clamp_min(1e-12)).item()),
            "log_loss_improvement_vs_prior": float((1.0 - nll / prior_nll.clamp_min(1e-12)).item()),
        })
    ptp = levels[:, 0]
    psl = levels[:, 1]
    mae = 0.5 * ((ptp - tp_tgt).abs().mean() + (psl - sl_tgt).abs().mean())
    lvl = {
        "pred_tp_bps_mean": float(ptp.mean().item()),
        "pred_sl_bps_mean": float(psl.mean().item()),
        "realized_tp_bps_mean": float(tp_tgt.mean().item()),
        "realized_sl_bps_mean": float(sl_tgt.mean().item()),
        "mae_bps": float(mae.item()),
    }
    if level_mean is not None:
        lm = level_mean.to(device=p.device, dtype=torch.float32)
        bmae = 0.5 * ((lm[0] - tp_tgt).abs().mean() + (lm[1] - sl_tgt).abs().mean())
        lvl["baseline_mean_mae_bps"] = float(bmae.item())
        lvl["mae_improvement_vs_mean"] = float((1.0 - mae / bmae.clamp_min(1e-12)).item())
    out["levels"] = lvl
    return out


def _policy_stats(action: torch.Tensor, outcomes: torch.Tensor, returns_bps: torch.Tensor, cost_bps: float) -> dict:
    """Simulate a trade policy on realised outcomes.

    ``action`` (M,) is +1 BUY (long), -1 SELL (short); ``outcomes`` and
    ``returns_bps`` are ``(M, 2)`` long/short columns.  Net return subtracts
    ``cost_bps`` from every executed trade (timeout returns are real close-to-
    close returns, not zero).
    """
    m = int(action.numel())
    sel = action != 0
    n = int(sel.sum().item())
    base = {
        "n_anchors": m,
        "n_trades": n,
        "trade_share": float(n / max(m, 1)),
        "n_long": int((action == 1).sum().item()),
        "n_short": int((action == -1).sum().item()),
        "win_rate": None,
        "resolved_win_rate": None,
        "timeout_share": None,
        "avg_net_bps_per_trade": None,
        "total_net_bps": 0.0,
        "expectancy_per_anchor_bps": 0.0,
        "profit_factor": None,
        "avg_win_bps": None,
        "avg_loss_bps": None,
    }
    if n == 0:
        return base
    d = (action[sel] == -1).long()                      # 0 = LONG, 1 = SHORT
    idx = torch.arange(n, device=action.device)
    y = outcomes[sel][idx, d]
    r = returns_bps[sel][idx, d]
    net = r - float(cost_bps)
    resolved = y != TIMEOUT
    res_win = (y[resolved] == TP).float().mean() if resolved.any() else None
    pos = net[net > 0]
    neg = net[net < 0]
    gp = net.clamp_min(0).sum()
    gl = (-net).clamp_min(0).sum()
    base.update({
        "win_rate": float((y == TP).float().mean().item()),
        "resolved_win_rate": None if res_win is None else float(res_win.item()),
        "timeout_share": float((~resolved).float().mean().item()),
        "avg_net_bps_per_trade": float(net.mean().item()),
        "total_net_bps": float(net.sum().item()),
        "expectancy_per_anchor_bps": float(net.sum().item() / max(m, 1)),
        "profit_factor": None if float(gl.item()) <= 0.0 else float((gp / gl).item()),
        "avg_win_bps": None if pos.numel() == 0 else float(pos.mean().item()),
        "avg_loss_bps": None if neg.numel() == 0 else float(neg.mean().item()),
    })
    return base


def _fixed_direction_stats(outcomes: torch.Tensor, returns_bps: torch.Tensor, d: int, cost_bps: float) -> dict:
    """Always-trade baseline in one fixed direction (d=0 LONG, d=1 SHORT)."""
    y = outcomes[:, d]
    net = returns_bps[:, d] - float(cost_bps)
    resolved = y != TIMEOUT
    res_win = (y[resolved] == TP).float().mean() if resolved.any() else None
    pos = net[net > 0]
    neg = net[net < 0]
    gp = net.clamp_min(0).sum()
    gl = (-net).clamp_min(0).sum()
    return {
        "n_trades": int(y.numel()),
        "win_rate": float((y == TP).float().mean().item()),
        "resolved_win_rate": None if res_win is None else float(res_win.item()),
        "timeout_share": float((~resolved).float().mean().item()),
        "avg_net_bps_per_trade": float(net.mean().item()),
        "total_net_bps": float(net.sum().item()),
        "profit_factor": None if float(gl.item()) <= 0.0 else float((gp / gl).item()),
        "avg_win_bps": None if pos.numel() == 0 else float(pos.mean().item()),
        "avg_loss_bps": None if neg.numel() == 0 else float(neg.mean().item()),
    }


def _trade_metrics(
    logits: torch.Tensor,
    levels: torch.Tensor,
    outcomes: torch.Tensor,
    returns_bps: torch.Tensor,
    tp_targets: torch.Tensor,
    sl_targets: torch.Tensor,
    valid: torch.Tensor,
    *,
    tp_bps: float,
    sl_bps: float,
    cost_bps: float,
    prior: torch.Tensor | None = None,
    level_means: torch.Tensor | None = None,
) -> dict:
    """TP/SL outcome-head metrics plus simulated policy P&L on test anchors."""
    v = valid.bool()
    m = int(v.sum().item())
    if m == 0:
        return {}
    probs = torch.softmax(logits[v].float(), dim=-1)          # (M, 2, 3)
    y = outcomes[v].long()                                    # (M, 2)
    lv = levels[v].float()                                    # (M, 2, 2)
    tpt = tp_targets[v].float()
    slt = sl_targets[v].float()
    rets = returns_bps[v].float()

    out: dict = {
        "n_valid": m,
        "tp_bps": float(tp_bps),
        "sl_bps": float(sl_bps),
        "cost_bps": float(cost_bps),
        "breakeven_win_rate_after_cost": float((sl_bps + cost_bps) / max(tp_bps + sl_bps, 1e-12)),
        "direction_names": list(TRADE_DIRECTIONS),
        "class_names": list(TRADE_CLASSES),
    }
    for d, name in ((LONG, "LONG"), (SHORT, "SHORT")):
        out[name] = _trade_direction_stats(
            probs[:, d, :],
            y[:, d],
            lv[:, d, :],
            tpt[:, d],
            slt[:, d],
            None if prior is None else prior[d],
            None if level_means is None else level_means[d],
        )
    accs = [out[n]["accuracy_resolved"] for n in ("LONG", "SHORT") if out[n]["accuracy_resolved"] is not None]
    out["resolved_accuracy_mean"] = float(sum(accs) / len(accs)) if accs else None

    # Decision rule: compare expected net value per direction.  Every anchor
    # gets BUY or SELL: BUY when EV_long >= EV_short, SELL when EV_short > EV_long.
    # Both expected values may be negative; the higher one is still selected.
    ev = probs[..., TP] * float(tp_bps) - probs[..., SL] * float(sl_bps) - float(cost_bps)  # (M, 2)
    action = select_direction_action(ev[:, LONG], ev[:, SHORT])
    best = (action == ACTION_SELL).long()
    best_ev = ev[torch.arange(m, device=action.device), best]
    neg_ev = best_ev < 0.0
    both_neg = (ev[:, LONG] < 0.0) & (ev[:, SHORT] < 0.0)
    pol = _policy_stats(action, y, rets, cost_bps)
    pol["rule"] = (
        "BUY if EV_long >= EV_short; SELL if EV_short > EV_long. No HOLD and no positive-EV "
        "threshold; negative selected EV is reported. EV_d = p(TP)*tp_bps - p(SL)*sl_bps - cost_bps "
        "(timeout exit assumed 0 gross bps)."
    )
    pol["selected_ev_bps_mean"] = float(best_ev.mean().item())
    pol["selected_negative_ev_count"] = int(neg_ev.sum().item())
    pol["selected_negative_ev_share"] = float(neg_ev.float().mean().item())
    pol["both_negative_ev_share"] = float(both_neg.float().mean().item())
    out["policy"] = pol
    always_on = _policy_stats(action, y, rets, cost_bps)
    always_on["rule"] = "Trade the higher-EV direction at every anchor regardless of the sign of EV."
    out["always_on_best_direction"] = always_on
    out["baselines"] = {
        "always_long": _fixed_direction_stats(y, rets, LONG, cost_bps),
        "always_short": _fixed_direction_stats(y, rets, SHORT, cost_bps),
    }
    return out


# --------------------------------------------------------------------------- #
# Split evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_dataset(
    model,
    ds,
    split: str,
    cfg,
    *,
    n_samples: int | None = None,
    seed: int | None = None,
    batch_size: int | None = None,
    verbose: bool = False,
    progress_every_seconds: float = 0.0,
    progress_label: str = "eval",
) -> dict:
    """Evaluate ``model`` on a deterministic sample of valid ``split`` anchors.

    All metrics are computed on GPU; only scalars are transferred to the host.
    """
    tcfg = cfg.mtf.train
    s = training_settings(cfg)
    dir_names = direction_class_names()
    qs = s["quantiles"]
    n = int(n_samples if n_samples is not None else tcfg.get("eval_samples", 4096))
    seed = int(seed if seed is not None else int(cfg.research.get("seed", 1337)))
    bs = int(batch_size if batch_size is not None else tcfg.get("eval_batch_size", 64))
    amp = bool(tcfg.get("amp", True))

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("evaluate_dataset is GPU-only")
    anchors = ds.sample_anchors(split, n, seed=seed)
    model.eval()
    baselines = training_label_baselines(ds, cfg)
    clim_q = baselines["clim_quantiles"]
    direction_prior = baselines["direction_prior"]

    tfs = list(ds.timeframes)
    preds = {tf: [] for tf in tfs}
    ys = {tf: [] for tf in tfs}
    vs = {tf: [] for tf in tfs}
    dir_logits, dir_labels_l, dir_valid_l = [], [], []
    pair_ids_l: list[torch.Tensor] = []
    no_flags_l: list[torch.Tensor] = []
    anchor = str(cfg.mtf.anchor)
    _, h_idx = direction_index(cfg, ds.horizons)
    tset = trade_settings(cfg)
    use_trade = bool(tset["enabled"])
    trade_acc: dict[str, list] = {"logits": [], "levels": [], "outcomes": [], "returns": [], "tp": [], "sl": [], "valid": []}

    loss_acc: dict[str, float] = {"total": 0.0}
    gate_sum = torch.zeros(model.n_experts, device=device, dtype=torch.float32)
    gate_entropy_sum = torch.zeros((), device=device, dtype=torch.float32)
    seen = 0
    n_eval_anchors = int(anchors.numel())
    t_eval0 = __import__("time").time()
    last_progress = t_eval0

    for chunk in anchors.split(bs):
        batch = ds.gather_batch(chunk)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            raw_out = model(
                batch["windows"],
                pair_id=batch.get("pair_id"),
                session=batch.get("session"),
            )
        out = to_float_tree(raw_out)
        total, parts = compute_losses(out, batch, cfg, ds.horizons)
        b = int(chunk.numel())
        loss_acc["total"] += float(total.item()) * b
        for k, pv in parts.items():
            loss_acc[k] = loss_acc.get(k, 0.0) + float(pv.item()) * b
        seen += b

        for tf in tfs:
            preds[tf].append(out["quantiles"][tf].detach())
            ys[tf].append(batch["labels"][tf])
            vs[tf].append(batch["valid"][tf])
        dir_logits.append(out["direction_logits"].detach())
        dl = direction_labels(
            batch["labels"][anchor][:, h_idx].float(),
            s["direction_cost_bps"],
        )
        dir_labels_l.append(dl)
        dir_valid_l.append(batch["valid"][anchor][:, h_idx])
        pair_ids_l.append(
            batch.get("pair_id", torch.zeros_like(chunk)).to(device=device, dtype=torch.long)
        )
        no_flags_l.append(ds.is_non_overlapping(split, chunk).to(device=device).bool())
        if use_trade:
            tr = batch.get("trade")
            if tr is None or "trade_logits" not in out or "trade_levels" not in out:
                raise RuntimeError("trade evaluation requires trade labels and a model trade head")
            trade_acc["logits"].append(out["trade_logits"].detach())
            trade_acc["levels"].append(out["trade_levels"].detach())
            trade_acc["outcomes"].append(tr["outcomes"].detach())
            trade_acc["returns"].append(tr["returns_bps"].detach())
            trade_acc["tp"].append(tr["tp_targets_bps"].detach())
            trade_acc["sl"].append(tr["sl_targets_bps"].detach())
            trade_acc["valid"].append(tr["valid"].detach())
        gate = out["gate"].float()
        gate_sum += gate.sum(dim=0)
        gate_entropy_sum += (-(gate.clamp_min(1e-9) * gate.clamp_min(1e-9).log()).sum(dim=-1)).sum()

        if progress_every_seconds > 0:
            now = __import__("time").time()
            if now - last_progress >= progress_every_seconds:
                last_progress = now
                elapsed = now - t_eval0
                sps = seen / max(elapsed, 1e-9)
                eta = (n_eval_anchors - seen) / max(sps, 1e-9)
                print(
                    f"[{progress_label}] {seen / max(n_eval_anchors, 1) * 100:5.1f}% "
                    f"| {seen:,}/{n_eval_anchors:,} samples | loss {loss_acc['total'] / max(seen, 1):.4f} "
                    f"| {sps:,.0f} samp/s | elapsed {int(elapsed)}s | eta {int(round(eta))}s",
                    flush=True,
                )

    n_seen = max(seen, 1)
    split_sizes = {k: int(v.numel()) for k, v in ds.split_anchors.items()}
    usable = int(sum(split_sizes.values()))
    pool_size = int(ds.split_anchors[split].numel())
    pairs = list(getattr(ds, "pairs", [ds.pair]))
    if hasattr(ds, "pair_ids"):
        pair_emb_ids = [int(i) for i in ds.pair_ids]
    else:
        pair_emb_ids = [int(getattr(ds, "pair_id", 0))]
    metrics: dict = {
        "split": split,
        "n_samples": int(anchors.numel()),
        "seed": seed,
        "dataset": {
            "pair": ds.pair,
            "pairs": pairs,
            "pair_ids": pair_emb_ids,
            "anchor": ds.anchor,
            "anchor_rows": int(ds.anchor_rows),
            "split_anchor_counts": split_sizes,
            "usable_split_anchors": usable,
            "excluded_anchors": int(ds.anchor_rows - usable),
            "split_pool_anchors": pool_size,
            "evaluated_anchors": int(anchors.numel()),
            "evaluated_fraction_of_split": float(anchors.numel() / max(pool_size, 1)),
            "non_overlap_stride": int(getattr(ds, "non_overlap_stride", 1)),
        },
        "baselines": {
            "climatology_train_anchors": baselines["n_anchors"],
            "direction_prior_train_anchors": baselines["direction_n"],
            "direction_prior": {k: float(v) for k, v in zip(dir_names, direction_prior)},
            "trade_prior_train_anchors": int(baselines.get("trade_n", 0)),
            "trade_prior": (
                {
                    name: dict(zip(TRADE_CLASSES, [float(x) for x in baselines["trade_prior"][d]]))
                    for d, name in ((LONG, "LONG"), (SHORT, "SHORT"))
                }
                if use_trade else {}
            ),
            "trade_level_means_bps": (
                {
                    name: {
                        "tp": float(baselines["trade_level_means"][d, 0]),
                        "sl": float(baselines["trade_level_means"][d, 1]),
                    }
                    for d, name in ((LONG, "LONG"), (SHORT, "SHORT"))
                }
                if use_trade else {}
            ),
        },
        "loss": loss_acc["total"] / n_seen,
        "loss_parts": {k: v / n_seen for k, v in loss_acc.items() if k != "total"},
        "forecast": {},
        "overall": {},
    }
    forecast_tensors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for tf in tfs:
        pred = torch.cat(preds[tf], dim=0)
        y = torch.cat(ys[tf], dim=0)
        v = torch.cat(vs[tf], dim=0)
        forecast_tensors[tf] = (pred, y, v)
        metrics["forecast"][tf] = _tf_metrics(pred, y, v, ds.horizons[tf], qs, clim=clim_q.get(tf))
        metrics["forecast"][tf]["horizons"] = list(ds.horizons[tf])

    pooled_list = [metrics["forecast"][tf]["pooled"] for tf in tfs if metrics["forecast"][tf]["pooled"]]
    if pooled_list:
        metrics["overall"] = {
            "pinball": sum(p["pinball"] for p in pooled_list) / len(pooled_list),
            "zero_pinball": sum(p["zero_pinball"] for p in pooled_list) / len(pooled_list),
            "pinball_skill_vs_zero": sum(p["pinball_skill_vs_zero"] for p in pooled_list) / len(pooled_list),
            "clim_pinball": sum(p.get("clim_pinball", float("nan")) for p in pooled_list) / len(pooled_list),
            "pinball_skill_vs_clim": sum(p.get("pinball_skill_vs_clim", 0.0) for p in pooled_list) / len(pooled_list),
            "median_rmse": sum(p["median_rmse"] for p in pooled_list) / len(pooled_list),
            "median_mae": sum(p["median_mae"] for p in pooled_list) / len(pooled_list),
            "rmse_skill_vs_zero": sum(p.get("rmse_skill_vs_zero", 0.0) for p in pooled_list) / len(pooled_list),
            "coverage": sum(p["coverage"] for p in pooled_list) / len(pooled_list),
            "interval_width": sum(p["interval_width"] for p in pooled_list) / len(pooled_list),
            "tfs_rmse_better_than_zero": int(sum(1 for p in pooled_list if p.get("rmse_skill_vs_zero", 0.0) > 0.0)),
            "tfs_rmse_better_by_1pct": int(sum(1 for p in pooled_list if p.get("rmse_skill_vs_zero", 0.0) > 0.01)),
            "n_timeframes": len(pooled_list),
        }

    d_logits = torch.cat(dir_logits, dim=0)
    d_labels = torch.cat(dir_labels_l, dim=0)
    d_valid = torch.cat(dir_valid_l, dim=0)
    pair_ids_all = torch.cat(pair_ids_l, dim=0)
    no_mask_all = torch.cat(no_flags_l, dim=0).bool()
    dh, _ = direction_index(cfg, ds.horizons)
    dir_meta = {
        "anchor_timeframe": anchor,
        "horizon_candles": int(dh),
        "direction_cost_bps": float(s["direction_cost_bps"]),
        "quantiles": qs,
    }
    d_metrics = _direction_metrics(
        d_logits, d_labels, d_valid, prior=direction_prior
    )
    d_metrics.update(dir_meta)
    per_pair: dict[str, dict] = {}
    for pname, pid in zip(pairs, pair_emb_ids):
        pm = pair_ids_all == pid
        if not bool(pm.any().item()):
            continue
        pm_info = _direction_metrics(
            d_logits[pm], d_labels[pm], d_valid[pm], prior=direction_prior
        )
        if pm_info:
            per_pair[pname] = {
                k: pm_info.get(k)
                for k in (
                    "n", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc",
                    "brier", "log_loss", "baseline_prior_accuracy",
                    "accuracy_gain_vs_prior_pp", "brier_improvement_vs_prior",
                    "log_loss_improvement_vs_prior", "predicted_pct", "class_support_pct",
                )
                if k in pm_info
            }
            per_pair[pname]["n_anchors"] = int(pm.sum().item())
    if per_pair:
        d_metrics["per_pair"] = per_pair
    metrics["direction"] = d_metrics

    tr_ready = bool(use_trade and trade_acc["logits"])
    tr_tensors = None
    if tr_ready:
        tr_tensors = (
            torch.cat(trade_acc["logits"], dim=0),
            torch.cat(trade_acc["levels"], dim=0),
            torch.cat(trade_acc["outcomes"], dim=0),
            torch.cat(trade_acc["returns"], dim=0),
            torch.cat(trade_acc["tp"], dim=0),
            torch.cat(trade_acc["sl"], dim=0),
            torch.cat(trade_acc["valid"], dim=0),
        )
        tm = _trade_metrics(
            *tr_tensors,
            tp_bps=tset["tp_bps"],
            sl_bps=tset["sl_bps"],
            cost_bps=tset["cost_bps"],
            prior=baselines.get("trade_prior"),
            level_means=baselines.get("trade_level_means"),
        )
        if tm:
            tm.update({
                "anchor_timeframe": anchor,
                "horizon_candles": int(tset["horizon_candles"]),
                "horizon_seconds": int(ds.anchor_duration_sec) * int(tset["horizon_candles"]),
            })
            metrics["trade"] = tm

    # Fixed non-overlapping evaluation subset (stride >= max label horizon
    # per pair), so overlapping forward-return windows cannot inflate counts.
    n_no = int(no_mask_all.sum().item())
    no_block: dict = {
        "definition": (
            "fixed chronological subset of each split per pair: every stride-th valid "
            "anchor where stride >= max(direction horizon, trade horizon) candles"
        ),
        "stride": int(getattr(ds, "non_overlap_stride", 1)),
        "n_anchors": n_no,
        "n_evaluated_anchors": int(anchors.numel()),
        "pairs": pairs,
        "forecast": {},
        "direction": {},
    }
    if n_no > 0:
        no_dir = _direction_metrics(
            d_logits[no_mask_all], d_labels[no_mask_all], d_valid[no_mask_all],
            prior=direction_prior,
        )
        if no_dir:
            no_dir.update(dir_meta)
            no_block["direction"] = no_dir
        for tf in tfs:
            pred, y, v = forecast_tensors[tf]
            v_no = v.bool() & no_mask_all[:, None]
            stats_no = _tf_metrics(pred, y, v_no, ds.horizons[tf], qs, clim=clim_q.get(tf))
            stats_no["horizons"] = list(ds.horizons[tf])
            no_block["forecast"][tf] = stats_no
        if tr_tensors is not None:
            tr_valid_no = tr_tensors[-1].bool() & no_mask_all
            tmn = _trade_metrics(
                tr_tensors[0], tr_tensors[1], tr_tensors[2], tr_tensors[3],
                tr_tensors[4], tr_tensors[5], tr_valid_no,
                tp_bps=tset["tp_bps"],
                sl_bps=tset["sl_bps"],
                cost_bps=tset["cost_bps"],
                prior=baselines.get("trade_prior"),
                level_means=baselines.get("trade_level_means"),
            )
            if tmn:
                tmn.update({
                    "anchor_timeframe": anchor,
                    "horizon_candles": int(tset["horizon_candles"]),
                    "horizon_seconds": int(ds.anchor_duration_sec) * int(tset["horizon_candles"]),
                })
                no_block["trade"] = tmn
    metrics["non_overlap"] = no_block

    mean_gate = gate_sum / n_seen
    experts = list(getattr(model, "expert_names", [f"e{i}" for i in range(model.n_experts)]))
    metrics["gate"] = {
        "experts": experts,
        "mean_weights": {name: float(w.item()) for name, w in zip(experts, mean_gate)},
        "entropy": float((gate_entropy_sum / n_seen).item()),
        "max_share": float(mean_gate.max().item()),
        "uniform_share": float(1.0 / model.n_experts),
    }
    if verbose:
        ov = metrics.get("overall", {})
        tm = metrics.get("trade", {})
        tp = tm.get("policy", {})
        auc_val = d_metrics.get("roc_auc")
        auc_txt = "nan" if auc_val is None else f"{float(auc_val):.4f}"
        print(
            f"[eval:{split}] n={anchors.numel()} loss={metrics['loss']:.4f} "
            f"pinball={ov.get('pinball', float('nan')):.4f} rmse={ov.get('median_rmse', float('nan')):.4f} "
            f"cov={ov.get('coverage', float('nan')):.3f} dir_acc={d_metrics.get('accuracy', float('nan')):.4f} "
            f"auc={auc_txt} trade_ce={metrics['loss_parts'].get('trade_ce', float('nan')):.4f} "
            f"trades={tp.get('n_trades', 0)} net_bps={tp.get('avg_net_bps_per_trade') or 0.0:+.3f}",
            flush=True,
        )
    return metrics
