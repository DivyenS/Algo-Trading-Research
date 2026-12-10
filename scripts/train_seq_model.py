"""Train, compare, export to ONNX, and register ``seq_triple_barrier`` (LSTM & TCN).

Run with PyTorch + ONNX in an ephemeral uv environment (keeps engine Docker image CPU-only):

    $env:POSTGRES_HOST="localhost"
    $env:MLFLOW_TRACKING_URI="http://localhost:5000"
    uv run --with "torch>=2.5.0" --with "onnx>=1.17.0" python scripts/train_seq_model.py

Enforces hold-out rule (uses ONLY pre-holdout data ``< HOLDOUT_START = 2025-01-01``):
- Train fold: ``2016-01-01`` to ``2022-12-31`` (purged so no barrier touch ``t1 >= 2023-01-01``)
- Validation fold: ``2023-01-01`` to ``2024-12-31`` (early stopping, architecture choice, and
  ``P(up) - P(down) > threshold`` tuning on validation only)
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from common.db import create_db_engine
from engine.backtest.runner import get_git_hash
from engine.feature_store import load_adjusted_bars, load_universe_sector_maps
from engine.ml.registry import log_model_with_metadata
from engine.ml.seq_triple_barrier import (
    DEFAULT_SEQ_LEN,
    SEQ_FEATURE_COLUMNS,
    OnnxSequencePredictor,
    SeqTripleBarrierStrategy,
    SequenceTripleBarrierPyfuncModel,
    build_causal_sequences,
    build_symbol_vocab,
    fit_sequence_scaler,
    persist_seq_triple_barrier_validation_backtest,
    tune_edge_threshold_on_validation,
)
from engine.settings import EngineSettings
from engine.strategies._helpers import load_etf_symbols
from features.feature_set import build_feature_set
from features.labels import triple_barrier

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class LSTMTripleBarrier(nn.Module):
    """2-layer LSTM (hidden=64) + dim-8 symbol embedding -> 3-class triple-barrier logits."""

    def __init__(
        self,
        n_features: int,
        n_symbols: int,
        *,
        emb_dim: int = 8,
        hidden: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.sym_emb = nn.Embedding(n_symbols + 1, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=n_features + emb_dim,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: torch.Tensor, sym_id: torch.Tensor) -> torch.Tensor:
        emb = self.sym_emb(sym_id).unsqueeze(1).expand(-1, x.size(1), -1)
        out, _ = self.lstm(torch.cat([x, emb], dim=-1))
        logits: torch.Tensor = self.head(out[:, -1, :])
        return logits


class CausalTCNBlock(nn.Module):
    """Dilated causal 1D residual block (left-padded only -> zero future leakage)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.downsample: nn.Module = (
            nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.drop(self.act(self.conv1(h)))
        h = nn.functional.pad(h, (self.pad, 0))
        h = self.drop(self.act(self.conv2(h)))
        out: torch.Tensor = self.act(h + self.downsample(x))
        return out


class TCNTripleBarrier(nn.Module):
    """4-block dilated causal TCN (channels=64, dilations 1/2/4/8) + dim-8 symbol embedding."""

    def __init__(
        self,
        n_features: int,
        n_symbols: int,
        *,
        emb_dim: int = 8,
        channels: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.sym_emb = nn.Embedding(n_symbols + 1, emb_dim, padding_idx=0)
        self.net = nn.Sequential(
            CausalTCNBlock(
                n_features + emb_dim, channels, kernel_size=3, dilation=1, dropout=dropout
            ),
            CausalTCNBlock(channels, channels, kernel_size=3, dilation=2, dropout=dropout),
            CausalTCNBlock(channels, channels, kernel_size=3, dilation=4, dropout=dropout),
            CausalTCNBlock(channels, channels, kernel_size=3, dilation=8, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Dropout(dropout),
            nn.Linear(channels, 3),
        )

    def forward(self, x: torch.Tensor, sym_id: torch.Tensor) -> torch.Tensor:
        emb = self.sym_emb(sym_id).unsqueeze(1).expand(-1, x.size(1), -1)
        h = torch.cat([x, emb], dim=-1).transpose(1, 2)  # (B, C, T)
        h_last = self.net(h)[:, :, -1]
        logits: torch.Tensor = self.head(h_last)
        return logits


def _train_torch_model(
    model: nn.Module,
    *,
    x_tr: np.ndarray,
    s_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    s_va: np.ndarray,
    y_va: np.ndarray,
    class_weights: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    label: str,
) -> tuple[nn.Module, dict[str, Any]]:
    model = model.to(device)
    tr_ds = TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(s_tr), torch.from_numpy(y_tr))
    va_ds = TensorDataset(torch.from_numpy(x_va), torch.from_numpy(s_va), torch.from_numpy(y_va))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_val_loss = float("inf")
    best_macro_f1 = 0.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []
    wait = 0
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        for xb, sb, yb in tr_loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb, sb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * len(yb)
        tr_loss = tr_loss_sum / len(tr_ds)

        model.eval()
        va_loss_sum = 0.0
        preds_all: list[np.ndarray] = []
        with torch.no_grad():
            for xb, sb, yb in va_loader:
                xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
                logits = model(xb, sb)
                va_loss_sum += float(criterion(logits, yb).item()) * len(yb)
                preds_all.append(logits.argmax(dim=1).cpu().numpy())
        va_loss = va_loss_sum / len(va_ds)
        y_pred = np.concatenate(preds_all)
        macro_f1 = float(f1_score(y_va, y_pred, average="macro", zero_division=0))
        history.append(
            {"epoch": float(ep), "train_loss": tr_loss, "val_loss": va_loss, "val_f1": macro_f1}
        )
        print(
            f"  [{label}] ep={ep:02d}  train_loss={tr_loss:.4f}  val_loss={va_loss:.4f}  "
            f"val_macro_f1={macro_f1:.4f}  ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_macro_f1 = macro_f1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(
                    f"  [{label}] early stopping at epoch {ep} (best ep={best_epoch})", flush=True
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), {
        "best_val_loss": best_val_loss,
        "best_val_macro_f1": best_macro_f1,
        "best_epoch": best_epoch,
        "train_seconds": time.perf_counter() - t0,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & register seq_triple_barrier")
    parser.add_argument("--epochs", type=int, default=20, help="Max epochs per architecture")
    parser.add_argument("--batch-size", type=int, default=512, help="Training batch size")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--arch",
        type=str,
        choices=("both", "lstm", "tcn"),
        default="both",
        help="Architectures to train (default both: compares LSTM & TCN on validation)",
    )
    parser.add_argument("--reports-dir", type=str, default="reports", help="Reports output dir")
    parser.add_argument(
        "--model-card",
        type=str,
        default="docs/model_cards/seq_triple_barrier.md",
        help="Model card path",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = EngineSettings()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", cfg.mlflow_tracking_uri)
    start_d = cfg.history_start
    val_start_d = date(2023, 1, 1)
    end_d = date(cfg.holdout_start.year - 1, 12, 31)
    assert end_d < cfg.holdout_start, "hold-out rule violated!"

    print(
        f"seq_triple_barrier training on {device} "
        f"(train {start_d}..2022-12-31, val {val_start_d}..{end_d}, MLflow={tracking_uri})",
        flush=True,
    )

    db_engine = create_db_engine(cfg)
    try:
        start_dt = datetime(start_d.year, start_d.month, start_d.day, 0, 0, tzinfo=UTC)
        end_dt = datetime(end_d.year, end_d.month, end_d.day, 23, 59, 59, tzinfo=UTC)
        bars = load_adjusted_bars(db_engine, start=start_dt, end=end_dt)
    finally:
        db_engine.dispose()

    sector_map, sector_etf_map = load_universe_sector_maps()
    features = build_feature_set(
        bars,
        version=cfg.feature_set_version,
        sector_map=sector_map,
        sector_etf_map=sector_etf_map,
    )
    etf_syms = load_etf_symbols()
    stock_mask = ~bars.index.get_level_values("symbol").isin(etf_syms)
    stock_bars = bars.loc[stock_mask]
    stock_feats = features.loc[stock_mask]

    # Triple-barrier labels (side=+1 -> 3 classes: 0=down, 1=timeout, 2=up)
    events = pd.DataFrame(index=stock_bars.index)
    events["side"] = 1
    tb = triple_barrier(events, stock_bars["close"], pt_mult=2.0, sl_mult=1.0, max_holding=10)
    tb["class_idx"] = tb["label_3class"].map({-1: 0, 0: 1, 1: 2}).astype(np.int64)

    val_ts = pd.Timestamp(val_start_d, tz="UTC")
    train_feats_only = stock_feats.loc[stock_feats.index.get_level_values("ts") < val_ts]
    feat_mean, feat_std = fit_sequence_scaler(train_feats_only, SEQ_FEATURE_COLUMNS)
    symbol_to_idx = build_symbol_vocab(
        [str(s) for s in stock_feats.index.get_level_values("symbol").unique().tolist()]
    )

    x_all, s_all, seq_idx = build_causal_sequences(
        stock_feats,
        feature_columns=SEQ_FEATURE_COLUMNS,
        symbol_to_idx=symbol_to_idx,
        feat_mean=feat_mean,
        feat_std=feat_std,
        seq_len=DEFAULT_SEQ_LEN,
    )
    tb_aligned = tb.reindex(seq_idx)
    valid = tb_aligned["class_idx"].notna().to_numpy()
    x_all, s_all, seq_idx, tb_aligned = (
        x_all[valid],
        s_all[valid],
        seq_idx[valid],
        tb_aligned.loc[valid],
    )
    y_all = tb_aligned["class_idx"].to_numpy(dtype=np.int64)
    ts_level = seq_idx.get_level_values("ts")
    t1_level = pd.DatetimeIndex(tb_aligned["t1"])

    # Purge training rows whose barrier touch t1 >= val_start
    tr_mask = (ts_level < val_ts) & (t1_level < val_ts)
    va_mask = ts_level >= val_ts

    counts = np.bincount(y_all[tr_mask], minlength=3).astype(np.float64)
    class_weights = torch.tensor(
        counts.sum() / (3.0 * np.maximum(counts, 1.0)), dtype=torch.float32
    )
    print(
        f"Sequences: train={int(tr_mask.sum()):,}, val={int(va_mask.sum()):,} | "
        f"train class counts (down/to/up)={counts.astype(int).tolist()}",
        flush=True,
    )

    # Train requested architectures (2-layer LSTM &/or dilated causal TCN)
    tcn_model: nn.Module | None = None
    tcn_info: dict[str, Any] | None = None
    lstm_model: nn.Module | None = None
    lstm_info: dict[str, Any] | None = None

    if args.arch in ("both", "tcn"):
        torch.manual_seed(args.seed)
        tcn_model, tcn_info = _train_torch_model(
            TCNTripleBarrier(len(SEQ_FEATURE_COLUMNS), len(symbol_to_idx)),
            x_tr=x_all[tr_mask],
            s_tr=s_all[tr_mask],
            y_tr=y_all[tr_mask],
            x_va=x_all[va_mask],
            s_va=s_all[va_mask],
            y_va=y_all[va_mask],
            class_weights=class_weights,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            label="TCN",
        )

    if args.arch in ("both", "lstm"):
        torch.manual_seed(args.seed)
        lstm_model, lstm_info = _train_torch_model(
            LSTMTripleBarrier(len(SEQ_FEATURE_COLUMNS), len(symbol_to_idx)),
            x_tr=x_all[tr_mask],
            s_tr=s_all[tr_mask],
            y_tr=y_all[tr_mask],
            x_va=x_all[va_mask],
            s_va=s_all[va_mask],
            y_va=y_all[va_mask],
            class_weights=class_weights,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            label="LSTM",
        )

    if lstm_model is not None and tcn_model is not None:
        assert lstm_info is not None and tcn_info is not None
        if lstm_info["best_val_loss"] <= tcn_info["best_val_loss"]:
            winner_arch, winner_model, winner_info = "lstm", lstm_model, lstm_info
        else:
            winner_arch, winner_model, winner_info = "tcn", tcn_model, tcn_info
        print(
            f"Validation comparison: LSTM loss={lstm_info['best_val_loss']:.4f} "
            f"(F1={lstm_info['best_val_macro_f1']:.4f}) vs "
            f"TCN loss={tcn_info['best_val_loss']:.4f} "
            f"(F1={tcn_info['best_val_macro_f1']:.4f}) -> Winner: {winner_arch.upper()}",
            flush=True,
        )
    elif lstm_model is not None and lstm_info is not None:
        winner_arch, winner_model, winner_info = "lstm", lstm_model, lstm_info
    else:
        assert tcn_model is not None and tcn_info is not None
        winner_arch, winner_model, winner_info = "tcn", tcn_model, tcn_info

    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = Path(tmpdir) / f"seq_triple_barrier_{winner_arch}.onnx"
        dummy_x = torch.zeros((1, DEFAULT_SEQ_LEN, len(SEQ_FEATURE_COLUMNS)), dtype=torch.float32)
        dummy_s = torch.zeros((1,), dtype=torch.int64)
        torch.onnx.export(
            winner_model,
            (dummy_x, dummy_s),
            str(onnx_path),
            input_names=["features", "symbol_id"],
            output_names=["logits"],
            dynamic_axes={
                "features": {0: "batch"},
                "symbol_id": {0: "batch"},
                "logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )

        # Verify numerical parity between PyTorch and ONNX Runtime CPU
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        sample_x = x_all[va_mask][:64]
        sample_s = s_all[va_mask][:64]
        with torch.no_grad():
            pt_logits = winner_model(torch.from_numpy(sample_x), torch.from_numpy(sample_s)).numpy()
        ort_logits = sess.run(["logits"], {"features": sample_x, "symbol_id": sample_s})[0]
        max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        assert max_abs_diff < 1e-4, f"ONNX parity failed: max_abs_diff={max_abs_diff}"
        print(f"ONNX CPU parity verified: max_abs_diff={max_abs_diff:.2e}", flush=True)

        # Tune P(up) - P(down) > threshold on validation fold
        predictor = OnnxSequencePredictor(onnx_path)
        va_probs = predictor.predict_proba(x_all[va_mask], s_all[va_mask])
        va_df = pd.DataFrame(
            {
                "p_down": va_probs[:, 0],
                "p_timeout": va_probs[:, 1],
                "p_up": va_probs[:, 2],
                "edge": va_probs[:, 2] - va_probs[:, 0],
            },
            index=seq_idx[va_mask],
        )
        best_th, th_table = tune_edge_threshold_on_validation(
            va_df, tb_aligned.loc[va_mask, "ret"], min_trades=20
        )
        print(f"Selected validation threshold: P(up) - P(down) > {best_th:.2f}", flush=True)

        # Validation-fold strategy backtest (2023-2024, after costs, using ONNX CPU inference)
        # Persisted via run_and_persist_backtest with in_sample_tuned=True (never combined).
        strat = SeqTripleBarrierStrategy(
            predictor=predictor.predict_proba,
            symbol_to_idx=symbol_to_idx,
            feat_mean=tuple(feat_mean),
            feat_std=tuple(feat_std),
            seq_len=DEFAULT_SEQ_LEN,
            threshold=best_th,
            etf_symbols=etf_syms,
        )
        reports_dir = Path(args.reports_dir)
        persist_engine = create_db_engine(cfg)
        try:
            persisted_bt = persist_seq_triple_barrier_validation_backtest(
                persist_engine,
                strat,
                bars=bars,
                features=features,
                val_start=val_start_d,
                val_end=end_d,
                warmup_start=date(2022, 8, 1),
                architecture=winner_arch,
                feature_set_version=cfg.feature_set_version,
                seed=args.seed,
                n_trials=2,
                reports_root=reports_dir / "runs",
            )
        finally:
            persist_engine.dispose()
        val_metrics = persisted_bt.metrics
        print(
            f"Persisted seq_triple_barrier validation backtest: run_id={persisted_bt.run_id} "
            f"(in_sample_tuned=True)",
            flush=True,
        )

        # Plot validation learning curves & write report when both architectures were trained
        report_path = reports_dir / "strategies" / "seq_triple_barrier.md"
        vn, vg = val_metrics["net"], val_metrics["gross"]
        if lstm_info is not None and tcn_info is not None:
            img_dir = reports_dir / "img"
            img_dir.mkdir(parents=True, exist_ok=True)
            chart_path = img_dir / "seq_triple_barrier_val.png"
            fig, ax = plt.subplots(figsize=(8.5, 4.2))
            l_hist = pd.DataFrame(lstm_info["history"])
            t_hist = pd.DataFrame(tcn_info["history"])
            ax.plot(l_hist["epoch"], l_hist["val_loss"], marker="o", label="LSTM Val Loss")
            ax.plot(t_hist["epoch"], t_hist["val_loss"], marker="s", label="TCN Val Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Class-Weighted Cross-Entropy Loss")
            ax.set_title("seq_triple_barrier: Validation Loss (2023-2024 Pre-Holdout)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(chart_path, dpi=140)
            plt.close(fig)

            report_path.parent.mkdir(parents=True, exist_ok=True)
            th_rows = [
                "| Threshold `P(up)-P(down)` | Signals | Mean Barrier Return | Signal IR |",
                "|---:|---:|---:|---:|",
                *[
                    f"| {row['threshold']:.2f} | {int(row['n_signals']):,} | "
                    f"{row['mean_ret'] * 100:+.3f}% | {row['signal_ir']:+.3f} |"
                    for _, row in th_table.iterrows()
                ],
            ]
            report_md = "\n".join(
                [
                    "# Strategy Report: `seq_triple_barrier`",
                    "",
                    f"- Train Fold: `{start_d}` to 2022-12-31 (purged `t1 < 2023-01-01`, "
                    f"{int(tr_mask.sum()):,} 60-day windows)",
                    f"- Validation Fold: `{val_start_d}` to `{end_d}` "
                    f"({int(va_mask.sum()):,} windows, strictly `< HOLDOUT_START`)",
                    f"- Selected Architecture: `{winner_arch.upper()}` (ONNX `opset=17`, "
                    f"CPU parity max diff {max_abs_diff:.2e})",
                    f"- Selected Threshold: `P(up) - P(down) > {best_th:.2f}`",
                    f"- Git Commit: `{get_git_hash()}`",
                    "",
                    "> Validation Caveat: Early stopping, architecture choice, and threshold "
                    "were chosen on `2023-2024`; true untouched out-of-sample evaluation happens "
                    "on `>= 2025-01-01` in the final hold-out evaluation.",
                    "",
                    "## 1. Architecture Comparison (Validation Fold `2023-2024`)",
                    "",
                    "| Metric | 2-Layer LSTM (hidden=64) | Dilated Causal TCN (ch=64) |",
                    "|---|---:|---:|",
                    "| Best Validation Loss (Class-Weighted CE) | "
                    f"{lstm_info['best_val_loss']:.4f} | "
                    f"{tcn_info['best_val_loss']:.4f} |",
                    f"| Best Validation Macro F1 | {lstm_info['best_val_macro_f1']:.4f} | "
                    f"{tcn_info['best_val_macro_f1']:.4f} |",
                    f"| Best Epoch | {lstm_info['best_epoch']} | {tcn_info['best_epoch']} |",
                    f"| Train Time (CPU/GPU) | {lstm_info['train_seconds']:.1f}s | "
                    f"{tcn_info['train_seconds']:.1f}s |",
                    "",
                    "## 2. Validation-Fold Strategy Performance (`2023-2024`, After Costs)",
                    "",
                    "| Metric | Value |",
                    "|---|---:|",
                    f"| Gross CAGR | {vg['cagr'] * 100:.2f}% |",
                    f"| **Net CAGR** | **{vn['cagr'] * 100:.2f}%** |",
                    f"| Annualised Volatility | {vn['annualised_volatility'] * 100:.2f}% |",
                    f"| **Net Sharpe** | **{vn['sharpe']:.2f}** |",
                    f"| Net Sortino | {vn['sortino']:.2f} |",
                    f"| Max Drawdown | {vn['max_drawdown'] * 100:.2f}% |",
                    f"| Annualised Turnover | {vn['turnover']:.2f}x |",
                    f"| Avg Gross Exposure | {vn['avg_exposure'] * 100:.2f}% |",
                    f"| Deflated Sharpe Ratio (n_trials=2) | {vn['deflated_sharpe_ratio']:.3f} |",
                    f"| Total Costs (USD on $100k) | ${val_metrics['costs']['total_costs']:,.2f} |",
                    "",
                    "## 3. Validation Edge Threshold Sweep & Learning Curve",
                    "",
                    *th_rows,
                    "",
                    "![Validation Loss](../img/seq_triple_barrier_val.png)",
                    "",
                ]
            )
            report_path.write_text(report_md, encoding="utf-8")

        # Register ONNX PyFunc model in MLflow & promote to @production
        py_model = SequenceTripleBarrierPyfuncModel(
            feature_columns=SEQ_FEATURE_COLUMNS,
            symbol_to_idx=symbol_to_idx,
            feat_mean=feat_mean,
            feat_std=feat_std,
            seq_len=DEFAULT_SEQ_LEN,
            threshold=best_th,
            feature_set_version=cfg.feature_set_version,
            architecture=winner_arch,
        )
        log_metrics: dict[str, float] = {
            "val_loss": float(winner_info["best_val_loss"]),
            "val_macro_f1": float(winner_info["best_val_macro_f1"]),
            "onnx_max_abs_diff": max_abs_diff,
            "best_threshold": best_th,
            "val_net_cagr": float(vn["cagr"]),
            "val_net_sharpe": float(vn["sharpe"]),
            "val_max_dd": float(vn["max_drawdown"]),
        }
        if lstm_info is not None:
            log_metrics["lstm_val_loss"] = float(lstm_info["best_val_loss"])
            log_metrics["lstm_val_macro_f1"] = float(lstm_info["best_val_macro_f1"])
        if tcn_info is not None:
            log_metrics["tcn_val_loss"] = float(tcn_info["best_val_loss"])
            log_metrics["tcn_val_macro_f1"] = float(tcn_info["best_val_macro_f1"])

        logged = log_model_with_metadata(
            py_model,
            feature_set_version=cfg.feature_set_version,
            train_range=(start_d, end_d),
            metrics=log_metrics,
            model_card_path=Path(args.model_card),
            model_name="seq_triple_barrier",
            registered_model_name="seq_triple_barrier",
            params={
                "architecture": winner_arch,
                "seq_len": DEFAULT_SEQ_LEN,
                "n_features": len(SEQ_FEATURE_COLUMNS),
                "emb_dim": 8,
                "threshold": best_th,
                "seed": args.seed,
            },
            artifacts={"onnx_model": onnx_path},
            experiment_name="seq-triple-barrier",
            tracking_uri=tracking_uri,
            promote_alias="production",
        )
        print(
            f"seq_triple_barrier registered: v{logged.model_version} (@{logged.alias}), "
            f"run_id={logged.run_id}, arch={winner_arch}, val_net_sharpe={vn['sharpe']:.2f}, "
            f"report={report_path}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
