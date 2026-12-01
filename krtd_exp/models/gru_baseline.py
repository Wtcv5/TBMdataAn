"""B2: Multi-step residual GRU baseline (PyTorch, 3 random seeds).

Takes strictly historical window X in [t - L + 1, t] (L = 30 min):
- Train-standardized multivariate feature sequence (F channels)
- Plus drift-resistant local delta channels relative to anchor t for the 4 target
  temperatures and 2 control water temperatures (6 channels)
Predicts temperature-rise residuals dT_p(t + h) for all 4 targets x 3 horizons
simultaneously, trained with balanced SmoothL1Loss (normalized by Train delta_std)
and early stopping strictly on Val (2023 last 17 segments).
"""

from __future__ import annotations

import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from krtd_exp.config import CONTROL_WATER_COLS, GRU_SEEDS
from krtd_exp.dataset import SplitData, ThermalForecastDataset


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ThermalWindowDataset(Dataset):
    """Memory-efficient PyTorch Dataset slicing [t - L + 1 : t + 1] on the fly."""

    def __init__(
        self,
        split: SplitData,
        history_len: int,
        rel_channel_indices: list[int],
        delta_std: np.ndarray,
    ) -> None:
        self.split = split
        self.history_len = history_len
        self.rel_idx = np.asarray(rel_channel_indices, dtype=np.int64)
        self.delta_std = delta_std.astype(np.float32)  # (4, 3)

    def __len__(self) -> int:
        return self.split.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_i = int(self.split.sample_seg_idx[idx])
        t = int(self.split.sample_t[idx])
        arr = self.split.seg_arrays_scaled[s_i]
        x_win = arr[t - self.history_len + 1 : t + 1]  # (L, F)
        # Drift-resistant local trajectory relative to anchor t for target & water temps
        x_rel = x_win[:, self.rel_idx] - x_win[-1:, self.rel_idx]  # (L, 6)
        x_cat = np.concatenate([x_win, x_rel], axis=1)  # (L, F + 6)
        y_norm = self.split.y_delta[idx] / self.delta_std  # (4, 3)
        return torch.from_numpy(x_cat), torch.from_numpy(y_norm)


class MultiStepResidualGRU(nn.Module):
    """2-layer GRU encoder + LayerNorm MLP head for (4 targets x 3 horizons) residuals."""

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 96,
        num_layers: int = 2,
        dropout: float = 0.15,
        n_targets: int = 4,
        n_horizons: int = 3,
    ) -> None:
        super().__init__()
        self.n_targets = n_targets
        self.n_horizons = n_horizons
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_targets * n_horizons),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, input_dim)
        out, _ = self.gru(x)
        h_last = out[:, -1, :]  # (B, hidden_size)
        pred = self.head(h_last)
        return pred.view(-1, self.n_targets, self.n_horizons)


@torch.no_grad()
def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    delta_std: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float]:
    model.eval()
    criterion = nn.SmoothL1Loss(beta=0.5, reduction="sum")
    preds = []
    total_loss = 0.0
    total_elems = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pb = model(xb)
        total_loss += float(criterion(pb, yb).item())
        total_elems += yb.numel()
        preds.append(pb.cpu().numpy())
    pred_norm = np.concatenate(preds, axis=0)  # (N, 4, 3)
    pred_delta = pred_norm * delta_std[None, :, :]
    return pred_delta.astype(np.float32), total_loss / max(total_elems, 1)


def _train_single_seed(
    dataset: ThermalForecastDataset,
    seed: int,
    rel_channel_indices: list[int],
    hidden_size: int = 96,
    num_layers: int = 2,
    dropout: float = 0.15,
    batch_size: int = 512,
    max_epochs: int = 25,
    patience: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    _set_seed(seed)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ds = ThermalWindowDataset(dataset.train, dataset.history_len, rel_channel_indices, dataset.delta_std)
    va_ds = ThermalWindowDataset(dataset.val, dataset.history_len, rel_channel_indices, dataset.delta_std)
    te_ds = ThermalWindowDataset(dataset.test, dataset.history_len, rel_channel_indices, dataset.delta_std)

    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=g)
    va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False)

    input_dim = len(dataset.feature_cols) + len(rel_channel_indices)
    model = MultiStepResidualGRU(
        input_dim=input_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        n_targets=len(dataset.target_cols),
        n_horizons=len(dataset.horizons),
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)
    criterion = nn.SmoothL1Loss(beta=0.5)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for xb, yb in tr_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pb = model(xb)
            loss = criterion(pb, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(xb)
            tr_n += len(xb)

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)
        _, va_loss = _predict_loader(model, va_loader, dataset.delta_std, device)

        if va_loss < best_val_loss - 1e-5:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == 0 or no_improve >= patience:
            print(
                f"  [B2 GRU seed={seed}] epoch {epoch:02d}/{max_epochs} | "
                f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )
        if no_improve >= patience:
            print(f"  [B2 GRU seed={seed}] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    pred_te_delta, _ = _predict_loader(model, te_loader, dataset.delta_std, device)
    y_pred_test = dataset.test.y_base[:, :, None] + pred_te_delta

    seed_meta = {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "elapsed_sec": round(time.time() - t0, 2),
        "device": str(device),
    }
    return y_pred_test.astype(np.float32), seed_meta


def run_gru_baseline(
    dataset: ThermalForecastDataset,
    seeds: list[int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Train B2 GRU across multiple random seeds and return all per-seed Test predictions.

    Returns:
      y_pred_seeds: shape (n_seeds, N_test, 4, 3) in degrees C
      meta: training summary per seed
    """
    seeds = list(seeds or GRU_SEEDS)
    col_to_idx = {c: i for i, c in enumerate(dataset.feature_cols)}
    rel_indices = list(dataset.target_indices) + [col_to_idx[c] for c in CONTROL_WATER_COLS]

    t_all = time.time()
    seed_preds = []
    seed_metas = []
    for seed in seeds:
        print(f"[B2 GRU] Training seed={seed} ...")
        yp, sm = _train_single_seed(dataset, seed=seed, rel_channel_indices=rel_indices)
        seed_preds.append(yp)
        seed_metas.append(sm)

    y_pred_seeds = np.stack(seed_preds, axis=0)  # (S, N_test, 4, 3)
    meta = {
        "seeds": seeds,
        "per_seed": seed_metas,
        "elapsed_sec": round(time.time() - t_all, 2),
    }
    print(f"[B2 GRU] Finished {len(seeds)} seeds in {meta['elapsed_sec']:.1f}s.")
    return y_pred_seeds, meta
