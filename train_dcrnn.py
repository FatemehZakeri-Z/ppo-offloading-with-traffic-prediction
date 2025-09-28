# E:\PPO-new\train_dcrnn.py
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import random
import time

from tools.data_prep.dcrnn_loader import DCRNNDataset
from models.dcrnn_pytorch import DCRNN

# --------- مسیرهای ورودی/خروجی ----------
OUT_DIR = Path(r"E:\PPO-new\tools\data_prep\out\d07_2018_08")
WIDE = OUT_DIR / "traffic_total_flow_wide.parquet"
SENSOR_IDS = OUT_DIR / "sensor_ids.json"
ADJ = OUT_DIR / "adj_mx.npy"

# --------- Device ----------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --------- Helper: DataLoader با لاگ ----------
def to_loader(X, Y, batch=64, shuffle=False, tag=""):
    X_t = torch.from_numpy(X).float()
    Y_t = torch.from_numpy(Y).float()
    ds = TensorDataset(X_t, Y_t)
    loader = DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        drop_last=False,
        num_workers=0,                 # ویندوز: 0
        persistent_workers=False,
        pin_memory=(DEVICE == "cuda"),
    )
    print(f"[LOADER {tag}] batches={len(loader)} | batch_size={batch} | num_workers=0")
    return loader

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    t0 = time.time()
    set_seed(42)

    # --------- Hyperparams ----------
    seq_len    = 12        # 1h history (5min * 12)
    horizon    = 12        # predict 1h ahead (point-wise)
    hidden_dim = 64
    cheb_K     = 3
    batch_size = 64
    epochs     = 10
    lr         = 1e-3
    log_every  = 50        # هر ۵۰ مینی‌بتچ لاگ چاپ می‌کنیم
    grad_clip  = 5.0

    print(f"[INFO] device={DEVICE}")
    if DEVICE == "cuda":
        print(f"[INFO] cuda device: {torch.cuda.get_device_name(0)}")

    # --------- Dataset ----------
    print("[INFO] loading dataset ...")
    data = DCRNNDataset(
        parquet_or_csv_path=WIDE,
        sensor_ids_path=SENSOR_IDS,
        seq_len=seq_len,
        horizon=horizon,
        split_ratio=(0.7, 0.1, 0.2),
        min_obs_ratio=0.7,
        fillna='ffill'
    )

    print(f"[INFO] sensors={len(data.sensors)} | seq_len={seq_len} | horizon={horizon}")
    print("X_train:", data.X_train.shape, "Y_train:", data.Y_train.shape)
    print("X_val:  ", data.X_val.shape,   "Y_val:  ", data.Y_val.shape)
    print("X_test: ", data.X_test.shape,  "Y_test: ", data.Y_test.shape)

    train_loader = to_loader(data.X_train, data.Y_train, batch=batch_size, shuffle=True,  tag="train")
    val_loader   = to_loader(data.X_val,   data.Y_val,   batch=batch_size, shuffle=False, tag="val")
    test_loader  = to_loader(data.X_test,  data.Y_test,  batch=batch_size, shuffle=False, tag="test")

    # --------- Graph ----------
    print("[INFO] loading adjacency ...")
    adj = np.load(ADJ)

    # --------- Model ----------
    print("[INFO] building model ...")
    model = DCRNN(
        adj_mx=adj,
        num_nodes=len(data.sensors),
        input_dim=1,
        hidden_dim=hidden_dim,
        cheb_K=cheb_K,
        horizon=1
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] params={n_params:,}")

    optim = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()  # MAE

    best_val = float("inf")
    print("[INFO] start training ...")
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss = 0.0

        for i, (X, Y) in enumerate(train_loader, 1):
            X = X.to(DEVICE)      # [B, T, N, 1]
            Y = Y.to(DEVICE)      # [B, 1, N, 1]
            optim.zero_grad(set_to_none=True)

            Y_hat = model(X)      # [B, 1, N, 1]
            loss = loss_fn(Y_hat, Y)
            loss.backward()

            # gradient clipping برای پایداری
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optim.step()

            tr_loss += loss.item() * X.size(0)

            if i % log_every == 0 or i == 1:
                with torch.no_grad():
                    mae_batch = torch.mean(torch.abs(Y_hat - Y)).item()
                print(f"[train] ep={ep:02d} step={i:04d}/{len(train_loader)} "
                      f"batch_mae={mae_batch:.4f} loss={loss.item():.4f}")
                if DEVICE == "cuda":
                    torch.cuda.synchronize()

        tr_loss /= len(train_loader.dataset)

        # --------- Validation ----------
        print(f"[val]   ep={ep:02d} ...")
        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for j, (X, Y) in enumerate(val_loader, 1):
                X, Y = X.to(DEVICE), Y.to(DEVICE)
                Y_hat = model(X)
                va_loss += loss_fn(Y_hat, Y).item() * X.size(0)
                if j % max(1, len(val_loader)//3) == 0:
                    print(f"[val]   ep={ep:02d} step={j:04d}/{len(val_loader)}")

        va_loss /= len(val_loader.dataset)
        print(f"[EP {ep:02d}] train MAE: {tr_loss:.4f} | val MAE: {va_loss:.4f} "
              f"| time: {time.time()-ep_t0:.1f}s")

        # --------- Save best ----------
        if va_loss < best_val:
            best_val = va_loss
            ckpt = OUT_DIR / "dcrnn_best.pt"
            torch.save({
                "model": model.state_dict(),
                "scaler_mean": data.scaler.mean_,
                "scaler_std": data.scaler.scale_,
                "sensors": data.sensors,
                "seq_len": seq_len,
                "horizon": horizon,
            }, ckpt)
            print(f"  ↳ saved best to {ckpt}")

        # آزادسازی احتمالی حافظهٔ GPU بین epochها
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # --------- Test ----------
    print("[INFO] evaluating on test set ...")
    model.eval()
    te_mae_sum, te_rmse_sum, n = 0.0, 0.0, 0
    with torch.no_grad():
        for X, Y in test_loader:
            X, Y = X.to(DEVICE), Y.to(DEVICE)
            Y_hat = model(X)
            mae = torch.mean(torch.abs(Y_hat - Y))
            rmse = torch.sqrt(torch.mean((Y_hat - Y) ** 2))
            bs = X.size(0)
            te_mae_sum += mae.item() * bs
            te_rmse_sum += rmse.item() * bs
            n += bs
    print(f"[TEST] MAE: {te_mae_sum/n:.4f} | RMSE: {te_rmse_sum/n:.4f}")
    print(f"[DONE] total_time={time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
