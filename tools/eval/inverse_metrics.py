# E:\PPO-new\tools\eval\inverse_metrics.py
from pathlib import Path
import torch, json
import numpy as np
import pandas as pd

from models.dcrnn_pytorch import DCRNN
from tools.data_prep.dcrnn_loader import DCRNNDataset

OUT_DIR = Path(r"E:\PPO-new\tools\data_prep\out\d07_2018_08")
WIDE     = OUT_DIR / "traffic_total_flow_wide.parquet"
SENSOR_IDS = OUT_DIR / "sensor_ids.json"
ADJ      = OUT_DIR / "adj_mx.npy"
CKPT     = OUT_DIR / "dcrnn_best.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    # همان هایپرها
    seq_len, horizon, hidden_dim, cheb_K = 12, 12, 64, 3

    data = DCRNNDataset(WIDE, SENSOR_IDS, seq_len=seq_len, horizon=horizon,
                        split_ratio=(0.7,0.1,0.2), min_obs_ratio=0.7, fillna='ffill')

    adj = np.load(ADJ)
    model = DCRNN(adj, num_nodes=len(data.sensors),
                  input_dim=1, hidden_dim=hidden_dim, cheb_K=cheb_K, horizon=1).to(DEVICE)

    ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)

    model.load_state_dict(ckpt["model"])
    model.eval()

    scaler_mean = torch.tensor(ckpt["scaler_mean"], dtype=torch.float32, device=DEVICE)  # [N]
    scaler_std  = torch.tensor(ckpt["scaler_std"],  dtype=torch.float32, device=DEVICE)  # [N]

    # یک batch از تست
    X = torch.from_numpy(data.X_test[:64]).float().to(DEVICE)   # [B,T,N,1]
    Y = torch.from_numpy(data.Y_test[:64]).float().to(DEVICE)   # [B,1,N,1]

    with torch.no_grad():
        Y_hat = model(X)   # [B,1,N,1]

    # بردن به مقیاس واقعی: y = z*std + mean
    # Y, Y_hat شکل [B,1,N,1] دارند
    Y_real     = Y.squeeze(-1).squeeze(1)      # [B,N]
    Yhat_real  = Y_hat.squeeze(-1).squeeze(1)  # [B,N]

    Y_real     = Y_real * scaler_std + scaler_mean
    Yhat_real  = Yhat_real * scaler_std + scaler_mean

    mae_real = torch.mean(torch.abs(Yhat_real - Y_real)).item()
    rmse_real = torch.sqrt(torch.mean((Yhat_real - Y_real)**2)).item()
    print(f"[REAL] MAE: {mae_real:.3f} veh/5min | RMSE: {rmse_real:.3f} veh/5min")

if __name__ == "__main__":
    main()
