# E:\PPO-new\tools\eval\predict_one_day.py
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

    # از انتهای اسپلیت تست، حدود 288 رکورد (24h با 5min) می‌گیریم
    T_per_day = 288
    X_all = data.X_test[-T_per_day:]   # [D, seq_len, N, 1]
    ts_all = data.timestamps[ len(data.X_train)+len(data.X_val) + (len(data.X_test)-T_per_day) + (horizon-1) :
                              len(data.X_train)+len(data.X_val) + len(data.X_test) + (horizon-1) ]

    preds, trues = [], []
    with torch.no_grad():
        for i in range(X_all.shape[0]):
            X = torch.from_numpy(X_all[i:i+1]).float().to(DEVICE)  # [1,T,N,1]
            Y_hat = model(X).squeeze(0).squeeze(0).squeeze(-1)     # [N]
            preds.append(Y_hat.cpu().numpy())

    preds = np.stack(preds, axis=0)  # [D, N]
    # برعکس‌مقیاس
    preds = preds * scaler_std.cpu().numpy() + scaler_mean.cpu().numpy()

    # ساخت DataFrame با ایندکس زمانی
    sensors = data.sensors
    df_pred = pd.DataFrame(preds, index=pd.to_datetime(ts_all), columns=sensors)
    df_pred.index.name = "timestamp"

    out_csv = OUT_DIR / "pred_one_day.csv"
    df_pred.to_csv(out_csv)
    print(f"[OK] saved: {out_csv}")

    # اگر خواستی فقط چند سنسور نمونه خروجی بگیری:
    sample_ids = sensors[:5]
    df_pred[sample_ids].to_csv(OUT_DIR / "pred_one_day_sample5.csv")
    print(f"[OK] saved sample 5 sensors: {OUT_DIR / 'pred_one_day_sample5.csv'}")

if __name__ == "__main__":
    main()
