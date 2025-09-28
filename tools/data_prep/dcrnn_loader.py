# E:\PPO-new\tools\data_prep\dcrnn_loader.py
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class DCRNNDataset:
    """
    لودر ساده برای DCRNN:
    - خواندن wide matrix (زمان × سنسور)
    - نرمال‌سازی per-sensor
    - ساخت X, Y با پنجره‌های گذشته/آینده
    """
    def __init__(self, parquet_or_csv_path, sensor_ids_path, seq_len=12, horizon=12,
                 split_ratio=(0.7, 0.1, 0.2), min_obs_ratio=0.7, fillna='ffill'):
        """
        parquet_or_csv_path: مسیر traffic_total_flow_wide.parquet یا CSV.GZ
        sensor_ids_path: فایل sensor_ids.json که ترتیب ستون‌ها رو مشخص می‌کنه
        seq_len: تعداد گام‌های ورودی (مثلاً 12 یعنی 1 ساعت با رزولوشن 5 دقیقه)
        horizon: افق پیش‌بینی (مثلاً 12 یعنی 1 ساعت جلوتر)
        split_ratio: نسبت‌های (train, val, test)
        min_obs_ratio: اگر درصد مشاهدات موجود در هر ردیف کمتر از این بود drop می‌کنیم
        fillna: یکی از {'ffill','bfill','zero'}
        """
        self.seq_len = seq_len
        self.horizon = horizon

        # سنسورها
        with open(sensor_ids_path, 'r', encoding='utf-8') as f:
            self.sensors = list(map(int, json.load(f)))

        p = Path(parquet_or_csv_path)
        if p.suffix == '.parquet':
            wide = pd.read_parquet(p)
        else:
            wide = pd.read_csv(p, index_col=0, parse_dates=True)

        # تضمین ترتیب ستون‌ها مطابق sensor_ids
        wide = wide.reindex(columns=self.sensors)

        # فیلتر بر اساس میزان مشاهده
        valid_ratio = 1.0 - wide.isna().mean(axis=1)
        wide = wide.loc[valid_ratio >= min_obs_ratio]

        # پرکردن خلاها
        if fillna == 'ffill':
            wide = wide.ffill().bfill()
        elif fillna == 'bfill':
            wide = wide.bfill().ffill()
        else:
            wide = wide.fillna(0.0)

        data = wide.to_numpy().astype(np.float32)  # [T, N]
        self.timestamps = wide.index.to_numpy()     # نگه‌داری تایم‌استمپ‌ها اختیاری

        # اسکیلر per-node
        self.scaler = StandardScaler(with_mean=True, with_std=True)
        data = self.scaler.fit_transform(data)      # هنوز [T, N]

        # ساخت X, Y به شکل [num_samples, seq_len, N, 1]
        X, Y = self._build_xy(data, seq_len, horizon)

        # اسپلیت زمانی
        n = X.shape[0]
        n_train = int(n * split_ratio[0])
        n_val   = int(n * split_ratio[1])
        n_test  = n - n_train - n_val

        self.X_train, self.Y_train = X[:n_train], Y[:n_train]
        self.X_val,   self.Y_val   = X[n_train:n_train+n_val], Y[n_train:n_train+n_val]
        self.X_test,  self.Y_test  = X[n_train+n_val:], Y[n_train+n_val:]

    def _build_xy(self, data, seq_len, horizon):
        T, N = data.shape
        X_list, Y_list = [], []
        for t in range(seq_len, T - horizon + 1):
            x = data[t - seq_len:t, :]  # [seq_len, N]
            y = data[t + horizon - 1, :]  # [N]
            X_list.append(x[:, :, None])  # -> [seq_len, N, 1]

            # 🔧 فقط یک بعدِ feature اضافه کن (نه دو تا):
            Y_list.append(y[:, None])  # [N] -> [N, 1]

        X = np.stack(X_list, axis=0).astype(np.float32)  # [M, seq_len, N, 1]
        Y = np.stack(Y_list, axis=0).astype(np.float32)  # [M, N, 1]
        Y = Y[:, None, :, :]  # -> [M, 1, N, 1]  ✔️
        return X, Y

