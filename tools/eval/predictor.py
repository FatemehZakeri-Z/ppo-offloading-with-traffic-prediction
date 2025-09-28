# E:\PPO-new\tools\eval\predictor.py
from pathlib import Path
import pandas as pd
import numpy as np

class CSVPlaybackPredictor:
    """
    پیش‌بینی آفلاین از فایل خروجی pred_one_day.csv
    - برای هر گام زمانیِ محیط، یک اسکالر congestion برمی‌گرداند.
    - تعریف congestion: میانگینِ flow بین سنسورها (قابل تغییر به میانگینِ چند سنسور منتخب).
    """
    def __init__(self, pred_csv: Path, agg: str = "mean"):
        self.df = pd.read_csv(pred_csv, index_col=0, parse_dates=True)
        # به یک سریِ اسکالر تبدیل می‌کنیم:
        if agg == "mean":
            self.series = self.df.mean(axis=1)
        elif agg == "median":
            self.series = self.df.median(axis=1)
        else:
            raise ValueError("agg must be 'mean' or 'median'")
        self.values = self.series.to_numpy().astype(np.float32)
        # مقیاس‌بندی به [0,1] برای ساخت ضریب拥堵
        v = self.values
        self.min_v = float(np.percentile(v, 5))
        self.max_v = float(np.percentile(v, 95))
        self.den = max(1e-6, self.max_v - self.min_v)

    def get_flow(self, t: int) -> float:
        if len(self.values) == 0:
            return 0.0
        return float(self.values[t % len(self.values)])

    def get_congestion_factor(self, t: int) -> float:
        """
        خروجی در [0,1]: هرچه بزرگ‌تر =拥堵 (ترافیک) بیش‌تر.
        """
        x = self.get_flow(t)
        z = (x - self.min_v) / self.den
        z = max(0.0, min(1.0, z))
        return z

    def get_bandwidth_scale(self, t: int, beta: float = 0.6) -> float:
        """
        نگاشت拥堵→کاهش پهنای‌باند موثر. beta (0..1): شدت کاهش.
        scale = 1 - beta * congestion
        """
        c = self.get_congestion_factor(t)
        return float(max(0.05, 1.0 - beta * c))
