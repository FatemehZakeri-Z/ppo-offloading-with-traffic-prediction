from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path(r"E:\PPO-new\tools\data_prep\out\d07_2018_08")
pred = pd.read_csv(OUT/"pred_one_day_sample5.csv", parse_dates=["timestamp"]).set_index("timestamp")

plt.figure(figsize=(10,4))
for col in pred.columns[:3]:
    plt.plot(pred.index, pred[col], label=f"pred {col}")
plt.legend(); plt.title("Predictions (sample sensors)"); plt.tight_layout()
plt.savefig(OUT/"pred_one_day_sample_plot.png")
print("[OK] saved", OUT/"pred_one_day_sample_plot.png")
