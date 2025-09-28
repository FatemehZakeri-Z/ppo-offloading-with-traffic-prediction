import matplotlib
matplotlib.use("Agg")
matplotlib.use("TkAgg")  # یا "Qt5Agg" بسته به سیستم
from run_methods_and_outputs.run_PPO import *
from utils import *

reward, ma_hit_rate, time, ma_all_hit_rate, args = run_ppo();
with open("./data/reward.txt", "a") as file:
    file.write(str(reward) + "\n")

with open("./data/hitrate.txt", "a") as file:
    file.write(str(ma_hit_rate) + "\n")

with open("./data/time.txt", "a") as file:
    file.write(str(time) + "\n")

with open("./data/all_hitrate.txt", "a") as file:
    file.write(str(ma_all_hit_rate) + "\n")
plot_rewards(reward, args, tag="train")
# plot_hit_rate(ma_hit_rate, args, tag="train")
plot_time(time, args, tag="train")
# plot_all_hit_rate(ma_all_hit_rate, args, tag="train")
# ---------------------------------------------------

