import json, numpy as np, matplotlib.pyplot as plt

def load_ep_stats(path):
    ep_delay, ep_drop = {}, {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ep = int(r.get("episode", 0))
            ep_delay.setdefault(ep, []).append(float(r.get("delay", 0.0)))
            ep_drop.setdefault(ep, []).append(int(r.get("dropped", 0)))
    eps = sorted(ep_delay.keys())
    mean_delay = [np.mean(ep_delay[e]) for e in eps]
    drop_ratio = [np.mean(ep_drop[e]) for e in eps]
    return eps, mean_delay, drop_ratio

eps1, d1, q1 = load_ep_stats(r"...\results\episode_logs\train_logs.jsonl")
eps2, d2, q2 = load_ep_stats(r".\baseline_logs\baseline.jsonl")

plt.figure(figsize=(7,4))
plt.plot(eps1, d1, label="RL")
plt.plot(eps2, d2, label="Baseline")
plt.xlabel("Episode"); plt.ylabel("Mean Delay"); plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig("delay_compare.png", bbox_inches="tight")

plt.figure(figsize=(7,4))
plt.plot(eps1, q1, label="RL")
plt.plot(eps2, q2, label="Baseline")
plt.xlabel("Episode"); plt.ylabel("Drop Ratio"); plt.grid(True); plt.legend()
plt.tight_layout(); plt.savefig("drop_compare.png", bbox_inches="tight")
