# run_this/collect_metrics.py
import os
import json
import numpy as np

from envs.environment import RoadState
from run_this.baseline_binary import pick_best_full  # برای full-offload استفاده می‌کنیم
from methods.PPO_Discrete import PPO_discrete, Normalization, ReplayBuffer  # بعداً برای PPO

# -------------------------
# ۱) رانر عمومی برای هر policy
# -------------------------

def run_policy(env, policy_name, episodes, policy_fn, log_path):
    """
    env:   محیط RoadState
    policy_name: اسم روش (مثلاً "local_only" یا "random" یا "full_best" یا "ppo_proposed")
    episodes: تعداد اپیزود
    policy_fn(env, state) -> action
    log_path: مسیر فایل JSONL خروجی
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # فایل رو خالی کن
    with open(log_path, "w", encoding="utf-8") as f:
        pass

    for ep in range(1, episodes + 1):
        s = env.reset()
        done = False

        delays = []
        drops = []
        rewards = []
        cur_hits = []
        all_hits = []
        nodes = []
        rhos = []

        while not done:
            a = policy_fn(env, s)        # اینجا تصمیم الگوریتم گرفته می‌شه
            s_, r, done, info = env.step(a)

            delays.append(float(info.get("delay", 0.0)))
            drops.append(int(info.get("dropped", 0)))
            rewards.append(float(r))
            cur_hits.append(float(info.get("cur_hitrate", 0.0)))
            all_hits.append(float(info.get("all_hitrate", 0.0)))
            nodes.append(info.get("node"))
            rhos.append(float(info.get("rho", 0.0)))

            s = s_

        # --------- محاسبه‌ی متریک‌های اپیزود ---------
        total = len(delays) if delays else 1
        mean_delay = float(np.mean(delays)) if delays else 0.0
        drop_ratio = float(np.mean(drops)) if drops else 0.0
        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        mean_cur_hit = float(np.mean(cur_hits)) if cur_hits else 0.0
        mean_all_hit = float(np.mean(all_hits)) if all_hits else 0.0

        # سهم هر نوع نود
        def frac(pred):
            if not nodes:
                return 0.0
            return sum(1 for n in nodes if pred(n)) / len(nodes)

        share_local = frac(lambda n: n == "local")
        share_rsu   = frac(lambda n: n == "rsu")
        share_cloud = frac(lambda n: n == "cloud")

        # سهم پارشیال (۰ < rho < ۱)
        share_partial = 0.0
        if rhos:
            share_partial = sum(1 for rho in rhos if 1e-8 < rho < 1 - 1e-8) / len(rhos)

        rec = {
            "algo": policy_name,
            "episode": ep,
            "mean_delay": mean_delay,
            "drop_ratio": drop_ratio,
            "mean_reward": mean_reward,
            "cur_hitrate": mean_cur_hit,
            "all_hitrate": mean_all_hit,
            "share_local": share_local,
            "share_rsu": share_rsu,
            "share_cloud": share_cloud,
            "share_partial": share_partial,
        }

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{policy_name}] ep={ep}  delay={mean_delay:.3f}  drop={drop_ratio:.3f}")


# -------------------------
# ۲) policyهای ساده: local / random / full_best
# -------------------------

def policy_local_only(env, s):
    """همه‌چیز فقط روی خود خودرو اجرا می‌شود (ρ=0, mode=local)."""
    a = env.encode_action(mode="local", rsu_id=None, rho=0.0)
    return a


def policy_random(env, s):
    """کاملاً تصادفی از فضای اکشن."""
    return env.action_space.sample()


def policy_full_best(env, s):
    """همان pick_best_full از baseline_binary.py: بهترین نود برای full-offload."""
    mode, rsu_id, rho = pick_best_full(env)
    return env.encode_action(mode, rsu_id, rho)


# -------------------------
# ۳) اگر خواستی بعداً: policy PPO آموزش‌دیده
#   (فعلاً خالی می‌گذاریم که گیج نشی)
# -------------------------

# این بخش را بعداً با هم پر می‌کنیم وقتی خواستیم مدل PPO ذخیره/لود کنیم.
# فعلاً تمرکزمان روی local / random / full_best است.

if __name__ == "__main__":
    # نمونه‌ی اجرا برای تست سه baseline ساده
    env = RoadState()

    run_policy(env, "local_only", episodes=10,
               policy_fn=policy_local_only,
               log_path="./metrics/local_only.jsonl")

    env = RoadState()
    run_policy(env, "random", episodes=10,
               policy_fn=policy_random,
               log_path="./metrics/random.jsonl")

    env = RoadState()
    run_policy(env, "full_best", episodes=10,
               policy_fn=policy_full_best,
               log_path="./metrics/full_best.jsonl")
