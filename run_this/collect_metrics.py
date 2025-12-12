# run_this/collect_metrics.py
import os
import json
import numpy as np

from envs.environment import RoadState
# دیگه pick_best_full لازم نداریم؛ full_offload واقعی می‌خواهیم نه اوراکل
from methods.PPO_Discrete import PPO_discrete, Normalization, ReplayBuffer  # فعلاً استفاده نمی‌کنیم، برای بعداً است


# -------------------------
# ۱) رانر عمومی برای هر policy
# -------------------------

def run_policy(env, policy_name, episodes, policy_fn, log_path):
    """
    env:   محیط RoadState
    policy_name: اسم روش (مثلاً "local_only" یا "random" یا "full_offload" یا بعداً "ppo_proposed")
    episodes: تعداد اپیزود
    policy_fn(env, state) -> action
    log_path: مسیر فایل JSONL خروجی
    """

    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    # فایل را خالی کن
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
            # تصمیم policy (بدون نگاه کردن به info داخلی)
            a = policy_fn(env, s)
            s_, r, done, info = env.step(a)

            delays.append(float(info.get("delay", 0.0)))
            drops.append(int(info.get("dropped", 0)))
            rewards.append(float(r))
            cur_hits.append(float(info.get("cur_hitrate", 0.0)))
            all_hits.append(float(info.get("all_hitrate", 0.0)))
            nodes.append(info.get("node"))
            rhos.append(float(info.get("rho", 0.0)))

            s = s_

        # سهم Full Offloading واقعی (RSU + Cloud با rho=1)
        share_full_offload = 0.0
        if rhos and nodes:
            cnt = 0
            for n, rho in zip(nodes, rhos):
                if (n in ("rsu", "cloud")) and (rho >= 1 - 1e-8):
                    cnt += 1
            share_full_offload = cnt / len(nodes)





        # --------- متریک‌های اپیزود ---------
        mean_delay = float(np.mean(delays)) if delays else 0.0
        drop_ratio = float(np.mean(drops)) if drops else 0.0   # میانگین ۰/۱ → نسبت تسک‌های drop شده
        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        mean_cur_hit = float(np.mean(cur_hits)) if cur_hits else 0.0
        mean_all_hit = float(np.mean(all_hits)) if all_hits else 0.0

        # سهم هر نوع نود (فقط بر اساس node، نه ρ)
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
            "share_full_offload": share_full_offload,
        }

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{policy_name}] ep={ep}  delay={mean_delay:.3f}  drop={drop_ratio:.3f}")


# -------------------------
# ۲) policyهای ساده: local / random / full_offload
# -------------------------

def policy_local_only(env, s):
    """
    همه‌چیز فقط روی خود خودرو اجرا می‌شود.
    یعنی: ρ = 0 ، mode = "local"
    """
    a = env.encode_action(mode="local", rsu_id=None, rho=0.0)
    return a


def policy_random(env, s):
    """
    کاملاً تصادفی از فضای اکشن:
    - هیچ استفاده‌ای از observation نمی‌کند
    - هر اکشن ممکن (local / rsu / cloud با هر ρ) با احتمال برابر انتخاب می‌شود
    """
    return env.action_space.sample()


# def policy_full_offload_rsu_best(env, s):
#     task = env._application.functions[env._current_task_idx]
#     now = float(env._timeslot.get_now()) * getattr(env._config, "time_slot_dt", 1.0)
#     est = env._estimate_rsu_delays(task, now, rho_ref=1.0)
#     j = int(np.argmin(est))
#     return env.encode_action(mode="rsu", rsu_id=j, rho=1.0)

def policy_full_remote_best(env, s):
    task = env._application.functions[env._current_task_idx]
    now = float(env._timeslot.get_now()) * getattr(env._config, "time_slot_dt", 1.0)

    est_rsu = env._estimate_rsu_delays(task, now, rho_ref=1.0)
    j = int(np.argmin(est_rsu))
    best_rsu_delay = float(est_rsu[j])

    # اگر RSUها غیرقابل استفاده بودند
    if not np.isfinite(best_rsu_delay):
        return env.encode_action(mode="cloud", rsu_id=None, rho=1.0)

    t_cloud = env._compute_times_partial(task, mode="cloud", rsu_id=None, rho=1.0, now=now)
    cloud_delay = float(t_cloud["finish_time"] - now)

    if best_rsu_delay <= cloud_delay:
        return env.encode_action(mode="rsu", rsu_id=j, rho=1.0)
    else:
        return env.encode_action(mode="cloud", rsu_id=None, rho=1.0)



# -------------------------
# ۳) اگر خواستی بعداً: policy PPO آموزش‌دیده
#   (فعلاً خالی می‌گذاریم که شلوغ نشود)
# -------------------------

# این بخش را بعداً با هم پر می‌کنیم وقتی خواستیم مدل PPO را لود کنیم و روی همین چارچوب مقایسه کنیم.


if __name__ == "__main__":
    # تعداد اپیزود برای هر baseline
    N_EPISODES = 100  # اگر دیدی نوسان زیاده، می‌تونی ۱۰۰ هم بذاری

    # ۱) صرفاً لوکال
    env = RoadState()
    run_policy(env,
               policy_name="local_only",
               episodes=N_EPISODES,
               policy_fn=policy_local_only,
               log_path="./metrics/local_only.jsonl")

    # ۲) افلودینگ کاملاً رندوم (بدون استفاده از observation)
    env = RoadState()
    run_policy(env,
               policy_name="random",
               episodes=N_EPISODES,
               policy_fn=policy_random,
               log_path="./metrics/random.jsonl")

    # ۳) full_offload واقعی (همه تسک‌ها → cloud با ρ=1)
    env = RoadState()
    run_policy(env,
               policy_name="full_offload",
               episodes=N_EPISODES,
               policy_fn=policy_full_remote_best,
               log_path="./metrics/full_offload.jsonl")
