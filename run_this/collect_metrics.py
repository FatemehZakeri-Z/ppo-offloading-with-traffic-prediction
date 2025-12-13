# run_this/collect_metrics.py
import os
import json
import numpy as np

from envs.environment import RoadState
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
        nodes = []
        rhos = []

        s_local = []
        s_upload = []
        s_queue = []
        s_exec_remote = []
        s_down = []
        slacks = []
        bandwidth_scales = []
        pred_flows = []
        actual_flows = []
        chosen_est = []
        chosen_est_err = []

        while not done:
            # تصمیم policy (بدون نگاه کردن به info داخلی)
            a = policy_fn(env, s)
            s_, r, done, info = env.step(a)

            delays.append(float(info.get("delay", 0.0)))
            drops.append(int(info.get("dropped", 0)))
            rewards.append(float(r))
            nodes.append(info.get("node"))
            rhos.append(float(info.get("rho", 0.0)))

            tc = info.get("time_components", {})
            s_local.append(float(tc.get("s_local", 0.0)))
            s_upload.append(float(tc.get("s_upload", 0.0)))
            s_queue.append(float(tc.get("s_queue", 0.0)))
            s_exec_remote.append(float(tc.get("s_exec_remote", 0.0)))
            s_down.append(float(tc.get("s_down", 0.0)))

            ddl = info.get("deadline", None)
            ft = info.get("finish_time", None)
            if ddl is not None and ft is not None:
                slacks.append(float(ddl) - float(ft))

            bandwidth_scales.append(float(info.get("bandwidth_scale", 0.0)))
            pred_flows.append(float(info.get("predicted_flow", 0.0)))
            af = info.get("actual_flow", None)
            actual_flows.append(np.nan if af is None else float(af))

            ce = info.get("chosen_rsu_delay_est", None)
            if ce is not None:
                ce = float(ce)
                chosen_est.append(ce)
                chosen_est_err.append(abs(float(info.get("delay", 0.0)) - ce))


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


        mean_s_local = float(np.mean(s_local)) if s_local else 0.0
        mean_s_upload = float(np.mean(s_upload)) if s_upload else 0.0
        mean_s_queue = float(np.mean(s_queue)) if s_queue else 0.0
        mean_s_exec_remote = float(np.mean(s_exec_remote)) if s_exec_remote else 0.0
        mean_s_down = float(np.mean(s_down)) if s_down else 0.0

        mean_slack = float(np.mean(slacks)) if slacks else 0.0
        frac_neg_slack = float(np.mean([1 if x < 0 else 0 for x in slacks])) if slacks else 0.0

        mean_scale = float(np.mean(bandwidth_scales)) if bandwidth_scales else 0.0
        mean_pred_flow = float(np.mean(pred_flows)) if pred_flows else 0.0

        arr = np.array(actual_flows, dtype=float)
        mean_actual_flow = float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")

        mean_chosen_est = float(np.mean(chosen_est)) if chosen_est else float("nan")
        mean_chosen_est_err = float(np.mean(chosen_est_err)) if chosen_est_err else float("nan")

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
            "share_local": share_local,
            "share_rsu": share_rsu,
            "share_cloud": share_cloud,
            "share_partial": share_partial,
            "share_full_offload": share_full_offload,

            "mean_s_local": mean_s_local,
            "mean_s_upload": mean_s_upload,
            "mean_s_queue": mean_s_queue,
            "mean_s_exec_remote": mean_s_exec_remote,
            "mean_s_down": mean_s_down,

            "mean_slack": mean_slack,
            "frac_negative_slack": frac_neg_slack,

            "mean_bandwidth_scale": mean_scale,
            "mean_predicted_flow": mean_pred_flow,
            "mean_actual_flow": mean_actual_flow,

            "mean_chosen_rsu_est": mean_chosen_est,
            "mean_chosen_rsu_est_err": mean_chosen_est_err,

        }

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f"[{policy_name}] ep={ep}  delay={mean_delay:.3f}  drop={drop_ratio:.3f}")


def summarize_jsonl(log_path):
    """میانگین متریک‌ها روی همه اپیزودها"""
    import json, numpy as np

    rows = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    def mean_of(key):
        vals = [r.get(key) for r in rows]
        vals = [v for v in vals if v is not None and (not (isinstance(v, float) and np.isnan(v)))]
        return float(np.mean(vals)) if vals else float("nan")

    out = {
        "n_episodes": len(rows),
        "mean_delay": mean_of("mean_delay"),
        "drop_ratio": mean_of("drop_ratio"),
        "mean_reward": mean_of("mean_reward"),
        "mean_slack": mean_of("mean_slack"),
        "frac_negative_slack": mean_of("frac_negative_slack"),
        "share_full_offload": mean_of("share_full_offload"),
        "share_partial": mean_of("share_partial"),
        "share_local": mean_of("share_local"),
        "share_rsu": mean_of("share_rsu"),
        "share_cloud": mean_of("share_cloud"),
        "mean_bandwidth_scale": mean_of("mean_bandwidth_scale"),
        "mean_predicted_flow": mean_of("mean_predicted_flow"),
        "mean_actual_flow": mean_of("mean_actual_flow"),
    }
    return out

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

def run_category1_sweep_deadline(load_scale=1.0, beta=0.6, deadline_scales=(0.5, 0.8, 1.0, 1.2, 1.5), episodes=50):
    os.makedirs("./metrics_sweeps", exist_ok=True)

    policies = {
        "local_only": policy_local_only,
        "random": policy_random,
        "full_offload": policy_full_remote_best,
    }

    summary_path = "./metrics_sweeps/sweep_deadline_summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        pass

    for ds in deadline_scales:
        for algo_name, policy_fn in policies.items():
            env = RoadState()
            env.deadline_scale = float(ds)
            env.load_scale = float(load_scale)
            env.congestion_beta = float(beta)

            log_path = f"./metrics_sweeps/deadline_ds{ds:.2f}_{algo_name}.jsonl"
            run_policy(env, algo_name, episodes, policy_fn, log_path)

            summ = summarize_jsonl(log_path)
            rec = {
                "sweep": "deadline_scale",
                "deadline_scale": float(ds),
                "load_scale": float(load_scale),
                "congestion_beta": float(beta),
                "algo": algo_name,
                **summ,
            }
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] saved sweep summary: {summary_path}")


def run_sweep_load(deadline_scale=1.0, beta=0.6, load_scales=(0.6, 0.8, 1.0, 1.2, 1.5, 1.8), episodes=100):
    os.makedirs("./metrics_sweeps", exist_ok=True)

    policies = {
        "local_only": policy_local_only,
        "random": policy_random,
        "full_offload": policy_full_remote_best,

    }

    summary_path = "./metrics_sweeps/sweep_load_summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        pass

    for ls in load_scales:
        for algo_name, policy_fn in policies.items():
            env = RoadState()
            env.deadline_scale = float(deadline_scale)
            env.load_scale = float(ls)
            env.congestion_beta = float(beta)

            log_path = f"./metrics_sweeps/load_ls{ls:.2f}_{algo_name}.jsonl"
            run_policy(env, algo_name, episodes, policy_fn, log_path)

            summ = summarize_jsonl(log_path)
            rec = {
                "sweep": "load_scale",
                "deadline_scale": float(deadline_scale),
                "load_scale": float(ls),
                "congestion_beta": float(beta),
                "algo": algo_name,
                **summ,
            }
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] saved sweep summary: {summary_path}")


def run_sweep_beta(deadline_scale=1.0, load_scale=1.0, betas=(0.0,0.2,0.4,0.6,0.8,1.0), episodes=50):
    os.makedirs("./metrics_sweeps", exist_ok=True)

    policies = {
        "local_only": policy_local_only,
        "random": policy_random,
        "full_offload": policy_full_remote_best,
    }

    summary_path = "./metrics_sweeps/sweep_beta_summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        pass

    for b in betas:
        for algo_name, policy_fn in policies.items():
            env = RoadState()
            env.deadline_scale = float(deadline_scale)
            env.load_scale = float(load_scale)
            env.congestion_beta = float(b)

            log_path = f"./metrics_sweeps/beta_b{b:.2f}_{algo_name}.jsonl"
            run_policy(env, algo_name, episodes, policy_fn, log_path)

            summ = summarize_jsonl(log_path)
            rec = {
                "sweep": "congestion_beta",
                "deadline_scale": float(deadline_scale),
                "load_scale": float(load_scale),
                "congestion_beta": float(b),
                "algo": algo_name,
                **summ,
            }
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] saved sweep summary: {summary_path}")

def run_sweep_rsu_capability(deadline_scale=1.0, load_scale=1.0, beta=0.6,
                             rsu_scales=(0.5, 0.8, 1.0, 1.2, 1.5, 1.8), episodes=50):
    os.makedirs("./metrics_sweeps", exist_ok=True)

    policies = {
        "local_only": policy_local_only,
        "random": policy_random,
        "full_offload": policy_full_remote_best,
    }

    summary_path = "./metrics_sweeps/sweep_rsu_capability_summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        pass

    for sc in rsu_scales:
        for algo_name, policy_fn in policies.items():
            env = RoadState()
            env.deadline_scale = float(deadline_scale)
            env.load_scale = float(load_scale)
            env.congestion_beta = float(beta)
            env.rsu_speed_scale = float(sc)

            log_path = f"./metrics_sweeps/rsucap_sc{sc:.2f}_{algo_name}.jsonl"
            run_policy(env, algo_name, episodes, policy_fn, log_path)

            summ = summarize_jsonl(log_path)
            rec = {
                "sweep": "rsu_capability",
                "rsu_speed_scale": float(sc),
                "deadline_scale": float(deadline_scale),
                "load_scale": float(load_scale),
                "congestion_beta": float(beta),
                "algo": algo_name,
                **summ,
            }
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] saved sweep summary: {summary_path}")

def run_sweep_data_size(deadline_scale=1.0, load_scale=1.0, beta=0.6,
                        data_scales=(0.5, 0.8, 1.0, 1.2, 1.5, 1.8), episodes=50):
    os.makedirs("./metrics_sweeps", exist_ok=True)

    policies = {
        "local_only": policy_local_only,
        "random": policy_random,
        "full_offload": policy_full_remote_best,
    }

    summary_path = "./metrics_sweeps/sweep_data_size_summary.jsonl"
    with open(summary_path, "w", encoding="utf-8") as f:
        pass

    base_min = 20.0  # همون min_task_data_size پیش‌فرضت (2*10)
    base_max = 60.0  # همون max_task_data_size پیش‌فرضت (6*10)

    for sc in data_scales:
        for algo_name, policy_fn in policies.items():
            env = RoadState()
            env.deadline_scale = float(deadline_scale)
            env.load_scale = float(load_scale)
            env.congestion_beta = float(beta)

            # کل رنج دیتا را scale کن
            env._config.min_task_data_size = float(base_min * sc)
            env._config.max_task_data_size = float(base_max * sc)

            log_path = f"./metrics_sweeps/datasize_sc{sc:.2f}_{algo_name}.jsonl"
            run_policy(env, algo_name, episodes, policy_fn, log_path)

            summ = summarize_jsonl(log_path)
            rec = {
                "sweep": "data_size",
                "data_scale": float(sc),
                "min_task_data_size": float(env._config.min_task_data_size),
                "max_task_data_size": float(env._config.max_task_data_size),
                "deadline_scale": float(deadline_scale),
                "load_scale": float(load_scale),
                "congestion_beta": float(beta),
                "algo": algo_name,
                **summ,
            }
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[OK] saved sweep summary: {summary_path}")



if __name__ == "__main__":
    # تعداد اپیزود برای هر baseline
    N_EPISODES = 50  # اگر دیدی نوسان زیاده، می‌تونی ۱۰۰ هم بذاری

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

    run_category1_sweep_deadline(
        load_scale=1.0,
        beta=0.6,
        deadline_scales=(0.5, 0.8, 1.0, 1.2, 1.5),
        episodes=50
    )
    run_sweep_load(
        deadline_scale=1.0,
        beta=0.6,
        load_scales=(0.6, 0.8, 1.0, 1.2, 1.5, 1.8),
        episodes=50
    )

    run_sweep_beta(
        deadline_scale=1.0,
        load_scale=1.0,
        betas=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        episodes=50
    )
    run_sweep_rsu_capability(
        deadline_scale=1.0,
        load_scale=1.0,
        beta=0.6,
        rsu_scales=(0.5, 0.8, 1.0, 1.2, 1.5),
        episodes=50  # پیشنهاد می‌کنم کمتر
    )

    run_sweep_data_size(
        deadline_scale=1.0,
        load_scale=1.0,
        beta=0.6,
        data_scales=(0.5, 0.8, 1.0, 1.2, 1.5),
        episodes=50
    )

