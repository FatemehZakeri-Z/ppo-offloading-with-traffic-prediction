# run_this/baseline_binary.py
from typing import Tuple, Optional
import numpy as np

def pick_best_full(env) -> Tuple[str, Optional[int], float]:
    """
    از توابع داخلی env برای تخمین تاخیر/اتمام استفاده می‌کند و بهترین حالت full را برمی‌گرداند.
    خروجی: (mode, rsu_id, rho) که rho=1 برای ریموت و rho=0 برای لوکال
    """
    now = float(env._timeslot.get_now())
    task = env._application.functions[env._current_task_idx]

    # حالت local (در _compute_times_partial وقتی mode='local' باشد rho نادیده گرفته و 0 می‌شود)
    d_local = env._compute_times_partial(task, "local", None, rho=0.0, now=now)
    best_mode, best_rsu, best_ft, best_rho = "local", None, d_local["finish_time"], 0.0

    # همه RSU ها، full-remote یعنی rho=1.0
    M = env._get_rsu_number()
    for j in range(M):
        d_rsu = env._compute_times_partial(task, "rsu", j, rho=1.0, now=now)
        if d_rsu["finish_time"] < best_ft:
            best_mode, best_rsu, best_ft, best_rho = "rsu", j, d_rsu["finish_time"], 1.0

    # کلود full-remote
    d_cloud = env._compute_times_partial(task, "cloud", None, rho=1.0, now=now)
    if d_cloud["finish_time"] < best_ft:
        best_mode, best_rsu, best_ft, best_rho = "cloud", None, d_cloud["finish_time"], 1.0

    # اگر خواستی اولویت بده به گزینه‌های زیر deadline:
    ddl = float(task.get_deadline())
    # اگر هیچکدام زیر deadline نبود، همینی که هست را می‌گیریم؛
    # ولی اگر حداقل یک زیر ddl بود، از میان آن‌ها مینیمم را برمی‌داریم:
    candidates = []
    # local
    if d_local["finish_time"] <= ddl:
        candidates.append(("local", None, 0.0, d_local["finish_time"]))
    # rsu
    for j in range(M):
        d_rsu = env._compute_times_partial(task, "rsu", j, rho=1.0, now=now)
        if d_rsu["finish_time"] <= ddl:
            candidates.append(("rsu", j, 1.0, d_rsu["finish_time"]))
    # cloud
    if d_cloud["finish_time"] <= ddl:
        candidates.append(("cloud", None, 1.0, d_cloud["finish_time"]))

    if candidates:
        best = min(candidates, key=lambda t: t[3])
        return best[0], best[1], best[2]
    return best_mode, best_rsu, best_rho


def run_baseline(env, episodes: int = 50, log_path: str = None):
    """
    همان محیط شما را اجرا می‌کند اما اکشن‌ها را به صورت باینری (بدون پارشیال) انتخاب می‌کند.
    لاگ train_logs.jsonl شما را هم زمان تولید می‌کند (چون env.step همان info را می‌نویسد در ترِین).
    """
    import time, json, os
    if log_path is None:
        log_dir = "./baseline_logs"
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "baseline.jsonl")

    total_steps = 0
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        pass

    for ep in range(1, episodes+1):
        s = env.reset()
        done = False
        while not done:
            mode, rsu_id, rho = pick_best_full(env)
            a = env.encode_action(mode, rsu_id, rho)
            s_, r, done, info = env.step(a)
            # خود شما در train لاگ می‌کنید؛ برای baseline هم یک لاگ جدا بنویسیم:
            rec = {
                "ts": time.time(),
                "episode": ep,
                "action_raw": int(a),
                "rho": float(info.get("rho", rho)),
                "node": info.get("node", mode),
                "rsu_id": info.get("rsu_id", rsu_id),
                "delay": float(info.get("delay", 0.0)),
                "dropped": int(info.get("dropped", 0)),
                "deadline": info.get("deadline"),
                "finish_time": info.get("finish_time"),
                "reward": float(r)
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            s = s_

    print(f"[OK] baseline finished. logs: {log_path}")
    return log_path

