# E:\PPO-new\envs\environment.py
import copy
import random
import time
from typing import Optional, Union, List, Tuple
import numpy as np
from envs import config
from envs.dataStruct import VehicleList, RSUList, TimeSlot, Function, CacheStatus, Application, generate_random_application
import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import RenderFrame, ObsType
from tools.eval.predictor import CSVPlaybackPredictor
from pathlib import Path


class RoadState(gym.Env):
    """updating"""
    _rsu_list: RSUList

    def __init__(
            self,
            env_config: Optional[config.VehicularEnvConfig] = None,
            time_slot: Optional[TimeSlot] = None,
            vehicle_list: Optional[VehicleList] = None,
            rsu_list: Optional[RSUList] = None,
            function: Optional[Function] = None,
            cache_status: Optional[CacheStatus] = None,
    ):

        self.recent_flows = [150.0] * 12
        self._rsu_local_weight = []
        self.bandwidth_scale_per_rsu = []
        self.request_history = []
        self.popularity = [0.0] * 20
        self.last_popularity = self.popularity
        self.last_request = [0] * 20
        self.frequency = [0] * 20
        self.road_heat = [random.uniform(0, 0.1),
             random.uniform(0.2, 0.3),
             random.uniform(0.8, 1)]
        total = sum(self.road_heat)
        self.road_heat = [heat / total for heat in self.road_heat]
        self.last_road_heat = self.road_heat

        if env_config is None:
            self._config = config.VehicularEnvConfig()
        else:
            self._config = env_config

        if time_slot is None:
            self._timeslot: TimeSlot = TimeSlot(start=self._config.time_slot_start, end=self._config.time_slot_end)
        else:
            self._timeslot = time_slot

        if cache_status is None:
            self._cache_matrix = CacheStatus(rsu_number=self._config.rsu_number,
                                             max_function_kind=self._config.max_function_kind)

        self._application = generate_random_application(num_tasks=10, seed=int(time.time()))
        self._current_task_idx = None
        if vehicle_list is None:
            self._vehicle_list: VehicleList = VehicleList(
                vehicle_number=self._config.start_vehicle_number,
                road_range=self._config.road_range,
                min_vehicle_speed=self._config.min_vehicle_speed,
                max_vehicle_speed=self._config.max_vehicle_speed,
                max_vehicle_compute_speed=self._config.max_vehicle_compute_speed,
                min_vehicle_compute_speed=self._config.min_vehicle_compute_speed,
                max_task_number=self._config.max_vehicle_task_number,
                min_task_number=self._config.min_vehicle_task_number,
                max_task_data_size=self._config.max_task_data_size,
                min_task_data_size=self._config.min_task_data_size,
                seed=self._config.vehicle_seed
            )
        else:
            self._vehicle_list = vehicle_list

        if rsu_list is None:
            self._rsu_list: RSUList = RSUList(
                rsu_number=self._config.rsu_number,
                max_task_number=self._config.max_rsu_task_number,
                min_task_number=self._config.min_rsu_task_number,
                max_task_data_size=self._config.max_task_data_size,
                min_task_data_size=self._config.min_task_data_size,
                max_rsu_compute_speed=self._config.max_rsu_compute_speed,
                min_rsu_compute_speed=self._config.min_rsu_compute_speed,
                seed=self._config.vehicle_seed,
                cache_capacity=self._config.cache_capacity
            )
        else:
            self._rsu_list = rsu_list

        self.delay_per_episode = []
        self.current_episode_delays = []
        self.K_rho = 5  # سطوح نسبت
        self.action_space = spaces.Discrete((self._get_rsu_number() + 2) * self.K_rho)
        extra_dims = 3  # سرعت، فاصله، deadline
        self.observation_space = spaces.Box(
            low=np.append(self._config.low, [-1e6]*extra_dims),
            high=np.append(self._config.high, [1e6]*extra_dims),
            dtype=np.float32
        )

        self.state = None
        self.seed = int(time.time())
        self.reward = 0
        self.last_hit_reward = 0
        self.total_tasks_in_episode = 0
        self.dropped_tasks_in_episode = 0
        self.dropped_ratio_per_episode = []
        self.rsu_queues = {j: [] for j in range(self._get_rsu_number())}
        self.exec_trace = []
        self.queue_snapshots = []

        self.episode_id = 0
        self._log_episode_id = 0

        try:
            pred_csv = Path(r"E:\PPO-new\tools\data_prep\out\d07_2018_08\pred_month.csv")
            if not pred_csv.exists():
                pred_csv = Path(r"E:\PPO-new\tools\data_prep\out\d07_2018_08\pred_one_day.csv")
            self.pred = CSVPlaybackPredictor(pred_csv, agg="mean")
            print(f"[INFO] predictor online: {pred_csv.name}")
        except Exception as e:
            self.pred = None
            print(f"[WARN] predictor offline: {e}")

        self._t_idx = 0
        self.predicted_flow = 0.0
        self.bandwidth_scale = 1.0
        if self.pred is not None:
            self.bandwidth_scale = float(np.clip(self.pred.get_bandwidth_scale(self._t_idx, beta=0.6), 0.8, 1.1))
        self.flow_trace = []
        self.scale_trace = []
        self.flow_pred_trace = []
        self.flow_true_trace = []
        # -------------------------
        # Sensitivity knobs (for sweeps)
        # -------------------------
        self.deadline_scale = 1.0  # < 1 سخت‌تر، >1 راحت‌تر
        self.load_scale = 1.0  # شدت ورود خودروها / بار سیستم
        self.congestion_beta = 0.6  # شدت اثر ترافیک روی پهنای‌باند (قبلاً beta=0.6 ثابت بود)

        self.reset()

        self._obs_len = len(self.state)
        self.observation_space = spaces.Box(
            low=-1e9, high=1e9, shape=(self._obs_len,), dtype=np.float32
        )


    def reset(
            self,
            *,
            seed: Optional[int] = None,
            return_info: bool = False,
            options: Optional[dict] = None,
    ) -> Union[ObsType, Tuple[ObsType, dict]]:

        self.last_delay = 0.0
        self._printed_tasks = set()

        self._timeslot.reset()

        self.episode_id += 1
        self._log_episode_id = self.episode_id

        self._cache_matrix = CacheStatus(rsu_number=self._config.rsu_number,
                                         max_function_kind=self._config.max_function_kind)
        self.request_history = []
        self.popularity = [0.0] * self._config.max_function_kind
        self.last_popularity = self.popularity
        self.last_request = [0] * self._config.max_function_kind
        self.frequency = [0] * self._config.max_function_kind
        self.road_heat = [random.uniform(0, 0.1),
             random.uniform(0.2, 0.3),
             random.uniform(0.8, 1)]
        total = sum(self.road_heat)
        self.road_heat = [heat / total for heat in self.road_heat]
        self.last_road_heat = self.road_heat
        # self._application = generate_random_application(num_tasks=10, seed=int(time.time()))
        in_min = float(getattr(self._config, "min_task_data_size", 10))
        in_max = float(getattr(self._config, "max_task_data_size", 50))
        # برای خروجی می‌تونی نسبت بذاری یا مستقیم رنج جدا تعریف کنی
        out_min = 0.25 * in_min
        out_max = 0.60 * in_max

        self._application = generate_random_application(
            num_tasks=10,
            seed=int(time.time()),
            in_min=in_min, in_max=in_max,
            out_min=out_min, out_max=out_max
        )

        now_slots = self._timeslot.get_now()
        dt = getattr(self._config, "time_slot_dt", 1.0)
        ready_tasks = self._application.get_ready_tasks(now_slots * dt)
        self._current_task_idx = ready_tasks[0]
        self._current_task_idx = ready_tasks[0]
        task: Function = self._application.functions[self._current_task_idx]
        self._rsu_list = RSUList(
            rsu_number=self._config.rsu_number,
            max_task_number=self._config.max_rsu_task_number,
            min_task_number=self._config.min_rsu_task_number,
            max_task_data_size=self._config.max_task_data_size,
            min_task_data_size=self._config.min_task_data_size,
            max_rsu_compute_speed=self._config.max_rsu_compute_speed,
            min_rsu_compute_speed=self._config.min_rsu_compute_speed,
            seed=self._config.vehicle_seed,
            cache_capacity=self._config.cache_capacity
        )
        self._vehicle_list = VehicleList(
            vehicle_number=self._config.start_vehicle_number,
            road_range=self._config.road_range,
            min_vehicle_speed=self._config.min_vehicle_speed,
            max_vehicle_speed=self._config.max_vehicle_speed,
            max_vehicle_compute_speed=self._config.max_vehicle_compute_speed,
            min_vehicle_compute_speed=self._config.min_vehicle_compute_speed,
            max_task_number=self._config.max_vehicle_task_number,
            min_task_number=self._config.min_vehicle_task_number,
            max_task_data_size=self._config.max_task_data_size,
            min_task_data_size=self._config.min_task_data_size,
            seed=self._config.vehicle_seed
        )

        # بعد از ساخت self._rsu_list در reset()
        scale = float(getattr(self, "rsu_speed_scale", 1.0))
        for rsu in self._rsu_list.get_rsu_list():
            rsu._compute_speed = rsu._compute_speed * scale

        self._rsu_local_weight = []
        road_len = float(self._config.road_range)
        for rsu in self._rsu_list.get_rsu_list():
            x = rsu.get_position() / max(road_len, 1e-6)
            # مثال: RSUهای وسط جاده وزن بالاتر می‌گیرند
            w_j = 0.5 + 0.5 * (1.0 - abs(2.0 * x - 1.0))  # بین 0.5 تا 1
            self._rsu_local_weight.append(float(w_j))

        # --- مقدار اولیه scale برای هر RSU (بدون ترافیک) ---
        self.bandwidth_scale_per_rsu = [1.0 for _ in range(self._get_rsu_number())]
        self.rsu_queues = {j: [] for j in range(self._get_rsu_number())}
        self.exec_trace = []
        self.queue_snapshots = []
        self.current_episode_delays = []
        self.total_tasks_in_episode = self._application.n_tasks
        self.dropped_tasks_in_episode = 0
        obs_1 = [
            task.get_input_size(),
            task.get_difficulty(),
            task.get_output_size(),
            task.get_kind(),
            task.get_deadline()
        ]
        obs_2 = []
        for rsu in self._rsu_list.get_rsu_list():
            obs_2.append(rsu.get_sum_tasks())
        obs_3 = []
        for vehicle in self._vehicle_list.get_vehicle_list():
            obs_3.append(vehicle.get_sum_tasks())
        obs_4 = []
        for popularity in self.popularity:
            obs_4.append(popularity)
        obs_5 = []
        for i in self._cache_matrix:
            for j in i:
                obs_5.append(j)
        obs_6 = []
        for heat in self.road_heat:
            obs_6.append(heat)
        obs_7 = []
        for _ in range(104 - self._vehicle_list.get_vehicle_number()
                       - self._rsu_list.get_rsu_number() - 1):
            obs_7.append(self._config.threshold_datasize)
        
        self.predicted_flow = 0.0
        obs_8 = [self.predicted_flow]

        # ---  تخمین delay هر RSU برای همین تسک در لحظه‌ی فعلی ---
        now_slots = float(self._timeslot.get_now())
        dt = getattr(self._config, "time_slot_dt", 1.0)
        now_sec = now_slots * dt
        rsu_delays = self._estimate_rsu_delays(task, now_sec)  # طول = تعداد RSU
        obs_9 = rsu_delays

        Vehicle = self._vehicle_list.get_vehicle_list()[0]
        vehicle_speed = Vehicle.get_speed()
        vehicle_position = Vehicle.get_position()
        # پیدا کردن نزدیک‌ترین RSU
        min_distance = float("inf")
        for rsu in self._rsu_list.get_rsu_list():
            dist = abs(vehicle_position - rsu.get_position())
            if dist < min_distance:
                min_distance = dist

        obs_p_extra = [vehicle_speed, min_distance]

        # تنظیم اندیس پیش‌بینی
        self._t_idx = 0
        if self.pred is not None:
            self.predicted_flow = float(self.pred.get_flow(self._t_idx))
            # self.bandwidth_scale = float(self.pred.get_bandwidth_scale(self._t_idx, beta=0.6))
            self.bandwidth_scale = float(
                self.pred.get_bandwidth_scale(self._t_idx, beta=float(getattr(self, "congestion_beta", 0.6))))

            actual0 = self._get_actual_flow(self._t_idx)
        else:
            self.predicted_flow = 0.0
            self.bandwidth_scale = 1.0
            actual0 = None

        # پاک کردن ردّ اپیزود برای نمودار (از نو)
        self.flow_pred_trace = [float(self.predicted_flow)]
        self.flow_true_trace = [actual0]  # ممکن است None باشد
        self.scale_trace = [float(self.bandwidth_scale)]

        self.state = (
                obs_1 + obs_2 + obs_3 + obs_4 + obs_5 + obs_6 + obs_7 +
                obs_8 + obs_9 + obs_p_extra
        )

        self.observation_space = spaces.Box(
            low=-1e9, high=1e9, shape=(len(self.state),), dtype=np.float32
        )
        self.state = self._ensure_obs_size(self.state)

        # observation_space دیگر تغییر نمی‌دهیم چون با _obs_len قفل شده
        return np.array(self.state, dtype=np.float32)

    def _ensure_obs_size(self, vec):
        """بردار observation را به طول ثابت self._obs_len می‌رساند (pad/trim)."""
        target = getattr(self, "_obs_len", len(vec))
        L = len(vec)
        if L < target:
            # با threshold_datasize یا 0 پر کن؛ هر دو اوکی است. من از threshold_datasize استفاده می‌کنم.
            pad_val = getattr(self._config, "threshold_datasize", 0.0)
            vec = list(vec) + [pad_val] * (target - L)
        elif L > target:
            vec = list(vec)[:target]
        return vec

    def _get_actual_flow(self, idx: int):
        """سعی می‌کنه مقدار واقعی flow را از CSVPlaybackPredictor بگیرد.
           اگر متدی نبود، None برمی‌گرداند."""
        if self.pred is None:
            return None
        for name in ("get_gt", "get_true", "get_flow_true", "get_actual"):
            fn = getattr(self.pred, name, None)
            if callable(fn):
                try:
                    return float(fn(idx))
                except Exception:
                    pass
        # اگر آبجکت دیتا دارد و ستون‌های مرسوم وجود دارند
        data = getattr(self.pred, "data", None)
        if data is not None:
            for col in ("flow_true", "flow_real", "y_true", "target", "actual"):
                try:
                    val = data[col].iloc[idx]
                    return float(val)
                except Exception:
                    continue
        return None

    def decode_action(self, a: int):
        mode, rsu_id, rho = self._map_scalar_to_triplet(a)
        return mode, rsu_id, rho

    def _map_scalar_to_triplet(self, a: int):
        M = self._get_rsu_number()
        K = self.K_rho
        a = int(a) % ((M + 2) * K)
        adep = a // K  # 0: local, 1..M: rsu_j, M+1: cloud
        rho_i = a % K  # 0..K-1
        rho = rho_i / (K - 1) if K > 1 else 1.0
        if adep == 0:
            return "local", None, float(rho)
        elif 1 <= adep <= M:
            return "rsu", adep - 1, float(rho)
        else:
            return "cloud", None, float(rho)

    def _v2i_uplink_rate_bps(self, vehicle, rsu, rsu_index: int, now_time: float) -> float:
        B = self._config.bandwidth_hz
        P = self._config.tx_power_w
        N0 = self._config.noise_power_w
        alpha = self._config.pathloss_exp
        fc = self._config.carrier_freq_hz

        # فاصله‌ی 1بعدی روی جاده
        d = abs(vehicle.get_position() - rsu.get_position()) + 1e-6

        # مدل ساده داپلر / فیدینگ
        h_abs = 1.0

        # --- NEW: استفاده از scale مخصوص همین RSU ---
        if hasattr(self, "bandwidth_scale_per_rsu") and len(self.bandwidth_scale_per_rsu) > rsu_index:
            B = B * float(self.bandwidth_scale_per_rsu[rsu_index])
        elif hasattr(self, "bandwidth_scale"):
            # سازگاری به عقب: اگر per-RSU نبود، حداقل global scale را اعمال کن
            B = B * float(self.bandwidth_scale)

        snr = (h_abs * h_abs * P) / (N0 * (d ** alpha))
        rate = B * np.log2(1.0 + snr)  # bit/s

        return float(max(rate, 1e-6))

    def _v2n_uplink_rate_bps(self, vehicle, now_time: float) -> float:
        B = self._config.cloud_uplink_bandwidth_hz
        P = self._config.tx_power_w
        N0 = self._config.noise_power_w
        alpha = self._config.cloud_pathloss_exp

        if hasattr(self, "bandwidth_scale"):
            B = B * float(self.bandwidth_scale)

        vehicle_pos = self._vehicle_list.get_vehicle_list()[0].get_position()
        d = min(abs(vehicle_pos - rsu.get_position()) for rsu in self._rsu_list.get_rsu_list()) + 1e-6

        snr = P / (N0 * (d ** alpha))
        rate = B * np.log2(1.0 + snr)
        return float(max(rate, self._config.cloud_min_uplink_bps))

    def _estimate_rsu_delays(self, task, now: float, rho_ref: float = 1.0):
        """
        تخمین تاخیر اجرای تسک فعلی روی هر RSU با استفاده از همان منطق دقیق
        `_compute_times_partial` (DAG + EDF + صف واقعی).

        پارامتر:
            rho_ref: نسبت فرضی offload برای تخمین (پیش‌فرض: ۱ → full offloading)
        خروجی:
            لیست طول M از delay تقریبی (بر حسب ثانیه) برای هر RSU.
        """
        # "برای هر RSU، پیش از تصمیم‌گیری عامل RL، تأخیر اجرای تسک جدید توسط همان مدل زمان‌بندی که برای شبیه‌سازی واقعـی استفاده می‌شود،"
        #  " تخمین زده می‌شود. این تخمین شامل زمان‌های بارگذاری، انتظار در صف، اجرا و دریافت پاسخ است و"
        #  " در نظر گرفتن وابستگی‌های DAG و سیاست زمان‌بندی EDF در صف RSU را نیز شامل می‌شود. بدین منظور،"
        #  " برای هر RSU، تابع _compute_times_partial با فرض اجرای کامل تسک روی آن RSU (ρ=1) فراخوانی شده و"
        #  " اختلاف زمان پایان و زمان کنونی به عنوان تأخیر تقریبی RSU در نظر گرفته می‌شود."
        #  " این مقدار یک کران بالای معقول برای تأخیر ریموت محسوب شده و در بُردار حالت به عامل RL گزارش می‌شود تا"
        #  " بتواند تصمیم‌های offloading را با آگاهی از وضعیت ترافیک و بار پردازشی RSUها اتخاذ کند."


        delays = []
        M = self._get_rsu_number()

        for j in range(M):
            tdict = self._compute_times_partial(task, mode="rsu", rsu_id=j,
                                                rho=rho_ref, now=now)

            if tdict.get("illegal", False):
                # اگر به هر دلیل (مثلاً آماده نبودن والدها) غیرمجاز بود، تخمین را +∞ می‌گذاریم
                delays.append(float("inf"))
                continue

            d = float(tdict["finish_time"] - now)
            if d < 0:
                d = 0.0
            delays.append(d)

        return delays


    def _compute_times_partial(self, task, mode: str, rsu_id: int, rho: float, now: float):
        """
        ρ∈[0,1]: سهمِ اجرای 'ریموت' است. (1-ρ) روی لوکال اجرا می‌شود.
        finish_time = max(finish_local, finish_remote)  (اگر یکی صفر باشد یعنی آن شاخه وجود ندارد)
        """
        input_MB = float(task.get_input_size())
        output_MB = float(task.get_output_size())
        difficulty = float(task.get_difficulty())
        # deadline = float(task.get_deadline())
        deadline_slots = float(task.get_deadline())
        dt = getattr(self._config, "time_slot_dt", 1.0)
        # deadline = deadline_slots * dt
        deadline = deadline_slots * dt * float(getattr(self, "deadline_scale", 1.0))

        if random.random() < 0.0005:
            print("deadline_scale=", getattr(self, "deadline_scale", None), "deadline=", deadline)

        # آماده بودن والدها
        s_ready_exec = 0.0
        s_ready_off = 0.0
        for p in range(self._application.n_tasks):
            if self._application.dag[p][self._current_task_idx] == 1:
                ft = self._application.completion_times[p]
                if ft is None:
                    return {"illegal": True}
                s_ready_exec = max(s_ready_exec, ft)
                s_ready_off = max(s_ready_off, ft)

        # --- نرخ‌ها/سرعت‌ها ---
        vehicle = self._vehicle_list.get_vehicle_list()[0]
        f_local_MBps = float(vehicle.get_vehicle_compute_speed())

        if mode == "local":
            # همه چیز لوکال (ρ فقط اگر اشتباهاً >0 باشد نادیده گرفته می‌شود)
            rho = 0.0
            rho_eff = 0.0
            f_remote_MBps = 1.0
            rate_up = np.inf
            rate_down = np.inf
            s_upload = 0.0
            s_down = 0.0
            s_queue = 0.0
        elif mode == "rsu":
            rsu = self._rsu_list.get_rsu_list()[rsu_id]
            f_remote_MBps = float(rsu.get_rsu_compute_speed())
            rate_up = self._v2i_uplink_rate_bps(vehicle, rsu, rsu_id, now)
            rate_down = self._config.download_rate_edge_bps
        elif mode == "cloud":
            scale = float(getattr(self, "bandwidth_scale", 1.0))
            vehicle = self._vehicle_list.get_vehicle_list()[0]
            rate_up = self._v2n_uplink_rate_bps(vehicle, now)
            rate_down = float(self._config.cloud_downlink_bps)
            f_remote_MBps = float(self._config.cloud_compute_MBps)
        else:
            raise ValueError(mode)

        # --- اجزای لوکال ---
        local_load_MB = difficulty * input_MB * max(0.0, 1.0 - rho)
        s_exec_local = local_load_MB / max(f_local_MBps, 1e-6)
        # اجرای لوکال از max(now, parents_ready) شروع می‌شود
        start_local = max(s_ready_exec, now)
        finish_local = start_local + s_exec_local if (1.0 - rho) > 1e-8 else 0.0

        # --- اجزای ریموت (اگر ρ>0) ---
        if rho > 1e-8 and mode in ("rsu", "cloud"):
            remote_load_MB = difficulty * input_MB * rho
            # آپلود متناسب با ρ از ورودی
            size_up_bits = (input_MB * rho) * self._config.MB_to_bits
            s_upload = size_up_bits / max(rate_up, 1e-6)
            s_off = max(s_ready_off, now + s_upload)

            # صف فقط برای RSU
            if mode == "rsu":
                # EDF: صف فعلی + تسک جدید (فقط بخش ریموت)
                queue = list(self.rsu_queues[rsu_id])
                tmp = queue + [(remote_load_MB / max(f_remote_MBps, 1e-6), deadline, self._current_task_idx)]
                tmp.sort(key=lambda x: x[1])
                pos = [i for i, (_, dl, tid) in enumerate(tmp) if tid == self._current_task_idx][-1]
                s_queue = sum(tmp[i][0] for i in range(pos))
            else:
                s_queue = 0.0

            s_exec_remote = remote_load_MB / max(f_remote_MBps, 1e-6)
            s_down = (output_MB * rho) * self._config.MB_to_bits / max(rate_down, 1e-6)

            start_remote = max(s_ready_exec, s_off) + s_queue
            finish_remote = start_remote + s_exec_remote + s_down
        else:
            # بدون ریموت
            s_upload = 0.0
            s_queue = 0.0
            s_down = 0.0
            s_off = now
            s_exec_remote = 0.0
            finish_remote = 0.0

        # --- ترکیب ---
        finish_time = max(finish_local, finish_remote)
        total_delay = finish_time - now

        return {
            "illegal": False,
            "rho": float(rho),
            "s_local": float(s_exec_local),
            "s_upload": float(s_upload),
            "s_queue": float(s_queue),
            "s_exec_remote": float(s_exec_remote),
            "s_down": float(s_down),
            "finish_local": float(finish_local),
            "finish_remote": float(finish_remote),
            "finish_time": float(finish_time),
            "deadline": float(deadline)
        }

    # --- PATCH: snapshot + pretty print of RSU queues ---
    def _snapshot_rsu_queues(self):
        snap = {}
        for j in range(self._get_rsu_number()):
            # [(exec_time, deadline, tid)]
            snap[j] = [{"exec": float(et), "ddl": float(dl), "tid": int(tid)} for (et, dl, tid) in self.rsu_queues[j]]
        return snap

    def _print_episode_exec_summary(self):
        if not self.exec_trace:
            print("ℹ️ No tasks executed in this episode.")
            return
        n = len(self.exec_trace)
        mean_rho = sum(x.get("rho", 0.0) for x in self.exec_trace) / n
        partial_cnt = sum(1 for x in self.exec_trace if 1e-8 < x.get("rho", 0.0) < 1 - 1e-8)
        full_local = sum(1 for x in self.exec_trace if x.get("rho", 0.0) <= 1e-8 and x.get("mode") == "local")
        full_remote = sum(
            1 for x in self.exec_trace if x.get("rho", 0.0) >= 1 - 1e-8 and x.get("mode") in ("rsu", "cloud"))
        drops = sum(int(x.get("dropped", 0)) for x in self.exec_trace)

        # print("┌─ Episode Exec Summary ─────────────────────────")
        # print(
        #     f"│ tasks: {n} | mean rho: {mean_rho:.2f} | partials: {partial_cnt} | full_local: {full_local} | full_remote: {full_remote} | drops: {drops}")
        preview = self.exec_trace[:min(8, n)]
        for x in preview:
            mode = x.get("mode")
            rsu_id = x.get("rsu_id")
            where = mode if rsu_id is None else f'rsu#{rsu_id}'
            # print(
            #     f"│  task {x.get('task_id'):>2} -> {where}  ρ={x.get('rho', 0):.2f}  delay={x.get('delay', 0):.3f}  {'DROP' if x.get('dropped') else 'OK'}")
        # print("└───────────────────────────────────────────────")

    def encode_action(self, mode: str, rsu_id: int = None, rho: float = 1.0) -> int:
        """
        معکوس _map_scalar_to_triplet: از (mode, rsu_id, rho) به ایندکس اکشن اسکلار.
        """
        M = self._get_rsu_number()
        K = self.K_rho
        # نزدیک‌ترین سطرک/باکت به rho
        if K <= 1:
            rho_i = 0
        else:
            candidates = [i / (K - 1) for i in range(K)]
            rho_i = min(range(K), key=lambda i: abs(candidates[i] - rho))
        if mode == "local":
            adep = 0
        elif mode == "rsu":
            if rsu_id is None:
                rsu_id = 0
            adep = 1 + int(rsu_id)
        elif mode == "cloud":
            adep = M + 1
        else:
            adep = 0
        return int(adep * K + rho_i)

    def _get_vehicle_number(self) -> int:
        return self._vehicle_list.get_vehicle_number()

    def _get_rsu_number(self) -> int:
        return self._rsu_list.get_rsu_number()

    def _function_cache_allocation(self, action) -> None:
        action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]
        task = self._application.functions[self._current_task_idx]
        if action_arr[0] <= 4 + self._vehicle_list.get_vehicle_number():
            i = 0
            for rsu in self._rsu_list.get_rsu_list():
                if rsu._cache_list.is_category_present(task.get_kind()):
                    rsu.delete_task(task.get_kind())
                    self._cache_matrix.update_cache_status_by_zero(i, task.get_kind() - 1)
                i += 1
            re = self._rsu_list.get_rsu_list()[action_arr[1] - 1].store_task_with_popularity(
                task.get_output_size(),
                task.get_kind(),
                task.get_deadline(),
                self.popularity[task.get_kind() - 1],
                self.last_request[task.get_kind() - 1],
                self.frequency[task.get_kind() - 1])
            self._cache_matrix.update_cache_status_by_one(action_arr[1] - 1, task.get_kind() - 1)
            if re:
                for task_info in re:
                    self._rsu_list.get_rsu_list()[action_arr[1] - 1].delete_task(task_info)
                    self._cache_matrix.update_cache_status_by_zero(action_arr[1] - 1, task_info - 1)
        else:
            pass

    # def _function_compute_allocation(self, action) -> None:
    #
    #     action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]
    #     task = self._application.functions[self._current_task_idx]
    #     if action_arr[0] == 1:
    #         pass
    #     elif action_arr[0] <= 4:
    #         self._rsu_list.get_rsu_list()[action_arr[0] - 2].get_task_list().add_task_list(task.get_input_size())
    #     elif action_arr[0] <= (4 + self._vehicle_list.get_vehicle_number()):
    #         self._vehicle_list.get_vehicle_list()[action_arr[0] - 5].get_task_list().add_task_list(task.get_input_size())
    #     else:
    #         pass

    def _update_road(self, action) -> object:

        now = self._timeslot.get_now()

        self.last_road_heat = self.road_heat
        self.road_heat = [random.uniform(0, 0.1),
             random.uniform(0.2, 0.3),
             random.uniform(0.8, 1)]
        total = sum(self.road_heat)
        self.road_heat = [heat / total for heat in self.road_heat]

        for rsu_idx, rsu in enumerate(self._rsu_list.get_rsu_list()):
            if rsu._cache_list.get_cache_list():
                cache_list = list(rsu._cache_list.get_cache_list())
                new_cache_list = []
                for task in cache_list:
                    output, kind, ttl, pop, last_req, freq = task
                    ttl -= 1
                    if ttl > 0:
                        new_cache_list.append((output, kind, ttl, pop, last_req, freq))
                    else:
                        self._cache_matrix.update_cache_status_by_zero(rsu_idx, kind - 1)
                rsu._cache_list.set_cache_list(tuple(new_cache_list))

        for vehicle in self._vehicle_list.get_vehicle_list():
            vehicle.decrease_stay_time()
            process_ability = copy.deepcopy(vehicle.get_vehicle_compute_speed())
            vehicle.get_task_list().delete_data_list(process_ability)
            vehicle.get_task_list().add_by_slot(1)
            request = vehicle.generate_request()
            if request is not None:
                self.last_request[request - 1] = now
                self.frequency[request - 1] += 1
                self.request_history.append([now, request])

        for rsu in self._rsu_list.get_rsu_list():
            process_ability = copy.deepcopy(rsu.get_rsu_compute_speed())
            rsu.get_task_list().delete_data_list(process_ability)
            rsu.get_task_list().add_by_slot(2)

        phi = 0.9
        delta = 0.1
        counts = np.zeros(20)
        history_length = min(len(self.request_history), 100)
        current_history = self.request_history[-history_length:]
        for d in current_history:
            counts[d[1] - 1] += 1
        total_count = np.sum(counts)

        self.last_popularity = self.popularity
        if total_count == 0:
            self.popularity = np.zeros(20)
        else:
            for i in range(0, 20):
                popularity = 0
                for v in current_history:
                    if v[1] - 1 == i:
                        dt = self._timeslot.get_now() - v[0]
                        popularity += np.exp(-delta * dt)
                self.popularity[i] = self.last_popularity[i] + phi * popularity
            self.popularity /= np.sum(self.popularity)

        self._vehicle_list.delete_out_vehicle()

        # if self._config.vehicle_number[now] == 0:
        #     pass
        # elif self._vehicle_list.get_vehicle_number() + self._config.vehicle_number[now] > 100:
        #     pass
        # else:
        #     self._vehicle_list.add_stay_vehicle(self._config.vehicle_number[now])

        arrivals_raw = int(self._config.vehicle_number[now])

        # apply load scale
        arrivals = int(round(arrivals_raw * float(getattr(self, "load_scale", 1.0))))
        arrivals = max(0, arrivals)

        if arrivals == 0:
            pass
        elif self._vehicle_list.get_vehicle_number() + arrivals > 100:
            pass
        else:
            self._vehicle_list.add_stay_vehicle(arrivals)

        return self._vehicle_list, self._rsu_list

    # def get_time_reward(self, action):
    #     if action == 0:
    #         return -5.0  # یه پنالتی سبک برای نداشتن اقدام
    #
    #     action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]
    #     task = self._application.functions[self._current_task_idx]
    #     if action_arr[0] == 1:  # Cloud
    #         upload_time = self.state[0] * self._config.theta_rc
    #         wait_time = 0
    #         compute_time = 0
    #         download_time = self.state[2] * self._config.theta_rc
    #     elif action_arr[0] <= 4:  # RSU
    #         rsu = self._rsu_list.get_rsu_list()[action_arr[0] - 2]
    #         upload_time = self.state[0] * self._config.theta_rr
    #         wait_time = self.state[action_arr[0] + 5] / rsu.get_rsu_compute_speed()
    #         compute_time = self.state[0] / (self.state[1] * rsu.get_rsu_compute_speed())
    #         download_time = self._config.theta_rr * self.state[2]
    #     elif action_arr[0] <= (self._vehicle_list.get_vehicle_number() + 4):  # Vehicle
    #         vehicle = self._vehicle_list.get_vehicle_list()[action_arr[0] - 5]
    #         upload_time = self._config.theta_rv * self.state[0]
    #         wait_time = self.state[action_arr[0] + 5] / vehicle.get_vehicle_compute_speed()
    #         compute_time = self.state[0] / (self.state[1] * vehicle.get_vehicle_compute_speed())
    #         download_time = self._config.theta_rv * self.state[2]
    #     else:
    #         self.reward = -100
    #         return float(self.reward)
    #         # return -200
    #
    #     total_time = upload_time + wait_time + compute_time + download_time
    #
    #
    #
    #     # ---------------------------- ⚠️ بررسی ترتیب DAG
    #     max_parent_finish = 0
    #     for parent_idx in range(self._application.n_tasks):
    #         if self._application.dag[parent_idx][self._current_task_idx] == 1:
    #             finish = self._application.completion_times[parent_idx]
    #             if finish is None:
    #                 return -100  # اگر والد هنوز اجرا نشده → جریمه شدید
    #             max_parent_finish = max(max_parent_finish, finish)
    #
    #     now = self._timeslot.get_now()
    #     actual_start_time = max(now, max_parent_finish)
    #     actual_finish_time = actual_start_time + total_time
    #     delay = actual_finish_time - now
    #     deadline = task.get_deadline()
    #
    #     # ---------------------------- 🎯 طراحی reward
    #     if actual_finish_time > deadline:
    #         # reward = -delay  # جریمه به‌اندازه تأخیر
    #         reward =-100
    #     else:
    #         reward = 1.0 / (delay + 1e-6)  # پاداش بیشتر برای delay کمتر
    #
    #     # self.last_delay = total_time
    #     if isinstance(total_time, np.ndarray):
    #         total_time = float(total_time.item())
    #     self.last_delay = total_time
    #
    #     return float(reward)


    # def get_future_matrix(self, time, new_matrix, new_cachelist):
    #     if time == 1:
    #         new_matrix = copy.deepcopy(self._cache_matrix)
    #         new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[0]._cache_list.get_cache_list())))
    #         new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[1]._cache_list.get_cache_list())))
    #         new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[2]._cache_list.get_cache_list())))
    #
    #     for i in range(0, 3):
    #         if new_cachelist[i]:
    #             cache_list = new_cachelist[i]
    #             _new_cache_list = []
    #             for task in cache_list:
    #                 task_list = list(task)
    #                 task_list[2] -= 1
    #                 if task_list[2] > 0:
    #                     new_cachelist.append(tuple(task_list))
    #                 else:
    #                     new_matrix.update_cache_status_by_zero(0, task_list[1] - 1)
    #                     new_matrix.update_cache_status_by_zero(1, task_list[1] - 1)
    #                     new_matrix.update_cache_status_by_zero(2, task_list[1] - 1)
    #             new_cachelist[i] = tuple(_new_cache_list)
    #     return new_matrix, new_cachelist
    def get_future_matrix(self, time, new_matrix, new_cachelist):
        if time == 1:
            new_matrix = copy.deepcopy(self._cache_matrix)
            new_cachelist = [
                list(copy.deepcopy(self._rsu_list.get_rsu_list()[0]._cache_list.get_cache_list())),
                list(copy.deepcopy(self._rsu_list.get_rsu_list()[1]._cache_list.get_cache_list())),
                list(copy.deepcopy(self._rsu_list.get_rsu_list()[2]._cache_list.get_cache_list())),
                list(copy.deepcopy(self._rsu_list.get_rsu_list()[3]._cache_list.get_cache_list())),
                list(copy.deepcopy(self._rsu_list.get_rsu_list()[4]._cache_list.get_cache_list())),
            ]

        for i in range(self._config.rsu_number):
            if new_cachelist[i]:
                cache_list = new_cachelist[i]
                next_list = []
                for output_data, kind, ttl, pop, last_req, freq in cache_list:
                    ttl -= 1
                    if ttl > 0:
                        next_list.append((output_data, kind, ttl, pop, last_req, freq))
                    else:
                        new_matrix.update_cache_status_by_zero(i, kind - 1)
                new_cachelist[i] = next_list
        return new_matrix, new_cachelist

    def get_all_hitrate_reward(self):
        hitrate_reward = 0
        for k in range(0, 20):
            for r in range(0, 3):
                hitrate_reward += self.last_popularity[k] * self._cache_matrix[r][k] * self.last_road_heat[r]
        return hitrate_reward

    def get_current_hitrate_reward(self, action):
        if action == 0:
            return 0
            
        task = self._application.functions[self._current_task_idx]
        action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]

        if action_arr[0] <= 4 + self._vehicle_list.get_vehicle_number():
            hitrate_reward = 0
            for r in range(0, 3):
                hitrate_reward += self.last_popularity[task.get_kind() - 1] * self._cache_matrix[r][
                    task.get_kind() - 1] * self.last_road_heat[r] * self._get_vehicle_number()
            new_matrix, new_cachelist = self.get_future_matrix(1, [], [])
            for r in range(0, 3):
                hitrate_reward += self.popularity[task.get_kind() - 1] * new_matrix[r][
                    task.get_kind() - 1] * self._config.future_weight * self.road_heat[
                                      r] * self._get_vehicle_number()
            for i in range(0, 4):
                new_matrix, new_cachelist = self.get_future_matrix(0, new_matrix, new_cachelist)
                for r in range(0, 3):
                    hitrate_reward += self.popularity[task.get_kind() - 1] * new_matrix[r][
                        task.get_kind() - 1] * self._config.future_weight ** (i + 2) * self.road_heat[
                                          r] * self._get_vehicle_number()
        else:
            hitrate_reward = 0
        return hitrate_reward

    # def get_non_caching_hitrate_reward(self):
    #     task = self._application.functions[self._current_task_idx]
    #     # ------------------------------------اینو اضافه کردم
    #     non_caching_hitrate_reward = 0
    #     for k in range(0, 20):
    #         if task.get_kind() == k:
    #             hit = 1
    #         else:
    #             hit = 0
    #         non_caching_hitrate_reward += self.popularity[k] * hit
    #     return non_caching_hitrate_reward

    def step(self, action):
        import numpy as np

        dt = getattr(self._config, "time_slot_dt", 1.0)
        now_slots = float(self._timeslot.get_now())
        now = now_slots * dt


        task = self._application.functions[self._current_task_idx]

        if self.pred is not None:
            self.predicted_flow = float(self.pred.get_flow(self._t_idx))
            try:
                c_global = float(self.pred.get_congestion_factor(self._t_idx))
            except Exception:
                c_global = 0.0

            # ---  ساخت scale مخصوص هر RSU ---
            # beta = 0.6  # شدت اثر ترافیک روی پهنای‌باند
            beta = float(getattr(self, "congestion_beta", 0.6))
            self.bandwidth_scale_per_rsu = []
            if not hasattr(self, "_rsu_local_weight") or len(self._rsu_local_weight) != self._get_rsu_number():
                self._rsu_local_weight = []
                road_len = float(self._config.road_range)
                for rsu in self._rsu_list.get_rsu_list():
                    x = rsu.get_position() / max(road_len, 1e-6)
                    w_j = 0.5 + 0.5 * (1.0 - abs(2.0 * x - 1.0))
                    self._rsu_local_weight.append(float(w_j))

            for j, w_j in enumerate(self._rsu_local_weight):
                c_j = c_global * w_j
                scale_j = max(0.05, 1.0 - beta * c_j)
                self.bandwidth_scale_per_rsu.append(float(scale_j))

            if self.bandwidth_scale_per_rsu:
                self.bandwidth_scale = float(sum(self.bandwidth_scale_per_rsu) / len(self.bandwidth_scale_per_rsu))
            else:
                self.bandwidth_scale = 1.0

        else:
            self.predicted_flow = 0.0
            self.bandwidth_scale = 1.0
            self.bandwidth_scale_per_rsu = [1.0 for _ in range(self._get_rsu_number())]

        # ---  تخمین تاخیر RSUها در لحظه‌ی فعلی قبل از تصمیم ---
        rsu_delay_est_vec = self._estimate_rsu_delays(task, now)

        actual_flow = self._get_actual_flow(self._t_idx)
        self.actual_flow = actual_flow  # برای info

        msg = f"[FLOW] t={self._t_idx:4d}  pred={float(self.predicted_flow):.3f}  scale={float(self.bandwidth_scale):.3f}"
        if actual_flow is not None:
            msg += f"  | actual={actual_flow:.3f}"
        # print(msg)

        # 1) والدها آماده؟ ممنوعیت اجرای قبل از آماده‌شدن (DAG)
        if self._current_task_idx not in self._application.get_ready_tasks(now):
            info = {"error": "parent_not_finished", "task": self._current_task_idx}
            return np.array(self.state, np.float32), -self._config.penalty_illegal, True, info

        # 2) تفسیر اکشن decode partial action
        mode, rsu_id, rho = self._map_scalar_to_triplet(int(action))

        # 3) محاسبه‌ی زمان‌ها
        tdict = self._compute_times_partial(task, mode, rsu_id, rho, now)
        rho_eff = float(tdict["rho"])  # ρ موثر پس از اعمال منطق local/remote
        if tdict.get("illegal", False):
            info = {"error": "illegal_parent", "task": self._current_task_idx}
            return np.array(self.state, np.float32), -self._config.penalty_illegal, True, info

        finish_time = tdict["finish_time"]
        delay = finish_time - now
        dropped = 1 if finish_time > tdict["deadline"] else 0

        # 4) به‌روزرسانی وضعیت تسک
        if dropped:
            self._application.mark_completed(self._current_task_idx, float("inf"))
            self.dropped_tasks_in_episode += 1
            # print(
            #     f"⚠️ Task {self._current_task_idx} drop (deadline={tdict['deadline']:.3f}, finish={finish_time:.3f}, rho={rho:.2f}, node={mode}{'' if rsu_id is None else f'#{rsu_id}'})")
        else:
            self._application.mark_completed(self._current_task_idx, finish_time)
            self.current_episode_delays.append(delay)
            # print(
            #     f"✅ Task {self._current_task_idx} done (finish={finish_time:.3f}, delay={delay:.3f}, rho={rho:.2f}, node={mode}{'' if rsu_id is None else f'#{rsu_id}'})")
# ------------------------------------------------------------------------------------------------------------------------
        self._printed_tasks = getattr(self, "_printed_tasks", set())
        if not dropped and self._current_task_idx not in self._printed_tasks:
            # print(
            #     f":))))) Task {self._current_task_idx} done (finish={finish_time:.3f}, delay={delay:.3f}, rho={rho:.2f}, node={mode}{'' if rsu_id is None else f'#{rsu_id}'})")
            self._printed_tasks.add(self._current_task_idx)

        # 5) اگر RSU بود، تسک را به صف اضافه کن (برای تسک‌های بعدی)
        if mode == "rsu" and rho > 1e-8:
            remote_exec = tdict["s_exec_remote"]
            # self.rsu_queues[rsu_id].append(
            #     (float(remote_exec), float(task.get_deadline()), int(self._current_task_idx)))
            self.rsu_queues[rsu_id].append(
                (float(remote_exec), float(tdict["deadline"]), int(self._current_task_idx))
            )
            self.rsu_queues[rsu_id].sort(key=lambda x: x[1])

        self.exec_trace.append({
            "t": float(now),
            "task_id": int(self._current_task_idx),
            "node": mode,
            "mode": mode,
            "rsu_id": int(rsu_id) if rsu_id is not None else None,
            "rho": float(rho_eff),
            "delay": float(delay),
            "dropped": int(dropped),
            "finish_local": tdict["finish_local"],
            "finish_remote": tdict["finish_remote"],
            "finish_time": float(finish_time),
            "deadline": float(tdict["deadline"]),
            "finish_s": float(finish_time),
            "slack_s": float(tdict["deadline"] - finish_time),
            "s_upload": tdict["s_upload"],
            "s_queue": tdict["s_queue"],
            "s_exec_remote": tdict["s_exec_remote"],
            "s_down": tdict["s_down"],

            # --- تخمین تاخیر RSUها در لحظه تصمیم ---
            "rsu_delay_est": [float(d) for d in rsu_delay_est_vec],
            "chosen_rsu_delay_est": (
                float(rsu_delay_est_vec[rsu_id])
                if (mode == "rsu" and rsu_id is not None and 0 <= rsu_id < len(rsu_delay_est_vec))
                else None
            ),
        })

        self.queue_snapshots.append(self._snapshot_rsu_queues())

        # 6) پاداش
        norm_delay = delay / max(tdict["deadline"], 1e-6)  # هر دو بر حسب ثانیه
        reward = - (self._config.w_delay * norm_delay + self._config.w_drop * dropped)

        # 7) پیشروی زمان (یک اسلات) و آپدیت محیط
        self._timeslot.add_time()
        self._vehicle_list, self._rsu_list = self._update_road(action=None)

        # در انتهای step، بعد از self._update_road(...)
        dt = getattr(self._config, "time_slot_dt", 1.0)
        for j in range(self._get_rsu_number()):
            new_q, remain = [], float(dt)
            for (exec_time, ddl, tid) in self.rsu_queues[j]:
                if remain <= 0:
                    new_q.append((exec_time, ddl, tid))
                    continue
                if exec_time > remain:
                    new_q.append((exec_time - remain, ddl, tid))
                    remain = 0.0
                else:
                    remain -= exec_time
            self.rsu_queues[j] = new_q

        # 8) انتخاب تسک آماده‌ی بعدی
        advance_limit = 100  # تا حداکثر 100 اسلات جلو برو
        steps_advanced = 0
        while True:
            now2_slots = float(self._timeslot.get_now())
            dt = getattr(self._config, "time_slot_dt", 1.0)
            now2 = now2_slots * dt
            if self._application.is_finished():
                done = True
                break
            ready = self._application.get_ready_tasks(now2)
            if ready:
                self._current_task_idx = ready[0]
                done = False
                break
            # اگر آماده نیست، یک اسلات جلو برو و محیط را آپدیت کن
            if steps_advanced >= advance_limit:
                done = True
                # print("⛔ هیچ تسکی آماده نشد (fast-forward حد). اپیزود تموم میشه.")
                break

            self._timeslot.add_time()
            self._vehicle_list, self._rsu_list = self._update_road(action=None)
            # صف RSU را مثل قبل یک اسلات کم کن …
            for j in range(self._get_rsu_number()):
                new_q, remain = [], float(dt)
                for (exec_time, ddl, tid) in self.rsu_queues[j]:
                    if exec_time > remain:
                        new_q.append((exec_time - remain, ddl, tid));
                        remain = 0.0
                    else:
                        remain -= exec_time
                self.rsu_queues[j] = new_q
            steps_advanced += 1

        # 9) obs جدید بسازیم (فعلاً مثل قبل + predicted_flow + extras)
        # در مرحله 2 state را دقیقاً منطبق با مقاله بازطراحی می‌کنیم
        next_obs = self._build_obs_with_extras
        # self.state = next_obs

        next_obs = self._ensure_obs_size(next_obs)
        self.state = next_obs

        # 10) لاگ نهایی info (همه جزئیات)
        info = {
            "delay": float(delay),
            "dropped": int(dropped),
            "node": mode,
            "rsu_id": int(rsu_id) if rsu_id is not None else None,
            "rho": float(rho_eff),
            "time_components": {
                "s_local": tdict["s_local"],
                "s_upload": tdict["s_upload"],
                "s_queue": tdict["s_queue"],
                "s_exec_remote": tdict["s_exec_remote"],
                "s_down": tdict["s_down"],
            },
            "deadline": float(tdict["deadline"]),  # ثانیه
            "finish_time": float(finish_time),
            "cur_hitrate": self.get_current_hitrate_reward(action),
            "all_hitrate": self.get_all_hitrate_reward(),
            "rsu_delay_est": [float(d) for d in rsu_delay_est_vec],
            "chosen_rsu_delay_est": (
                float(rsu_delay_est_vec[rsu_id])
                if (mode == "rsu" and rsu_id is not None and 0 <= rsu_id < len(rsu_delay_est_vec))
                else None
            ),

        }

        # 11) ثبت میانگین‌ها در پایان اپیزود
        if done:
            if self.current_episode_delays:
                avg_delay = float(sum(self.current_episode_delays) / len(self.current_episode_delays))
                self.delay_per_episode.append(avg_delay)
                # print(f"📉 میانگین delay اپیزود: {avg_delay:.3f}")
            if self.total_tasks_in_episode > 0:
                ratio = self.dropped_tasks_in_episode / self.total_tasks_in_episode
                self.dropped_ratio_per_episode.append(ratio)
                # print(f"📉 Dropped Task Ratio اپیزود: {ratio:.3f}")
# ----------------------------------------------------------------------------------------------
            self._print_episode_exec_summary()

            # print(
            #     "real_delay=", info["delay"],
            #     "chosen_est=", info["chosen_rsu_delay_est"],
            #     "all_est=", info["rsu_delay_est"]
            # )
# -------------------------------------------------------------------------------------------------
            import json, os
            log_dir = getattr(self, "_log_dir", "./episode_logs")
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, f"queues_ep{len(self.delay_per_episode)}.jsonl"), "w",
                      encoding="utf-8") as f:
                for snap in self.queue_snapshots:
                    f.write(json.dumps(snap, ensure_ascii=False) + "\n")

            with open(os.path.join(log_dir, f"exec_ep{len(self.delay_per_episode)}.json"), "w", encoding="utf-8") as f:
                json.dump(self.exec_trace, f, ensure_ascii=False, indent=2)

            # --- پاکسازی برای اپیزود بعد ---
            self.current_episode_delays = []
            self.total_tasks_in_episode = 0
            self.dropped_tasks_in_episode = 0
            self.exec_trace = []
            self.queue_snapshots = []

            # --- ذخیره‌ی سری پیش‌بینی هر اپیزود ---
            try:
                import os, matplotlib.pyplot as plt
                import numpy as np
                log_dir = getattr(self, "_log_dir", "./episode_logs")
                os.makedirs(log_dir, exist_ok=True)
                # ep_id = len(self.delay_per_episode)
                ep_id = int(getattr(self, "_log_episode_id", getattr(self, "episode_id", 0)))


                import csv
                csv_path = os.path.join(log_dir, f"pred_series_ep{ep_id}.csv")
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    # ستون‌ها: اندیس t، پیش‌بینی، واقعی (اگر نباشد خالی)، scale
                    w.writerow(["t_idx", "flow_pred", "flow_actual", "bandwidth_scale"])
                    for i in range(len(self.flow_pred_trace)):
                        pred_i = self.flow_pred_trace[i]
                        act_i = self.flow_true_trace[i] if i < len(self.flow_true_trace) else None
                        sc_i = self.scale_trace[i] if i < len(self.scale_trace) else None
                        w.writerow([i, pred_i, ("" if act_i is None else act_i), sc_i])
                # print(f"[OK] saved pred series CSV: {csv_path}")
                # ------------------------------------------------------------------------------------------------------

                plt.figure(figsize=(10, 4))
                xs = np.arange(len(self.flow_pred_trace))
                plt.plot(xs, self.flow_pred_trace, label="predicted flow (veh/Δt)")

                if any(v is not None for v in self.flow_true_trace):
                    # اگر واقعی‌ها داریم، NaN برای مقادیر None بذاریم تا خط شکسته نشود
                    true_series = [(np.nan if v is None else float(v)) for v in self.flow_true_trace]
                    plt.plot(xs, true_series, linestyle="--", label="actual flow")

                plt.xlabel("step")
                plt.ylabel("flow")
                plt.title(f"Episode {ep_id} — Flow prediction vs. actual")
                plt.legend(loc="best")

                ax2 = plt.gca().twinx()
                ax2.plot(xs, self.scale_trace, alpha=0.7, label="bandwidth scale")
                ax2.set_ylabel("scale")

                lines_1, labels_1 = plt.gca().get_legend_handles_labels()
                lines_2, labels_2 = ax2.get_legend_handles_labels()
                plt.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

                plt.tight_layout()
                png_path = os.path.join(log_dir, f"pred_series_ep{ep_id}.png")
                plt.savefig(png_path)
                # print(f"[OK] saved pred plot: {png_path}")
                # ------------------------------------------------------------------------------------------------------
                plt.close()

            except Exception as e:
                print(f"[WARN] could not save pred plot: {e}")


        # حرکت زمان پیش‌بینی در هر گام
        self._t_idx += 1
        if self.pred is not None:
            try:
                pf = float(self.pred.get_flow(self._t_idx))
                # sc = float(self.pred.get_bandwidth_scale(self._t_idx, beta=0.6))
                sc = float(
                    self.pred.get_bandwidth_scale(self._t_idx, beta=float(getattr(self, "congestion_beta", 0.6))))

            except Exception:
                pf, sc = 0.0, 1.0
            self.flow_pred_trace.append(pf)
            self.scale_trace.append(sc)
            self.flow_true_trace.append(self._get_actual_flow(self._t_idx))

        info.update({
            "predicted_flow": float(self.predicted_flow),
            "bandwidth_scale": float(self.bandwidth_scale),
            "actual_flow": float(self.actual_flow) if self.actual_flow is not None else None,

        })

        return np.array(next_obs, dtype=np.float32), float(reward), bool(done), info

    @property
    def _build_obs_with_extras(self):
        # همانی که در reset ساخته‌ای را دوباره می‌سازیم
        task = self._application.functions[self._current_task_idx]

        obs_1 = [task.get_input_size(), task.get_difficulty(), task.get_output_size(), task.get_kind(),
                 task.get_deadline()]
        obs_2 = [rsu.get_sum_tasks() for rsu in self._rsu_list.get_rsu_list()]
        obs_3 = [v.get_sum_tasks() for v in self._vehicle_list.get_vehicle_list()]
        obs_4 = list(self.popularity)
        obs_5 = [j for i in self._cache_matrix for j in i]
        obs_6 = list(self.road_heat)
        obs_7 = []
        pad = 104 - self._vehicle_list.get_vehicle_number() - self._rsu_list.get_rsu_number() - 1
        if pad > 0:
            obs_7 = [self._config.threshold_datasize] * pad
        obs_8 = [getattr(self, "predicted_flow", 0.0)]

        # --- NEW: تخمین delay هر RSU برای همین تسک ---
        now_slots = float(self._timeslot.get_now())
        dt = getattr(self._config, "time_slot_dt", 1.0)
        now_sec = now_slots * dt
        rsu_delays = self._estimate_rsu_delays(task, now_sec)
        obs_9 = rsu_delays

        Vehicle = self._vehicle_list.get_vehicle_list()[0]
        vehicle_speed = Vehicle.get_speed()
        vehicle_position = Vehicle.get_position()
        min_distance = min(abs(vehicle_position - rsu.get_position()) for rsu in self._rsu_list.get_rsu_list())
        obs_p_extra = [vehicle_speed, min_distance]

        obs = (
                obs_1 + obs_2 + obs_3 + obs_4 + obs_5 + obs_6 +
                obs_7 + obs_8 + obs_9 + obs_p_extra
        )
        obs = self._ensure_obs_size(obs)
        return obs

    def render(self, mode="human") -> Optional[Union[RenderFrame, List[RenderFrame]]]:
        pass

    def close(self):
        pass
