import copy
import random
import time
from typing import Optional, Union, List, Tuple
import gym
import numpy as np
from gym import spaces
from gym.core import RenderFrame, ObsType
from envs import config
from envs.dataStruct import VehicleList, RSUList, TimeSlot, Function, CacheStatus, Application, generate_random_application
from traffic_predictor import TrafficPredictor
try:
    import gymnasium as gym
    from gymnasium import spaces
    from gymnasium.core import RenderFrame, ObsType
except ImportError:
    import gym
    from gym import spaces
    from gym.core import RenderFrame, ObsType

import gymnasium as gym
from gymnasium import spaces
from gymnasium.core import RenderFrame, ObsType


from tools.eval.predictor import CSVPlaybackPredictor
from pathlib import Path



class RoadState(gym.Env):
    """updating"""

    def __init__(
            self,
            env_config: Optional[config.VehicularEnvConfig] = None,
            time_slot: Optional[TimeSlot] = None,
            vehicle_list: Optional[VehicleList] = None,
            rsu_list: Optional[RSUList] = None,
            function: Optional[Function] = None,
            cache_status: Optional[CacheStatus] = None,
            
            
    ):
        self.traffic_predictor = TrafficPredictor(
            model_path="../lstm_traffic_model.pt",
            scaler_path="../scaler.pkl"
        )
        self.recent_flows = [150.0] * 12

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


        # self._application = generate_random_application(num_tasks=5, seed=int(time.time()))
        self._application = generate_random_application(num_tasks=10, seed=int(time.time()))

        self._current_task_idx = None  # برای نگه‌داری index تسکی که agent باید درباره‌اش تصمیم بگیره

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

        self.delay_per_episode = []  # ذخیره میانگین delay هر اپیزود
        self.current_episode_delays = []  # ذخیره delay همه تسک‌های یک اپیزود فعلی
        # ------------------------------------------------------------
        # self.action_space = spaces.Discrete(self._config.action_size)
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

        # self.last_delay = 0.0

        self.total_tasks_in_episode = 0
        self.dropped_tasks_in_episode = 0
        self.dropped_ratio_per_episode = []

        # صف منطقی برای RSUها: [(exec_time, deadline, task_id)]
        self.rsu_queues = {j: [] for j in range(self._get_rsu_number())}
        self.exec_trace = []  # لاگ اجرای تسک‌ها در اپیزود
        self.queue_snapshots = []  # اسنپ‌شات صف RSU بعد از هر اکشن

        # هر آیتم: (exec_time, deadline, task_id)

        try:
            # اول ماهانه، اگر نبود یک‌روزه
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

        # برای نمودار اپیزود:
        self.flow_trace = []
        self.scale_trace = []

        # بعد از تعریف self.flow_trace و self.scale_trace:
        self.flow_pred_trace = []  # پیش‌بینی
        self.flow_true_trace = []  # واقعی (اگر در CSV موجود باشد)

        self.reset()

    def reset(
            self,
            *,
            seed: Optional[int] = None,
            return_info: bool = False,
            options: Optional[dict] = None,
    ) -> Union[ObsType, Tuple[ObsType, dict]]:

        self.last_delay = 0.0

        self._timeslot.reset()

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

        # self._application = generate_random_application(num_tasks=5, seed=seed or int(time.time()))
        self._application = generate_random_application(num_tasks=10, seed=int(time.time()))

        now = self._timeslot.get_now()
        ready_tasks = self._application.get_ready_tasks(now)

        self._current_task_idx = ready_tasks[0]  # فقط اولین تسک آماده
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
        # در reset() بعد از ساخت RSUList/VehicleList:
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

        Vehicle = self._vehicle_list.get_vehicle_list()[0]
        vehicle_speed = Vehicle.get_speed()
        vehicle_position = Vehicle.get_position()
        # پیدا کردن نزدیک‌ترین RSU
        min_distance = float("inf")
        for rsu in self._rsu_list.get_rsu_list():
            dist = abs(vehicle_position - rsu.get_position())
            if dist < min_distance:
               min_distance = dist

        task_deadline = task.get_deadline()

        self.total_tasks_in_episode = self._application.n_tasks
        self.dropped_tasks_in_episode = 0
        # ------------------


        obs_p_extra = [vehicle_speed, min_distance, task_deadline]
        self.state = obs_1 + obs_2 + obs_3 + obs_4 + obs_5 + obs_6 + obs_7 + obs_8 + obs_p_extra

        self.observation_space = spaces.Box(
            low=-1e9, high=1e9, shape=(len(self.state),), dtype=np.float32
        )

        self._t_idx = 0  # یا:
        # import numpy as np
        # self._t_idx = np.random.randint(0, 288)  # اگر خواستی شروع تصادفی در روز
        if self.pred is not None:
            self.predicted_flow = self.pred.get_flow(self._t_idx)
            self.bandwidth_scale = self.pred.get_bandwidth_scale(self._t_idx, beta=0.6)
        else:
            self.predicted_flow = 0.0
            self.bandwidth_scale = 1.0

        # تنظیم اندیس پیش‌بینی
        self._t_idx = 0
        if self.pred is not None:
            self.predicted_flow = float(self.pred.get_flow(self._t_idx))
            self.bandwidth_scale = float(self.pred.get_bandwidth_scale(self._t_idx, beta=0.6))
            actual0 = self._get_actual_flow(self._t_idx)
        else:
            self.predicted_flow = 0.0
            self.bandwidth_scale = 1.0
            actual0 = None

        # پاک کردن ردّ اپیزود برای نمودار (از نو)
        self.flow_pred_trace = [float(self.predicted_flow)]
        self.flow_true_trace = [actual0]  # ممکن است None باشد
        self.scale_trace = [float(self.bandwidth_scale)]

        return np.array(self.state, dtype=np.float32)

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

    def map_scalar_to_pair(self, a: int):
        """
        نگاشت یک اکشن اسکالر به زوج (adep, adl)
        adep ∈ {local, rsu_j, cloud} و adl ∈ {no_cache, rsu_k}
        طرح پیشنهادی:
        action_space = (M+2) * (M+1)
        index = a ∈ [0 .. (M+2)*(M+1)-1]
        adep = index // (M+1)   in [0..M+1]
        adl  = index %  (M+1)   in [0..M]
        """
        M = self._get_rsu_number()
        base = M + 1
        total = (M + 2) * (M + 1)
        a = int(a) % total
        adep = a // base  # 0..M+1  (0:local, 1..M:rsu, M+1:cloud)
        adl = a % base  # 0..M    (0:no-cache, 1..M:cache@rsu_k)
        return adep, adl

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

    def _v2i_uplink_rate_bps(self, vehicle, rsu, now_time: float) -> float:
        B = self._config.bandwidth_hz
        P = self._config.tx_power_w
        N0 = self._config.noise_power_w
        alpha = self._config.pathloss_exp
        fc = self._config.carrier_freq_hz

        # فاصله‌ی 1بعدی روی جاده
        d = abs(vehicle.get_position() - rsu.get_position()) + 1e-6

        # مدل ساده داپلر (فِیدینگ ثابت با فاز متغیر) — |h|=1
        # می‌تونیم بعداً ریلی/رایسین اضافه کنیم
        h_abs = 1.0

        # ↓↓↓ پهنای‌باند موثر با توجه به ازدحام پیش‌بینی‌شده
        if hasattr(self, "bandwidth_scale"):
            B = B * float(self.bandwidth_scale)

        snr = (h_abs * h_abs * P) / (N0 * (d ** alpha))
        rate = B * np.log2(1.0 + snr)  # bit/s

        return float(max(rate, 1e-6))


    def _compute_times(self, task, mode: str, rsu_id: int, now: float):
        """
        خروجی: dict
          s_upload, s_off, s_queue, s_exec, s_down, s_comp, finish_time
        """
        # 1) آماده‌سازی پارامترها
        size_up_bits = float(task.get_input_size()) * self._config.MB_to_bits
        size_down_bits = float(task.get_output_size()) * self._config.MB_to_bits
        deadline = float(task.get_deadline())

        # 2) آماده‌سازی آماده بودن والدها (معادلات 5 و 9)
        s_ready_off = 0.0
        s_ready_exec = 0.0
        for p in range(self._application.n_tasks):
            if self._application.dag[p][self._current_task_idx] == 1:
                ft = self._application.completion_times[p]
                if ft is None:
                    # والد هنوز تمام نشده: محیط قبل از فراخوانی step این رو چک می‌کنه
                    return {"illegal": True}
                s_ready_off = max(s_ready_off, ft)
                s_ready_exec = max(s_ready_exec, ft)

        # 3) تعیین نرخ انتقال و سرعت محاسبات
        if mode == "local":
            rate_up = np.inf
            rate_down = np.inf
            f_cps = self._config.f_local_cps
            s_upload = 0.0
            s_down = 0.0
            rho = 0.0
            rho_eff = 0.0
        elif mode == "rsu":
            rsu = self._rsu_list.get_rsu_list()[rsu_id]
            # نرخ uplink با شانون
            vehicle = self._vehicle_list.get_vehicle_list()[0]  # ساده: خودرو 0 (می‌تونیم به ازای هر تسک هم نگه داریم)
            rate_up = self._v2i_uplink_rate_bps(vehicle, rsu, now)
            rate_down = self._config.download_rate_edge_bps
            f_cps = rsu.get_rsu_compute_speed()
            s_upload = size_up_bits / rate_up
            s_down = size_down_bits / rate_down
        elif mode == "cloud":
            # uplink به کلود: می‌تونی از نرخ RSU تخمین بزنی یا پارامتر جدا تعریف کنی
            # rate_up = self._config.bandwidth_hz * 0.5  # مثال: نصف B
            # rate_down = self._config.bandwidth_hz * 0.5
            scale = float(getattr(self, "bandwidth_scale", 1.0))
            rate_up = self._config.bandwidth_hz * scale * 0.5
            rate_down = self._config.bandwidth_hz * scale * 0.5
            f_cps = self._config.f_cloud_cps
            s_upload = size_up_bits / max(rate_up, 1e-6)
            s_down = size_down_bits / max(rate_down, 1e-6)
        else:
            raise ValueError(mode)

        # 4) s_off طبق (7)
        s_off = max(s_ready_off, now + s_upload)

        # 5) زمان اجرای محاسبات (cycles/f)
        # cycles را از difficulty*size به cycles نگاشت می‌کنیم
        # cycles = float(task.get_difficulty()) * float(task.get_input_size()) * self._config.cycle_per_MB
        # s_exec = cycles / max(f_cps, 1e-6)
        # 5) زمان اجرای محاسبات با واحد سازگار MB/s
        # قبلاً: cycles = difficulty * input_size * cycle_per_MB  -> s_exec = cycles / f_cps
        # الان:  s_exec = (difficulty * input_size_MB) / compute_rate_MBps
        input_MB = float(task.get_input_size())
        difficulty = float(task.get_difficulty())

        if mode == "local":
            vehicle = self._vehicle_list.get_vehicle_list()[0]
            compute_MBps = float(vehicle.get_vehicle_compute_speed())
        elif mode == "rsu":
            compute_MBps = float(self._rsu_list.get_rsu_list()[rsu_id].get_rsu_compute_speed())
        elif mode == "cloud":
            compute_MBps = float(getattr(self._config, "cloud_compute_MBps", 500.0))
        else:
            compute_MBps = 1.0  # fallback

        s_exec = (difficulty * input_MB) / max(compute_MBps, 1e-6)


        # 6) صف RSU طبق (8) (فقط برای RSU)
        if mode == "rsu":
            # صف فعلی را کپی کن و تسک جدید را درج کن (deadline کوچک‌تر جلوتر)
            queue = list(self.rsu_queues[rsu_id])  # [(exec_time, deadline, tid), ...]
            # درج تسک جدید بصورت موقت برای محاسبه‌ی s_queue
            tmp = queue + [(s_exec, deadline, self._current_task_idx)]
            tmp.sort(key=lambda x: x[1])  # ترتیب با deadline
            # موقعیت تسک جدید
            pos = [i for i, (_, dl, tid) in enumerate(tmp) if tid == self._current_task_idx][-1]
            s_queue = sum(tmp[i][0] for i in range(pos))
        else:
            s_queue = 0.0

        # 7) اجرای واقعی با لحاظ s_exec_ready (9) و (11)
        s_exec_start = max(s_ready_exec, s_off) + s_queue
        s_exec_finish = s_exec_start + s_exec

        # 8) دانلود نتیجه (12) و s_comp (13)
        finish_time = s_exec_finish + s_down
        s_comp = (s_off - now) + s_queue + s_exec + s_down

        return {
            "illegal": False,
            "s_upload": float(s_upload),
            "s_off": float(s_off),
            "s_queue": float(s_queue),
            "s_exec": float(s_exec),
            "s_down": float(s_down),
            "s_comp": float(s_comp),
            "finish_time": float(finish_time),
            "deadline": deadline,
        }

    # --- PATCH: partial offloading time model ---
    def _compute_times_partial(self, task, mode: str, rsu_id: int, rho: float, now: float):
        """
        ρ∈[0,1]: سهمِ اجرای 'ریموت' است. (1-ρ) روی لوکال اجرا می‌شود.
        finish_time = max(finish_local, finish_remote)  (اگر یکی صفر باشد یعنی آن شاخه وجود ندارد)
        """
        # --- پایه‌ها ---
        input_MB = float(task.get_input_size())
        output_MB = float(task.get_output_size())
        difficulty = float(task.get_difficulty())
        deadline = float(task.get_deadline())

        # آماده بودن والدها (مثل قبل)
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
            rate_up = self._v2i_uplink_rate_bps(vehicle, rsu, now)
            rate_down = self._config.download_rate_edge_bps
        elif mode == "cloud":
            f_remote_MBps = float(getattr(self._config, "cloud_compute_MBps", 500.0))
            # از پارامتر ساده برای کلود استفاده می‌کنیم
            scale = float(getattr(self, "bandwidth_scale", 1.0))
            rate_up = self._config.bandwidth_hz * scale * 0.5
            rate_down = self._config.bandwidth_hz * scale * 0.5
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

        print("┌─ Episode Exec Summary ─────────────────────────")
        print(
            f"│ tasks: {n} | mean rho: {mean_rho:.2f} | partials: {partial_cnt} | full_local: {full_local} | full_remote: {full_remote} | drops: {drops}")
        preview = self.exec_trace[:min(8, n)]
        for x in preview:
            mode = x.get("mode")
            rsu_id = x.get("rsu_id")
            where = mode if rsu_id is None else f'rsu#{rsu_id}'
            print(
                f"│  task {x.get('task_id'):>2} -> {where}  ρ={x.get('rho', 0):.2f}  delay={x.get('delay', 0):.3f}  {'DROP' if x.get('dropped') else 'OK'}")
        print("└───────────────────────────────────────────────")

    # در envs/environment.py داخل کلاس RoadState اضافه کن:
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
        """放置缓存任务"""
        action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]  # 找出具体的计算节点和缓存节点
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

    def _function_compute_allocation(self, action) -> None:

        action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]
        task = self._application.functions[self._current_task_idx]
        if action_arr[0] == 1:
            pass
        elif action_arr[0] <= 4:
            self._rsu_list.get_rsu_list()[action_arr[0] - 2].get_task_list().add_task_list(task.get_input_size())
        elif action_arr[0] <= (4 + self._vehicle_list.get_vehicle_number()):
            self._vehicle_list.get_vehicle_list()[action_arr[0] - 5].get_task_list().add_task_list(task.get_input_size())
        else:
            pass

    def _update_road(self, action) -> object:

        self._timeslot.add_time()
        now = self._timeslot.get_now()

        self.last_road_heat = self.road_heat
        self.road_heat = [random.uniform(0, 0.1),
             random.uniform(0.2, 0.3),
             random.uniform(0.8, 1)]
        total = sum(self.road_heat)
        self.road_heat = [heat / total for heat in self.road_heat]

        for rsu in self._rsu_list.get_rsu_list():
            if rsu._cache_list.get_cache_list():
                cache_list = list(rsu._cache_list.get_cache_list())
                new_cache_list = []
                for task in cache_list:
                    task_list = list(task)
                    task_list[2] -= 1
                    if task_list[2] > 0:
                        new_cache_list.append(tuple(task_list))
                    else:
                        self._cache_matrix.update_cache_status_by_zero(0, task_list[1] - 1)
                        self._cache_matrix.update_cache_status_by_zero(1, task_list[1] - 1)
                        self._cache_matrix.update_cache_status_by_zero(2, task_list[1] - 1)
                rsu._cache_list.set_cache_list(tuple(new_cache_list))

        # if action != 0:
        #     self._function_cache_allocation(action)
        #     self._function_compute_allocation(action)
        if action is not None and isinstance(action, (int, np.integer)) and action != 0:
            try:
                self._function_cache_allocation(action)
                self._function_compute_allocation(action)
            except Exception as e:
                print(f"[WARN] legacy cache/compute allocation skipped: {e}")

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

        if self._config.vehicle_number[now] == 0:
            pass
        elif self._vehicle_list.get_vehicle_number() + self._config.vehicle_number[now] > 100:
            pass
        else:
            self._vehicle_list.add_stay_vehicle(self._config.vehicle_number[now])

        return self._vehicle_list, self._rsu_list

    def get_time_reward(self, action):
        if action == 0:
            return -5.0  # یه پنالتی سبک برای نداشتن اقدام

        action_arr = [(action - 1) // 3 + 1, (action - 1) % 3 + 1]
        task = self._application.functions[self._current_task_idx]
        if action_arr[0] == 1:  # Cloud
            upload_time = self.state[0] * self._config.theta_rc
            wait_time = 0
            compute_time = 0
            download_time = self.state[2] * self._config.theta_rc
        elif action_arr[0] <= 4:  # RSU
            rsu = self._rsu_list.get_rsu_list()[action_arr[0] - 2]
            upload_time = self.state[0] * self._config.theta_rr
            wait_time = self.state[action_arr[0] + 5] / rsu.get_rsu_compute_speed()
            compute_time = self.state[0] / (self.state[1] * rsu.get_rsu_compute_speed())
            download_time = self._config.theta_rr * self.state[2]
        elif action_arr[0] <= (self._vehicle_list.get_vehicle_number() + 4):  # Vehicle
            vehicle = self._vehicle_list.get_vehicle_list()[action_arr[0] - 5]
            upload_time = self._config.theta_rv * self.state[0]
            wait_time = self.state[action_arr[0] + 5] / vehicle.get_vehicle_compute_speed()
            compute_time = self.state[0] / (self.state[1] * vehicle.get_vehicle_compute_speed())
            download_time = self._config.theta_rv * self.state[2]
        else:
            self.reward = -100
            return float(self.reward)
            # return -200
            
        total_time = upload_time + wait_time + compute_time + download_time



        # ---------------------------- ⚠️ بررسی ترتیب DAG
        max_parent_finish = 0
        for parent_idx in range(self._application.n_tasks):
            if self._application.dag[parent_idx][self._current_task_idx] == 1:
                finish = self._application.completion_times[parent_idx]
                if finish is None:
                    return -100  # اگر والد هنوز اجرا نشده → جریمه شدید
                max_parent_finish = max(max_parent_finish, finish)

        now = self._timeslot.get_now()
        actual_start_time = max(now, max_parent_finish)
        actual_finish_time = actual_start_time + total_time
        delay = actual_finish_time - now
        deadline = task.get_deadline()

        # ---------------------------- 🎯 طراحی reward
        if actual_finish_time > deadline:
            # reward = -delay  # جریمه به‌اندازه تأخیر
            reward =-100
        else:
            reward = 1.0 / (delay + 1e-6)  # پاداش بیشتر برای delay کمتر

        # self.last_delay = total_time
        if isinstance(total_time, np.ndarray):
            total_time = float(total_time.item())
        self.last_delay = total_time

        return float(reward)


    def get_future_matrix(self, time, new_matrix, new_cachelist):
        if time == 1:
            new_matrix = copy.deepcopy(self._cache_matrix)
            new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[0]._cache_list.get_cache_list())))
            new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[1]._cache_list.get_cache_list())))
            new_cachelist.append(list(copy.deepcopy(self._rsu_list.get_rsu_list()[2]._cache_list.get_cache_list())))

        for i in range(0, 3):
            if new_cachelist[i]:
                cache_list = new_cachelist[i]
                _new_cache_list = []
                for task in cache_list:
                    task_list = list(task)
                    task_list[2] -= 1
                    if task_list[2] > 0:
                        new_cachelist.append(tuple(task_list))
                    else:
                        new_matrix.update_cache_status_by_zero(0, task_list[1] - 1)
                        new_matrix.update_cache_status_by_zero(1, task_list[1] - 1)
                        new_matrix.update_cache_status_by_zero(2, task_list[1] - 1)
                new_cachelist[i] = tuple(_new_cache_list)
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

    def get_non_caching_hitrate_reward(self):
        task = self._application.functions[self._current_task_idx]
        # ------------------------------------اینو اضافه کردم
        non_caching_hitrate_reward = 0
        for k in range(0, 20):
            if task.get_kind() == k:
                hit = 1
            else:
                hit = 0
            non_caching_hitrate_reward += self.popularity[k] * hit
        return non_caching_hitrate_reward

    def step(self, action):
        import numpy as np

        now = float(self._timeslot.get_now())
        task = self._application.functions[self._current_task_idx]

        if self.pred is not None:
            self.predicted_flow = self.pred.get_flow(self._t_idx)
            self.bandwidth_scale = self.pred.get_bandwidth_scale(self._t_idx, beta=0.6)
        else:
            self.predicted_flow = 0.0
            self.bandwidth_scale = 1.0

        # مقدار واقعی در همین t_idx فعلی (در صورت وجود)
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
            print(
                f"⚠️ Task {self._current_task_idx} drop (deadline={tdict['deadline']:.3f}, finish={finish_time:.3f}, rho={rho:.2f}, node={mode}{'' if rsu_id is None else f'#{rsu_id}'})")
        else:
            self._application.mark_completed(self._current_task_idx, finish_time)
            self.current_episode_delays.append(delay)
            print(
                f"✅ Task {self._current_task_idx} done (finish={finish_time:.3f}, delay={delay:.3f}, rho={rho:.2f}, node={mode}{'' if rsu_id is None else f'#{rsu_id}'})")

        # 5) اگر RSU بود، تسک را به صف اضافه کن (برای تسک‌های بعدی)
        if mode == "rsu" and rho > 1e-8:
            remote_exec = tdict["s_exec_remote"]
            self.rsu_queues[rsu_id].append(
                (float(remote_exec), float(task.get_deadline()), int(self._current_task_idx)))
            self.rsu_queues[rsu_id].sort(key=lambda x: x[1])

        # --- PATCH: ردگیری اجرا ---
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
            "deadline": float(tdict["deadline"])
        })

        # اسنپ‌شات صف‌ها بعد از هر تصمیم (اختیاری)
        self.queue_snapshots.append(self._snapshot_rsu_queues())

        # 6) پاداش
        reward = - (self._config.w_delay * delay + self._config.w_drop * dropped)

        # 7) پیشروی زمان (یک اسلات) و آپدیت محیط
        self._timeslot.add_time()
        self._vehicle_list, self._rsu_list = self._update_road(action=None)

        # 8) انتخاب تسک آماده‌ی بعدی
        now2 = float(self._timeslot.get_now())
        if self._application.is_finished():
            done = True
        else:
            ready = self._application.get_ready_tasks(now2)
            if ready:
                self._current_task_idx = ready[0]
                done = False
            else:
                done = True
                print("⛔ هیچ تسکی آماده نیست. اپیزود تموم میشه.")

        # 9) obs جدید بسازیم (فعلاً مثل قبل + predicted_flow + extras)
        # در مرحله 2 state را دقیقاً منطبق با مقاله بازطراحی می‌کنیم
        next_obs = self._build_obs_with_extras()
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
            "deadline": float(task.get_deadline()),
            "finish_time": float(finish_time),
            "cur_hitrate": self.get_current_hitrate_reward(action=0),
            "all_hitrate": self.get_all_hitrate_reward(),
        }

        # 11) ثبت میانگین‌ها در پایان اپیزود
        if done:
            if self.current_episode_delays:
                avg_delay = float(sum(self.current_episode_delays) / len(self.current_episode_delays))
                self.delay_per_episode.append(avg_delay)
                print(f"📉 میانگین delay اپیزود: {avg_delay:.3f}")
            if self.total_tasks_in_episode > 0:
                ratio = self.dropped_tasks_in_episode / self.total_tasks_in_episode
                self.dropped_ratio_per_episode.append(ratio)
                print(f"📉 Dropped Task Ratio اپیزود: {ratio:.3f}")

            # --- خلاصه اپیزود روی ترمینال ---
            self._print_episode_exec_summary()

            # --- اول فایل‌ها را بنویس ---
            import json, os
            log_dir = getattr(self, "_log_dir", "./episode_logs")
            os.makedirs(log_dir, exist_ok=True)
            with open(os.path.join(log_dir, f"queues_ep{len(self.delay_per_episode)}.jsonl"), "w",
                      encoding="utf-8") as f:
                for snap in self.queue_snapshots:
                    f.write(json.dumps(snap, ensure_ascii=False) + "\n")

            with open(os.path.join(log_dir, f"exec_ep{len(self.delay_per_episode)}.json"), "w", encoding="utf-8") as f:
                json.dump(self.exec_trace, f, ensure_ascii=False, indent=2)

            # --- بعد پاکسازی برای اپیزود بعد ---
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
                ep_id = len(self.delay_per_episode)

                # CSV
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
                print(f"[OK] saved pred series CSV: {csv_path}")

                # Plot
                import numpy as np
                plt.figure(figsize=(10, 4))

                # محور اول: flow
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

                # محور دوم: scale
                ax2 = plt.gca().twinx()
                ax2.plot(xs, self.scale_trace, alpha=0.7, label="bandwidth scale")
                ax2.set_ylabel("scale")

                # یک legend ترکیبی
                lines_1, labels_1 = plt.gca().get_legend_handles_labels()
                lines_2, labels_2 = ax2.get_legend_handles_labels()
                plt.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")

                plt.tight_layout()
                png_path = os.path.join(log_dir, f"pred_series_ep{ep_id}.png")
                plt.savefig(png_path)
                print(f"[OK] saved pred plot: {png_path}")

                # # اگر خواستی برای اپیزود آخر نمایش هم بده (پنجره پاپ‌آپ):
                # try:
                #     # اگر دوست داری فقط اپیزود آخر را نشان بده، شرطی مثل زیر بگذار:
                #     if ep_id == getattr(self, "_last_episode_id", ep_id):
                #        plt.show()
                # except Exception:
                #     pass
                plt.close()

                # # کنار خروجی‌های PPO، یک CSV و یک PNG از سری پیش‌بینی و اسکیل پهنای‌باند هر اپیزود داری
                # plt.figure(figsize=(9, 3))
                # plt.plot(self.flow_trace, label="predicted flow (veh/5min)")
                # plt.twinx()
                # plt.plot(self.scale_trace, linestyle="--", label="bandwidth scale")
                # plt.title(f"Episode {ep_id} - flow & scale")
                # plt.tight_layout()
                # plt.savefig(os.path.join(log_dir, f"pred_series_ep{ep_id}.png"))
                # plt.close()
                # print(f"[OK] saved pred plot: {os.path.join(log_dir, f'pred_series_ep{ep_id}.png')}")
            except Exception as e:
                print(f"[WARN] could not save pred plot: {e}")


        # حرکت زمان پیش‌بینی در هر گام
        self._t_idx += 1
        if self.pred is not None:
            try:
                pf = float(self.pred.get_flow(self._t_idx))
                sc = float(self.pred.get_bandwidth_scale(self._t_idx, beta=0.6))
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

    def _build_obs_with_extras(self):
        # همانی که در reset ساخته‌ای را دوباره می‌سازیم (تا مرحله 2 که state مقاله را دقیق پیاده کنیم)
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

        Vehicle = self._vehicle_list.get_vehicle_list()[0]
        vehicle_speed = Vehicle.get_speed()
        vehicle_position = Vehicle.get_position()
        min_distance = min(abs(vehicle_position - rsu.get_position()) for rsu in self._rsu_list.get_rsu_list())
        obs_p_extra = [vehicle_speed, min_distance, task.get_deadline()]


        return obs_1 + obs_2 + obs_3 + obs_4 + obs_5 + obs_6 + obs_7 + obs_8 + obs_p_extra

    def render(self, mode="human") -> Optional[Union[RenderFrame, List[RenderFrame]]]:
        pass

    def close(self):
        pass
