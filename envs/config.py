# E:\PPO-new\envs\config.py
import dataclasses
import numpy as np


@dataclasses.dataclass
class VehicularEnvConfig:
    """参数"""
    """时隙相关"""
    time_slot_start: int = 0
    time_slot_end: int = 199

    """任务相关"""
    min_function_kind: int = 1
    max_function_kind: int = 20

    # average_input_datasize: float = 5 * 10  # 5MB
    average_input_datasize: float = 2 * 10  # 5MB
    average_output_datasize: float = 0.5 * 10  # 0.5MB
    # average_deadline: int = 20
    # ددلاین (اگر time_slot_dt=0.1s بگیرید، 6..16 اسلات ≈ 0.6..1.6s)
    average_deadline: int = 12  # و توضیح واحد/نگاشت را در کد روشن کنید
    start_deadline = 12

    start_input_size: float = 5 * 10  # 5MB
    start_difficulty: float = 0.99
    start_output_size: float = 0.5 * 10  # 0.5MB
    start_kind = 1
    # start_deadline = 20

    future_weight = 0.9

    """任务队列相关"""
    min_rsu_task_number: int = 6
    max_rsu_task_number: int = 8
    min_vehicle_task_number: int = 1
    max_vehicle_task_number: int = 2
    # min_task_data_size: float = 5 * 10  # 5 MB
    # max_task_data_size: float = 10 * 10  # 10 MB
    min_task_data_size: float = 2 * 10  # 5 MB
    max_task_data_size: float = 6 * 10  # 10 MB
    threshold_datasize: float = 1000  # 限制参数

    """车辆队列相关"""
    road_range: int = 500
    min_vehicle_speed: int = 25
    max_vehicle_speed: int = 50

    min_vehicle_compute_speed: float = 3 * 10  # 3M/s
    max_vehicle_compute_speed: float = 6 * 10  # 6M/s

    start_vehicle_number = 10
    vehicle_number = np.random.randint(10, 21, 5001)
    vehicle_seed = 1

    """RSU队列相关"""
    rsu_number = 5
    min_rsu_compute_speed: float = 5 * 10  # 5M/s
    max_rsu_compute_speed: float = 10 * 10  # 10M/s
    # cache_capacity: int = 0.5 * 10 * 8  # 4MB
    cache_capacity: int = 4  # 4MB

    # """传输相关"""
    # theta_rr = 1 / 75  # 7.5M/s
    # theta_rv = 1 / 50  # 5M/s
    # theta_vc = 1 / 2.5  # 0.25M/s
    # theta_rc = 1 / 5  # 0.5M/s

    """环境相关"""
    high = np.array([np.finfo(np.float32).max for _ in range(191)])
    low = np.array([0 for _ in range(191)])
    action0_size = 104
    action1_size = 3
    action_size = action0_size * action1_size + 1

    # --------------------------------------------تغییرات شبکه

    # --- فیزیک/لینک ---
    # bandwidth_hz: float = 10e6       # 10 MHz
    bandwidth_hz: float = 2e6  # 10 MHz
    # tx_power_w: float = 0.5          # 0.5 W
    tx_power_w: float = 1.3  # 0.5 W
    # noise_power_w: float = 1e-9      # نویز موثر
    noise_power_w: float = 1e-14  # نویز موثر
    carrier_freq_hz: float = 5.9e9   # 5.9 GHz
    # pathloss_exp: float = 3.0        # نمای افت مسیر
    pathloss_exp: float = 2.0  # نمای افت مسیر

    # --- نگاشت محاسبه ---
    MB_to_bits: float = 8e6          # 1 MB = 8e6 bits
    # cycle_per_MB: float = 5e9        # سایکل/MB (قابل تنظیم با مقاله)
    # f_local_cps: float = 1.2e9       # توان محاسباتی نود محلی (cycles/s)
    # f_cloud_cps: float = 50e9        # کلود
    download_rate_edge_bps: float = 20e6  # نرخ دانلود از RSU

    # --- ریوارد ---
    w_delay: float = 1.0
    w_drop: float = 50.0
    penalty_illegal: float = 100.0


    # --- Cloud link & compute (sane defaults) ---
    cloud_uplink_bandwidth_hz: float = 20e6   # 20 MHz برای V2N (سلولار)
    cloud_downlink_bps: float = 150e6         # 150 Mbps؛ بک‌هاول/اینترنت گلوگاه نیست
    cloud_min_uplink_bps: float = 10e6        # کف سرعت برای uplink (جلوی اسپایک‌ها را می‌گیرد)
    cloud_pathloss_exp: float = 2.2           # افت مسیر ملایم‌تر نسبت به V2I
    cloud_compute_MBps: float = 500.0         # سرعت محاسبات کلود (MB/s) برای سادگی

    time_slot_dt: float = 0.1




