import datetime
import math
import os
import sys
from pathlib import Path
from tools.eval.predictor import CSVPlaybackPredictor
import warnings
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


curr_path = os.path.dirname(os.path.abspath(__file__))  # مسیر فایل فعلی
root_path = os.path.abspath(os.path.join(curr_path, "../../.."))  # مسیر ریشه پروژه
sys.path.insert(0, root_path)  # افزودن به ابتدای sys.path

# -----------------------------------------
from methods.PPO_Discrete import *
from envs import environment
from run_this.analysis_tools import generate_all_plots


def evaluate_policy(args, env, agent, state_norm):
    times = 3
    evaluate_reward = 0
    evaluate_cur_hitrate = 0
    evaluate_all_hitrate = 0
    evaluate_time = 0
    evaluate_none_cache = 0
    evaluate_rsu_offloading_count = 0
    evaluate_vehicle_count = 0
    evaluate_cloud_count = 0
    evaluate_cache_count = 0
    for _ in range(times):
        s = env.reset()
        if args.use_state_norm:  # During the evaluating,update=False
            s = state_norm(s, update=False)
        done = False
        episode_reward = 0
        episode_cur_hitrate = 0
        episode_all_hitrate = 0
        episode_time = 0
        episode_none_cache = 0
        episode_rsu_offloading_count = 0
        episode_vehicle_count = 0
        episode_cloud_count = 0
        episode_cache_count = 0
        i = 0
        while not done:
            i += 1
            vehicle_number = env._get_vehicle_number()
            rsu_number = env._get_rsu_number()
            a = agent.evaluate(s)  # We use the deterministic policy during the evaluating
            # if a != 0:
            #     episode_cache_count += 1
            #     action = [(a - 1) // 3 + 1, (a - 1) % 3 + 1]  # 找出具体的计算节点和缓存节点
            #     if action[0] == 1:
            #         episode_cloud_count += 1
            #     elif action[0] <= rsu_number:
            #         episode_rsu_offloading_count += 1
            #     elif action[0] <= (rsu_number + vehicle_number):
            #         episode_vehicle_count += 1
            mode, rsu_id, rho = env._map_scalar_to_triplet(int(a))
            if mode == "cloud":
                episode_cloud_count += 1
            elif mode == "rsu":
                episode_rsu_offloading_count += 1
            # s_, r, done, cur_hitrate, non_caching_hitrate, all_hitrate, time = env.step(a)
            # s_, r, done, cur_hitrate, non_caching_hitrate, all_hitrate, reward_val, delay_val = env.step(a)
            # s_, r, done, cur_hitrate, non_caching_hitrate, all_hitrate, delay_val = env.step(a)

            s_, r, done, info = env.step(a)

            if args.use_state_norm:
                s_ = state_norm(s_, update=False)
            episode_reward += r
            # episode_cur_hitrate += cur_hitrate
            episode_cur_hitrate += info.get("cur_hitrate", 0.0)
            # episode_all_hitrate += all_hitrate
            episode_all_hitrate += info.get("all_hitrate", 0.0)
            # episode_time += time
            # episode_time += delay_val
            episode_time += info.get("delay", 0.0)
            # episode_none_cache += non_caching_hitrate
            episode_none_cache += info.get("episode_none_cache", 0.0)

            s = s_
        evaluate_reward += episode_reward
        evaluate_cur_hitrate += episode_cur_hitrate
        evaluate_all_hitrate += episode_all_hitrate
        evaluate_time += episode_time
        evaluate_none_cache += episode_none_cache
        evaluate_rsu_offloading_count += episode_rsu_offloading_count
        evaluate_vehicle_count += episode_vehicle_count
        evaluate_cloud_count += episode_cloud_count
        evaluate_cache_count += episode_cache_count

    return evaluate_reward / times, evaluate_cur_hitrate / times, (
                evaluate_all_hitrate / times) / 100, evaluate_time / times, (
                       evaluate_none_cache / times) / 100, evaluate_rsu_offloading_count / times, evaluate_vehicle_count / times, evaluate_cloud_count / times, evaluate_cache_count / times


def train(args):
    os.makedirs(args.result_path, exist_ok=True)
    log_dir = os.path.join(args.result_path, "episode_logs")
    os.makedirs(log_dir, exist_ok=True)
    episode_log_path = os.path.join(log_dir, "train_logs.jsonl")
    env = environment.RoadState()
    env._log_dir = log_dir  # تا فایل‌های exec/queue اپیزودها هم بره داخل همین پوشه


    start_time = datetime.datetime.now()
    print('Start training!')
    print(f'Env: {args.env_name}, Algo: {args.algo_name}, Device: {args.device}')
    print("🔍 length of env.state:", len(env.state))
    env_evaluate = environment.RoadState()  # When evaluating the policy, we need to rebuild an environment

    state = env.reset()
    args.state_dim = len(state)

    args.action_dim = env.action_space.n  # الان M+2 است

    args.max_episode_steps = 500  # Maximum number of steps per episode

    print(f"n states: {args.state_dim}, n actions: {args.action_dim}")

    evaluate_num = 0  # Record the number of evaluations
    evaluate_rewards = []  # Record the rewards during the evaluating
    total_steps = 0  # Record the total steps during the training

    replay_buffer = ReplayBuffer(args)
    agent = PPO_discrete(args)

    state_norm = Normalization(shape=args.state_dim)  # Trick 2:state normalization
    if args.use_reward_norm:  # Trick 3:reward normalization
        reward_norm = Normalization(shape=1)
    elif args.use_reward_scaling:  # Trick 4:reward scaling
        reward_scaling = RewardScaling(shape=1, gamma=args.gamma)

    if args.use_state_norm:
        state = state_norm(state)
    # --------------

    episode = 0
    rewards = []
    ma_rewards = []
    hit_rate = []
    ma_hit_rate = []
    all_hit_rate = []
    ma_all_hit_rate = []
    time_ = []
    ma_time_ = []
    none_cache_ = []
    rsu_offloading_rate = []
    cloud_offloading_rate = []
    vehicle_offloading_rate = []
    while total_steps < args.max_train_steps:
        episode += 1
        s = env.reset()
        if args.use_state_norm:
            s = state_norm(s)
        if args.use_reward_scaling:
            reward_scaling.reset()
        episode_steps = 0
        done = False
        while not done:
            episode_steps += 1
            a, a_logprob = agent.choose_action(s)  # Action and the corresponding log probability


            s_, r, done, info = env.step(a)

            import json, time as _t
            log_rec = {
                "ts": _t.time(),
                "step": int(total_steps),
                "episode": int(episode),
                "action_raw": int(a),
                "rho": float(info.get("rho", 0.0)),  # --- PATCH ---
                "node": info.get("node"),
                "rsu_id": info.get("rsu_id"),
                "delay": float(info.get("delay", 0.0)),
                "dropped": int(info.get("dropped", 0)),
                "time_components": info.get("time_components", {}),
                "deadline": info.get("deadline"),
                "finish_time": info.get("finish_time"),
                "reward": float(r)
            }
            with open(episode_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_rec, ensure_ascii=False) + "\n")


            delay_val = info.get("delay", 0.0)
            cur_hitrate = info.get("cur_hitrate", 0.0)
            all_hitrate = info.get("all_hitrate", 0.0)
            non_caching_hitrate = info.get("non_caching_hitrate", 0.0)

            def flatten_state(s):
                flat = []
                for elem in s:
                    if isinstance(elem, (list, tuple, np.ndarray)):
                        flat.extend(np.array(elem).flatten().tolist())
                    else:
                        flat.append(float(elem))
                return np.array(flat, dtype=np.float32)

            # استفاده:
            s_ = flatten_state(s_)

            if args.use_state_norm:
                s_ = state_norm(s_)
            if args.use_reward_norm:
                r = reward_norm(r)
            elif args.use_reward_scaling:
                r = reward_scaling(r)

            # When dead or win or reaching the max_episode_steps, done will be Ture, we need to distinguish them;
            # dw means dead or win,there is no next state s';
            # but when reaching the max_episode_steps,there is a next state s' actually.
            if done and episode_steps != args.max_episode_steps:
                dw = True
            else:
                dw = False

            # print(f"🚨 shape of s_: {np.array(s_).shape}, type: {type(s_)}")
            replay_buffer.store(s, a, a_logprob, r, s_, dw, done)

            s = s_
            total_steps += 1

            # When the number of transitions in buffer reaches batch_size,then update
            if replay_buffer.count == args.batch_size:
                agent.update(replay_buffer, total_steps)
                replay_buffer.count = 0

            # Evaluate the policy every 'evaluate_freq' steps
            # if total_steps % args.evaluate_freq == 0:
            if total_steps % args.evaluate_freq == 0:
                evaluate_num += 1
                evaluate_reward, evaluate_cur_hitrate, evaluate_all_hitrate, evaluate_time, evaluate_none_cache, evaluate_rsu_offloading_count, evaluate_vehicle_offloading_count, evaluate_cloud_offloading_count, evaluate_cache_count = evaluate_policy(
                    args, env_evaluate, agent, state_norm)
               
                evaluate_rewards.append(evaluate_reward)
                rewards.append(evaluate_reward)
                hit_rate.append(evaluate_cur_hitrate)
                all_hit_rate.append(evaluate_all_hitrate)
                time_.append(evaluate_time)
                none_cache_.append(evaluate_none_cache)
                rsu_offloading_rate.append(evaluate_rsu_offloading_count)
                vehicle_offloading_rate.append(evaluate_vehicle_offloading_count)
                cloud_offloading_rate.append(evaluate_cloud_offloading_count)
                if ma_rewards:
                    ma_rewards.append(0.9 * ma_rewards[-1] + 0.1 * evaluate_reward)
                else:
                    ma_rewards.append(evaluate_reward)
                if ma_hit_rate:
                    ma_hit_rate.append(0.9 * ma_hit_rate[-1] + 0.1 * evaluate_cur_hitrate)
                else:
                    ma_hit_rate.append(evaluate_cur_hitrate)
                if ma_time_:
                    ma_time_.append(0.9 * ma_time_[-1] + 0.1 * evaluate_time)
                else:
                    ma_time_.append(evaluate_time)
                if ma_all_hit_rate:
                    ma_all_hit_rate.append(0.9 * ma_all_hit_rate[-1] + 0.1 * evaluate_all_hitrate)
                else:
                    ma_all_hit_rate.append(evaluate_all_hitrate)

                # print(f'Episode: {episode}/{int(args.max_train_steps / args.evaluate_freq)}, Reward: {evaluate_reward:.2f}, '
                #     f'Hit Rate: {evaluate_cur_hitrate:.2f}, All Hit Rate: {evaluate_all_hitrate:.2f}.')
                
                log_line = f'[Step: {total_steps}] Episode: {episode}/{int(args.max_train_steps / args.evaluate_freq)}, ' \
                           f'Reward: {evaluate_reward:.2f}, Hit Rate: {evaluate_cur_hitrate:.2f}, All Hit Rate: {evaluate_all_hitrate:.2f}\n'
                           
                print(log_line)

                # with open("../../outputi/eval_logs.txt", "w") as f:
                #     f.write(log_line)


    try:
        dag_mat = env._application.dag
        plots_out = os.path.join(args.result_path, "plots")
        generate_all_plots(episode_log_path, plots_out, dag_matrix=dag_mat)
    except Exception as e:
        print("[WARN] plotting failed:", e)


    end_time = datetime.datetime.now()
    print("start time: " + str(start_time))
    print("end time: " + str(end_time))
    os.makedirs(args.result_path, exist_ok=True)



    return rewards, ma_hit_rate, time_, ma_all_hit_rate, env






def run_ppo():
    curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    class Args:
        algo_name = "PPO_Discrete"
        env_name = "RoadState"
        max_train_steps = 10000
        evaluate_freq = 500
        save_freq = 1000
        batch_size = 1024
        mini_batch_size = 64
        hidden_width = 128
        lr_a = 1e-4
        lr_c = 1e-4
        gamma = 0.95
        lamda = 0.95
        epsilon = 0.2
        K_epochs = 10
        use_adv_norm = True
        use_state_norm = False
        use_reward_norm = False
        use_reward_scaling = False
        entropy_coef = 0.01
        use_lr_decay = True
        use_grad_clip = True
        use_orthogonal_init = True
        set_adam_eps = True
        use_tanh = True
        result_path = os.path.join(curr_path, "outputs", "RoadState", curr_time, "results/")
        model_path = os.path.join(curr_path, "outputs", "RoadState", curr_time, "models/")
        save_fig = True

    args = Args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rewards, ma_hit_rate, time_, ma_all_hit_rate, env = train(args)

    # ✅ محاسبه و نمایش میانگین delay نهایی پس از آموزش کامل
    if env.delay_per_episode:
        final_delay = np.mean(env.delay_per_episode)
        print(f"\n🔚 میانگین نهایی delay کل اپیزودها: {final_delay:.2f}")
        with open(os.path.join(args.result_path, "final_delay.txt"), "w") as f:
            f.write(f"Mean Delay Across All Episodes: {final_delay:.2f}\n")
        print("مقدار لیست delay_per_episode:", env.delay_per_episode)

    valid_delays = [d for d in env.delay_per_episode if not math.isnan(d) and not math.isinf(d)]
    if valid_delays:
        final_delay = sum(valid_delays) / len(valid_delays)
        print(f"\n🔚 میانگین نهایی delay کل اپیزودها: {final_delay:.2f}")
    else:
        print("\n⚠️ هیچ delay معتبری ثبت نشده.")

    import matplotlib.pyplot as plt
    delays = env.delay_per_episode

    plt.figure(figsize=(10, 5))
    plt.plot(delays, label='Average Delay')
    plt.xlabel('Episode')
    plt.ylabel('Delay')
    plt.title('Average Delay per Episode')
    plt.grid(True)
    plt.legend()
    plt.savefig('average_delay_per_episode.png')
    plt.show()

    mean_delay = np.mean(env.delay_per_episode)
    print(f"🎯 میانگین delay کل اپیزودها: {mean_delay:.2f}")

    if env.dropped_ratio_per_episode:
        final_dropped_ratio = np.mean(env.dropped_ratio_per_episode)
        print(f"📉 میانگین نهایی Dropped Task Ratio: {final_dropped_ratio:.2f}")
    else:
        print("⚠️ لیست dropped_ratio_per_episode خالیه، محاسبه‌ای ممکن نیست.")

    plt.figure(figsize=(10, 5))
    plt.plot(env.dropped_ratio_per_episode, label='Dropped Task Ratio per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Dropped Task Ratio')
    plt.title('Dropped Task Ratio over Episodes')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('dropped_ratio_plot.png')  # ذخیره‌ی نمودار
    plt.show()



#     ----------------------------------

# -----------------------
    import networkx as nx
    import matplotlib.pyplot as plt

    def draw_dag(adj_matrix):
        G = nx.DiGraph()
        n = len(adj_matrix)
        for i in range(n):
            for j in range(n):
                if adj_matrix[i][j] == 1:
                    G.add_edge(i, j)
        pos = nx.spring_layout(G)
        nx.draw(G, pos, with_labels=True, node_color='skyblue', edge_color='gray', arrows=True)
        plt.title("Task Dependency DAG")
        plt.show()

    def topological_order(adj):
        import networkx as nx
        n = len(adj)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in range(n):
                if adj[i][j] == 1:
                    G.add_edge(i, j)
        return list(nx.topological_sort(G))



    draw_dag(env._application.dag)

    order = topological_order(env._application.dag)
    print("Topological order:", order)

    deps = []
    dag = env._application.dag
    for i in range(len(dag)):
        for j in range(len(dag)):
            if dag[i][j] == 1:
                deps.append(f"{i} -> {j}")
    print("Dependencies:", ", ".join(deps) if deps else "No edges")



    # --------------------------------
    # نمونه اجرا بعد از آموزش RL یا مستقل از آن
    from envs.environment import RoadState
    from run_this.baseline_binary import run_baseline
    from run_this.analysis_tools import generate_all_plots

    env = RoadState()
    baseline_log = run_baseline(env, episodes=50, log_path="./baseline_logs/baseline.jsonl")
    generate_all_plots(baseline_log, out_dir="./baseline_logs/plots", dag_matrix=env._application.dag)

    return rewards, ma_hit_rate, time_, ma_all_hit_rate, args
