import json
import os
import matplotlib.pyplot as plt


def load_metric_series(path, metric_name):
    """
    یک متریک را از فایل JSONL می‌خواند و برمی‌گرداند:
    episodes: لیست شماره اپیزودها
    values:   لیست مقدار متریک در هر اپیزود
    """
    episodes = []
    values = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            episodes.append(rec["episode"])
            values.append(rec[metric_name])
    return episodes, values


def plot_metric_for_algos(metric_name, ylabel, outfile):
    """
    یک نمودار می‌کشد که روی آن چند روش مختلف (local, random, full_offload) با هم هستند.
    محور x = شماره اپیزود
    محور y = متریک موردنظر (مثلاً mean_delay)
    """
    metrics_dir = "./metrics"
    algos = {
        "local_only":   os.path.join(metrics_dir, "local_only.jsonl"),
        "random":       os.path.join(metrics_dir, "random.jsonl"),
        "full_offload": os.path.join(metrics_dir, "full_offload.jsonl"),
    }

    plt.figure(figsize=(7, 5))

    for algo_name, path in algos.items():
        if not os.path.exists(path):
            print(f"[WARN] file not found for {algo_name}: {path}")
            continue

        episodes, values = load_metric_series(path, metric_name)
        # برای زیبایی sort کنیم براساس شماره اپیزود
        ep_vals = sorted(zip(episodes, values), key=lambda x: x[0])
        episodes_sorted = [e for e, v in ep_vals]
        values_sorted = [v for e, v in ep_vals]

        plt.plot(episodes_sorted, values_sorted, marker="o", label=algo_name)

    plt.xlabel("Episode")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    print(f"[INFO] saved figure: {outfile}")
    plt.close()



def main():
    os.makedirs("./figures", exist_ok=True)

    # ۱) نمودار تاخیر میانگین بر حسب اپیزود
    plot_metric_for_algos(
        metric_name="mean_delay",
        ylabel="Mean delay per episode (s)",
        outfile="./figures/mean_delay_vs_episode_baselines.png",
    )

    # ۲) نمودار نسبت دراپ بر حسب اپیزود
    plot_metric_for_algos(
        metric_name="drop_ratio",
        ylabel="Drop ratio per episode",
        outfile="./figures/drop_ratio_vs_episode_baselines.png",
    )

    # ۳) reward
    plot_metric_for_algos(
        metric_name="mean_reward",
        ylabel="Mean reward per episode",
        outfile="./figures/mean_reward_vs_episode_baselines.png",
    )

    # ۴) سهم offloading ها
    plot_metric_for_algos(
        metric_name="share_full_offload",
        ylabel="Share of full offloading (rho≈1 on rsu/cloud)",
        outfile="./figures/share_full_offload_vs_episode.png",
    )

    plot_metric_for_algos(
        metric_name="share_partial",
        ylabel="Share of partial offloading (0<rho<1)",
        outfile="./figures/share_partial_vs_episode.png",
    )

    plot_metric_for_algos(
        metric_name="share_local",
        ylabel="Share local",
        outfile="./figures/share_local_vs_episode.png",
    )

    plot_metric_for_algos(
        metric_name="share_rsu",
        ylabel="Share RSU",
        outfile="./figures/share_rsu_vs_episode.png",
    )

    plot_metric_for_algos(
        metric_name="share_cloud",
        ylabel="Share cloud",
        outfile="./figures/share_cloud_vs_episode.png",
    )

    # ۵) breakdown زمان‌ها
    plot_metric_for_algos(
        metric_name="mean_s_upload",
        ylabel="Mean upload time (s)",
        outfile="./figures/mean_s_upload_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="mean_s_queue",
        ylabel="Mean queue time (s)",
        outfile="./figures/mean_s_queue_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="mean_s_exec_remote",
        ylabel="Mean remote exec time (s)",
        outfile="./figures/mean_s_exec_remote_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="mean_s_down",
        ylabel="Mean download time (s)",
        outfile="./figures/mean_s_down_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="mean_s_local",
        ylabel="Mean local exec time (s)",
        outfile="./figures/mean_s_local_vs_episode.png",
    )

    # ۶) deadline margin
    plot_metric_for_algos(
        metric_name="mean_slack",
        ylabel="Mean slack (deadline - finish) (s)",
        outfile="./figures/mean_slack_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="frac_negative_slack",
        ylabel="Fraction negative slack",
        outfile="./figures/frac_negative_slack_vs_episode.png",
    )

    # ۷) ترافیک/اسکیل
    plot_metric_for_algos(
        metric_name="mean_bandwidth_scale",
        ylabel="Mean bandwidth scale",
        outfile="./figures/mean_bandwidth_scale_vs_episode.png",
    )
    plot_metric_for_algos(
        metric_name="mean_predicted_flow",
        ylabel="Mean predicted flow",
        outfile="./figures/mean_predicted_flow_vs_episode.png",
    )



if __name__ == "__main__":
    main()
