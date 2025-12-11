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
    یک نمودار می‌کشد که روی آن چند روش مختلف (local, random, full_best) با هم هستند.
    محور x = شماره اپیزود
    محور y = متریک موردنظر (مثلاً mean_delay)
    """
    metrics_dir = "./metrics"
    algos = {
        "local_only": os.path.join(metrics_dir, "local_only.jsonl"),
        "random": os.path.join(metrics_dir, "random.jsonl"),
        "full_best": os.path.join(metrics_dir, "full_best.jsonl"),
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
    # اگر خواستی موقع اجرا خود نمودار هم باز شود، این خط را از کامنت خارج کن:
    # plt.show()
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


if __name__ == "__main__":
    main()
