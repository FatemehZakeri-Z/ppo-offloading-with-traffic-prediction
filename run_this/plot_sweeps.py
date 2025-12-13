# E:\PPO-new\run_this\plot_sweeps.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt

SUMMARY = "./metrics_sweeps/sweep_deadline_summary.jsonl"
SUMMARY_DEADLINE = "./metrics_sweeps/sweep_deadline_summary.jsonl"
SUMMARY_LOAD     = "./metrics_sweeps/sweep_load_summary.jsonl"
SUMMARY_BETA     = "./metrics_sweeps/sweep_beta_summary.jsonl"
OUTDIR = "./figures_sweeps"


def load_summary(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def plot_metric_vs_deadline(rows, metric, ylabel, outfile):
    algos = sorted(set(r["algo"] for r in rows))
    plt.figure(figsize=(7, 5))

    for algo in algos:
        sub = [r for r in rows if r["algo"] == algo]
        sub = sorted(sub, key=lambda x: x["deadline_scale"])
        xs = [r["deadline_scale"] for r in sub]
        ys = [r.get(metric, float("nan")) for r in sub]
        plt.plot(xs, ys, marker="o", label=algo)

    plt.xlabel("deadline_scale (smaller = harder deadlines)")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()
    print("[OK] saved:", outfile)

def plot_metric_vs_x(rows, xkey, metric, xlabel, ylabel, outfile):
    algos = sorted(set(r["algo"] for r in rows))
    plt.figure(figsize=(7,5))
    for algo in algos:
        sub = [r for r in rows if r["algo"] == algo]
        sub = sorted(sub, key=lambda x: x[xkey])
        xs = [r[xkey] for r in sub]
        ys = [r.get(metric, float("nan")) for r in sub]
        plt.plot(xs, ys, marker="o", label=algo)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()
    print("[OK] saved:", outfile)

def plot_pareto_delay_drop(rows, outfile, title="Pareto: Delay vs Drop"):
    algos = sorted(set(r["algo"] for r in rows))
    plt.figure(figsize=(7,5))
    for algo in algos:
        sub = [r for r in rows if r["algo"] == algo]
        xs = [r.get("mean_delay", float("nan")) for r in sub]
        ys = [r.get("drop_ratio", float("nan")) for r in sub]
        plt.scatter(xs, ys, label=algo)
    plt.xlabel("Mean delay (s)")
    plt.ylabel("Drop ratio")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()

def plot_reward_vs_drop(rows, outfile, title="Reward vs Drop"):
    algos = sorted(set(r["algo"] for r in rows))
    plt.figure(figsize=(7,5))
    for algo in algos:
        sub = [r for r in rows if r["algo"] == algo]
        xs = [r.get("drop_ratio", float("nan")) for r in sub]
        ys = [r.get("mean_reward", float("nan")) for r in sub]
        plt.scatter(xs, ys, label=algo)
    plt.xlabel("Drop ratio")
    plt.ylabel("Mean reward")
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()

def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows

def plot_sweep(path, xkey, title, xlabel, outfile, ylabel="Total delay (s)"):
    rows = read_jsonl(path)
    algos = sorted(set(r["algo"] for r in rows))
    xs = sorted(set(r[xkey] for r in rows))

    plt.figure(figsize=(7,5))
    for algo in algos:
        ys = []
        for x in xs:
            vals = [r["mean_delay"] for r in rows if r["algo"] == algo and r[xkey] == x]
            ys.append(float(np.mean(vals)) if vals else np.nan)
        plt.plot(xs, ys, marker="o", label=algo)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300)
    plt.close()
    print("[OK] saved:", outfile)





def main():
    os.makedirs(OUTDIR, exist_ok=True)
    # rows = load_summary(SUMMARY)

    os.makedirs(OUTDIR, exist_ok=True)

    rows_deadline = load_summary(SUMMARY_DEADLINE)
    rows_load = load_summary(SUMMARY_LOAD)
    rows_beta = load_summary(SUMMARY_BETA)

    # اگر خواستی، این فیلترها هم باشن (optional)
    rows_deadline = [r for r in rows_deadline if r.get("sweep") == "deadline_scale"]
    rows_load = [r for r in rows_load if r.get("sweep") == "load_scale"]
    rows_beta = [r for r in rows_beta if r.get("sweep") == "congestion_beta"]

    # sanity: فقط sweep deadline
    # rows = [r for r in rows if r.get("sweep") == "deadline_scale"]

    # plot_metric_vs_deadline(
    #     rows, "mean_delay", "Mean delay (s) [avg over episodes]",
    #     os.path.join(OUTDIR, "mean_delay_vs_deadline_scale.png")
    # )
    # plot_metric_vs_deadline(
    #     rows, "drop_ratio", "Drop ratio [avg over episodes]",
    #     os.path.join(OUTDIR, "drop_ratio_vs_deadline_scale.png")
    # )
    # plot_metric_vs_deadline(
    #     rows, "frac_negative_slack", "Fraction negative slack [avg over episodes]",
    #     os.path.join(OUTDIR, "frac_negative_slack_vs_deadline_scale.png")
    # )
    # plot_metric_vs_deadline(
    #     rows, "mean_slack", "Mean slack (deadline - finish) (s) [avg over episodes]",
    #     os.path.join(OUTDIR, "mean_slack_vs_deadline_scale.png")
    # )

    # ---------- Deadline sweep ----------
    plot_metric_vs_deadline(rows_deadline, "mean_delay",
                            "Mean delay (s) [avg over episodes]",
                            os.path.join(OUTDIR, "mean_delay_vs_deadline_scale.png"))

    plot_metric_vs_deadline(rows_deadline, "drop_ratio",
                            "Drop ratio [avg over episodes]",
                            os.path.join(OUTDIR, "drop_ratio_vs_deadline_scale.png"))

    plot_metric_vs_deadline(rows_deadline, "frac_negative_slack",
                            "Fraction negative slack [avg over episodes]",
                            os.path.join(OUTDIR, "frac_negative_slack_vs_deadline_scale.png"))

    plot_metric_vs_deadline(rows_deadline, "mean_slack",
                            "Mean slack (deadline - finish) (s) [avg over episodes]",
                            os.path.join(OUTDIR, "mean_slack_vs_deadline_scale.png"))

    # ---------- Load sweep ----------
    plot_metric_vs_x(rows_load, "load_scale", "drop_ratio",
                     "load_scale (higher = heavier load)",
                     "Drop ratio",
                     os.path.join(OUTDIR, "drop_ratio_vs_load.png"))

    plot_metric_vs_x(rows_load, "load_scale", "mean_delay",
                     "load_scale", "Mean delay (s)",
                     os.path.join(OUTDIR, "mean_delay_vs_load.png"))

    plot_metric_vs_x(rows_load, "load_scale", "share_full_offload",
                     "load_scale", "Share full offloading",
                     os.path.join(OUTDIR, "share_full_offload_vs_load.png"))

    plot_metric_vs_x(rows_load, "load_scale", "share_rsu",
                     "load_scale", "Share RSU",
                     os.path.join(OUTDIR, "share_rsu_vs_load.png"))

    plot_metric_vs_x(rows_load, "load_scale", "share_cloud",
                     "load_scale", "Share Cloud",
                     os.path.join(OUTDIR, "share_cloud_vs_load.png"))

    plot_metric_vs_x(rows_load, "load_scale", "share_local",
                     "load_scale", "Share Local",
                     os.path.join(OUTDIR, "share_local_vs_load.png"))

    plot_pareto_delay_drop(rows_load,
                           os.path.join(OUTDIR, "pareto_delay_drop_load.png"),
                           title="Pareto (varying load)")
    # ---------- Beta sweep ----------
    plot_metric_vs_x(rows_beta, "congestion_beta", "mean_delay",
        "congestion_beta", "Mean delay (s)",
        os.path.join(OUTDIR, "mean_delay_vs_beta.png"))

    plot_metric_vs_x(rows_beta, "congestion_beta", "drop_ratio",
        "congestion_beta", "Drop ratio",
        os.path.join(OUTDIR, "drop_ratio_vs_beta.png"))
    plot_reward_vs_drop(rows_load,
                        os.path.join(OUTDIR, "reward_vs_drop_load.png"),
                        title="Reward vs Drop (varying load)")
    # Fig.6
    plot_sweep("./metrics_sweeps/sweep_rsu_capability_summary.jsonl",
               xkey="rsu_speed_scale",
               title="Total delay over different RSU capabilities",
               xlabel="RSU capability (speed scale)",
               outfile=os.path.join(OUTDIR, "delay_vs_rsu_capability.png"))

    # Fig.7
    plot_sweep(
        "./metrics_sweeps/sweep_data_size_summary.jsonl",
        xkey="data_scale",
        title="Total delay over different data sizes",
        xlabel="Data size scale",
        outfile = os.path.join(OUTDIR, "delay_vs_data_sizes.png"))



if __name__ == "__main__":
    main()
