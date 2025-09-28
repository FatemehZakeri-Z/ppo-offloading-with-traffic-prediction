# run_this/analysis_tools.py
import json, os, math
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import networkx as nx

EPS = 1e-8

def _is_full_local(node: str, rho: float) -> bool:
    return (node == "local") and (rho <= EPS)

def _is_full_remote(node: str, rho: float) -> bool:
    return (node in ("rsu", "cloud")) and (rho >= 1.0 - EPS)

def _is_partial(node: str, rho: float) -> bool:
    return not _is_full_local(node, rho) and not _is_full_remote(node, rho)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except:
                pass
    return rows

def plot_rho_hist(rows: List[Dict[str, Any]], out_path: str):
    rhos = [float(r.get("rho", 0.0)) for r in rows if "rho" in r]
    plt.figure(figsize=(6,4))
    plt.hist(rhos, bins=[0,0.1,0.3,0.5,0.7,0.9,1.0], edgecolor="black")
    plt.xlabel("ρ (Remote execution share)")
    plt.ylabel("Number of decisions")
    plt.title("Distribution of ρ throughout the entire training")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_delay_drop_by_episode(rows: List[Dict[str, Any]], out_delay: str, out_drop: str):
    # میانگین delay و نسبت drop در هر اپیزود
    by_ep: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: {"delay": [], "dropped": []})
    for r in rows:
        ep = int(r.get("episode", 0))
        by_ep[ep]["delay"].append(float(r.get("delay", 0.0)))
        by_ep[ep]["dropped"].append(float(r.get("dropped", 0)))

    eps = sorted(by_ep.keys())
    mean_delay = []
    drop_ratio = []
    for ep in eps:
        delays = by_ep[ep]["delay"]
        drops = by_ep[ep]["dropped"]
        if delays:
            mean_delay.append(sum(delays)/len(delays))
        else:
            mean_delay.append(float("nan"))
        if drops:
            drop_ratio.append(sum(drops)/len(drops))
        else:
            drop_ratio.append(float("nan"))

    plt.figure(figsize=(7,4))
    plt.plot(eps, mean_delay, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Average Delay")
    plt.title("Average Delay Trend by Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_delay, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7,4))
    plt.plot(eps, drop_ratio, marker="o")
    plt.xlabel("Episode")
    plt.ylabel("Drop ratio")
    plt.title("Drop Ratio Trend by Episode")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_drop, bbox_inches="tight")
    plt.close()

def plot_decision_shares(rows: List[Dict[str, Any]], out_path: str, window: int = 1000):
    """
    سهم full-local / partial / full-remote را در پنجره‌های لغزان نمایش می‌دهد.
    """
    triples = [(r.get("node"), float(r.get("rho", 0.0))) for r in rows if "node" in r]
    N = len(triples)
    xs, fls, pts, frs = [], [], [], []

    for i in range(0, N, window):
        chunk = triples[i:i+window]
        if not chunk:
            continue
        fl = sum(1 for (node, rho) in chunk if _is_full_local(node, rho))
        pt = sum(1 for (node, rho) in chunk if _is_partial(node, rho))
        fr = sum(1 for (node, rho) in chunk if _is_full_remote(node, rho))
        tot = max(len(chunk), 1)
        xs.append(i+len(chunk))
        fls.append(fl/tot)
        pts.append(pt/tot)
        frs.append(fr/tot)

    plt.figure(figsize=(7,4))
    plt.plot(xs, fls, label="full-local")
    plt.plot(xs, pts, label="partial")
    plt.plot(xs, frs, label="full-remote")
    plt.xlabel("Decision Index (هر {} نمونه)".format(window))
    plt.ylabel("Share")
    plt.title("Share of decision types over time")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def draw_dag_from_matrix(adj: List[List[int]], out_path: str):
    G = nx.DiGraph()
    n = len(adj)
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(n):
            if adj[i][j] == 1:
                G.add_edge(i, j)
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(6,5))
    nx.draw(G, pos, with_labels=True, node_size=800, node_color="#9bd", arrows=True, arrowsize=15)
    plt.title("Task Dependency DAG")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def generate_all_plots(log_path: str, out_dir: str, dag_matrix: List[List[int]] = None):
    os.makedirs(out_dir, exist_ok=True)
    rows = load_jsonl(log_path)
    if not rows:
        print(f"[WARN] no rows in {log_path}")
        return
    plot_rho_hist(rows, os.path.join(out_dir, "rho_hist.png"))
    plot_delay_drop_by_episode(rows,
                               os.path.join(out_dir, "mean_delay_per_episode.png"),
                               os.path.join(out_dir, "drop_ratio_per_episode.png"))
    plot_decision_shares(rows, os.path.join(out_dir, "decision_shares.png"))
    if dag_matrix is not None:
        draw_dag_from_matrix(dag_matrix, os.path.join(out_dir, "dag.png"))
    print(f"[OK] plots saved to: {out_dir}")




# ------------------------




# run_this/analysis_tools.py
import json, os, math
from collections import defaultdict, Counter
from typing import List, Tuple, Dict, Any
import matplotlib.pyplot as plt
import networkx as nx

EPS = 1e-8

def _is_full_local(node: str, rho: float) -> bool:
    return (node == "local") and (rho <= EPS)

def _is_full_remote(node: str, rho: float) -> bool:
    return (node in ("rsu", "cloud")) and (rho >= 1.0 - EPS)

def _is_partial(node: str, rho: float) -> bool:
    return not _is_full_local(node, rho) and not _is_full_remote(node, rho)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except:
                pass
    return rows

def plot_rho_hist(rows: List[Dict[str, Any]], out_path: str):
    rhos = [float(r.get("rho", 0.0)) for r in rows if "rho" in r]
    plt.figure(figsize=(6,4))
    plt.hist(rhos, bins=[0,0.1,0.3,0.5,0.7,0.9,1.0], edgecolor="black")
    plt.xlabel("ρ (سهم اجرای ریموت)")
    plt.ylabel("تعداد تصمیم‌ها")
    plt.title("توزیع ρ در طول کل آموزش")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def plot_delay_drop_by_episode(rows: List[Dict[str, Any]], out_delay: str, out_drop: str):
    # میانگین delay و نسبت drop در هر اپیزود
    by_ep: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: {"delay": [], "dropped": []})
    for r in rows:
        ep = int(r.get("episode", 0))
        by_ep[ep]["delay"].append(float(r.get("delay", 0.0)))
        by_ep[ep]["dropped"].append(float(r.get("dropped", 0)))

    eps = sorted(by_ep.keys())
    mean_delay = []
    drop_ratio = []
    for ep in eps:
        delays = by_ep[ep]["delay"]
        drops = by_ep[ep]["dropped"]
        if delays:
            mean_delay.append(sum(delays)/len(delays))
        else:
            mean_delay.append(float("nan"))
        if drops:
            drop_ratio.append(sum(drops)/len(drops))
        else:
            drop_ratio.append(float("nan"))

    plt.figure(figsize=(7,4))
    plt.plot(eps, mean_delay, marker="o")
    plt.xlabel("اپیزود")
    plt.ylabel("میانگین Delay")
    plt.title("روند میانگین Delay بر حسب اپیزود")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_delay, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7,4))
    plt.plot(eps, drop_ratio, marker="o")
    plt.xlabel("اپیزود")
    plt.ylabel("نسبت Drop")
    plt.title("روند Drop Ratio بر حسب اپیزود")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_drop, bbox_inches="tight")
    plt.close()

def plot_decision_shares(rows: List[Dict[str, Any]], out_path: str, window: int = 1000):
    """
    سهم full-local / partial / full-remote را در پنجره‌های لغزان نمایش می‌دهد.
    """
    triples = [(r.get("node"), float(r.get("rho", 0.0))) for r in rows if "node" in r]
    N = len(triples)
    xs, fls, pts, frs = [], [], [], []

    for i in range(0, N, window):
        chunk = triples[i:i+window]
        if not chunk:
            continue
        fl = sum(1 for (node, rho) in chunk if _is_full_local(node, rho))
        pt = sum(1 for (node, rho) in chunk if _is_partial(node, rho))
        fr = sum(1 for (node, rho) in chunk if _is_full_remote(node, rho))
        tot = max(len(chunk), 1)
        xs.append(i+len(chunk))
        fls.append(fl/tot)
        pts.append(pt/tot)
        frs.append(fr/tot)

    plt.figure(figsize=(7,4))
    plt.plot(xs, fls, label="full-local")
    plt.plot(xs, pts, label="partial")
    plt.plot(xs, frs, label="full-remote")
    plt.xlabel("اندیس تصمیم (هر {} نمونه)".format(window))
    plt.ylabel("سهم")
    plt.title("سهم انواع تصمیم در طول زمان")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def draw_dag_from_matrix(adj: List[List[int]], out_path: str):
    G = nx.DiGraph()
    n = len(adj)
    for i in range(n):
        G.add_node(i)
    for i in range(n):
        for j in range(n):
            if adj[i][j] == 1:
                G.add_edge(i, j)
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(6,5))
    nx.draw(G, pos, with_labels=True, node_size=800, node_color="#9bd", arrows=True, arrowsize=15)
    plt.title("Task Dependency DAG")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

def generate_all_plots(log_path: str, out_dir: str, dag_matrix: List[List[int]] = None):
    os.makedirs(out_dir, exist_ok=True)
    rows = load_jsonl(log_path)
    if not rows:
        print(f"[WARN] no rows in {log_path}")
        return
    plot_rho_hist(rows, os.path.join(out_dir, "rho_hist.png"))
    plot_delay_drop_by_episode(rows,
                               os.path.join(out_dir, "mean_delay_per_episode.png"),
                               os.path.join(out_dir, "drop_ratio_per_episode.png"))
    plot_decision_shares(rows, os.path.join(out_dir, "decision_shares.png"))
    if dag_matrix is not None:
        draw_dag_from_matrix(dag_matrix, os.path.join(out_dir, "dag.png"))
    print(f"[OK] plots saved to: {out_dir}")
