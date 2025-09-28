# E:\PPO-new\tools\data_prep\build_pems_graph.py
from pathlib import Path
import pandas as pd
import numpy as np
import json
from math import radians, sin, cos, asin, sqrt
import glob
import os

# ============ تنظیم مسیرها ============
DATA_PATTERN = r"E:\PPO-new\tools\dataset-pems-aug 2018\d07_text_station_5min_2018_08_*.txt.gz"
META_PATH   = r"E:\PPO-new\tools\d07_text_meta_2018_08_02\d07_text_meta_2018_08_02.txt"
OUT_DIR     = r"E:\PPO-new\tools\data_prep\out\d07_2018_08"  # خروجی‌ها اینجاست

# فقط Mainline یا همه؟
KEEP_ONLY_ML = True

# متریک هدف
TARGET_COL = "total_flow"  # می‌تونی avg_speed یا avg_occupancy هم بگذاری

# گراف DCRNN
K_NEIGHBORS = 8
SIGMA_KM = 1.0  # کوچک‌تر = افت وزن تندتر

# ============ سرستون‌های پایه ============
BASE_COLS = [
    'timestamp','station','district','freeway','direction','lane_type',
    'station_length','samples','pct_observed','total_flow','avg_occupancy','avg_speed'
]

def infer_headers(n_cols: int):
    """ساخت هدرها با توجه به تعداد ستون؛ بعداً LaneN را حذف می‌کنیم."""
    assert (n_cols - 12) % 5 == 0, f"unexpected column count {n_cols}"
    L = (n_cols - 12) // 5
    cols = BASE_COLS.copy()
    for i in range(1, L+1):
        cols += [f'lane_{i}_samples', f'lane_{i}_flow',
                 f'lane_{i}_avg_occ', f'lane_{i}_avg_speed',
                 f'lane_{i}_observed']
    return cols, L

def read_one_station_file(fp: Path) -> pd.DataFrame:
    import time
    t0 = time.time()
    BASE_COLS = [
        "timestamp", "station", "district", "freeway",
        "direction", "lane_type",
        "station_length", "samples", "pct_observed",
        "total_flow", "avg_occupancy", "avg_speed",
    ]
    # فقط ۱۲ ستون اول را می‌خوانیم؛ هدر ندارد
    df = pd.read_csv(
        fp,
        header=None,
        sep=",",
        usecols=range(12),           # فقط ستون‌های تجمیعی
        names=BASE_COLS,
        compression="infer",
        engine="c",                  # سریع‌تر
        na_values=["", " "],
        parse_dates=[0],             # timestamp
        # infer_datetime_format=True,
    )

    # تایپ‌کست سبک
    df["direction"] = df["direction"].astype("string")
    df["lane_type"] = df["lane_type"].astype("string")

    num_cols = ["station_length","samples","pct_observed","total_flow","avg_occupancy","avg_speed",
                "station","district","freeway"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    print(f"[READ] {fp.name} -> {len(df):,} rows in {time.time()-t0:.2f}s")
    return df



def resolve_files(pattern: str):
    """
    روی ویندوز: اگر pattern شامل وایلدکارت است، اول دایرکتوری را جدا کن
    و بعد روی basename گلوب بزن. اگر دایرکتوری بود، خودش را با یک الگوی پیش‌فرض match کن.
    """
    p = Path(pattern)

    # اگر خود pattern یک دایرکتوری است:
    if p.exists() and p.is_dir():
        files = sorted(p.glob("d07_text_station_5min_2018_08_*.txt.gz"))
        if not files:
            # احتمالاً فایل‌ها unzip شده‌اند:
            files = sorted(p.glob("d07_text_station_5min_2018_08_*.txt"))
        return files

    # اگر pattern شامل وایلدکارت است:
    if any(ch in p.name for ch in ["*", "?"]):
        dirpath = p.parent
        files = sorted(dirpath.glob(p.name))
        return files

    # در غیر این صورت یک فایل تکی
    return [p]

def load_month(pattern: str) -> pd.DataFrame:
    files = resolve_files(pattern)
    files = [f for f in files if f.exists()]
    assert files, f"هیچ فایلی با الگو پیدا نشد: {pattern}"

    print(f"[DEBUG] تعداد فایل‌های پیدا شده: {len(files)}")
    for f in files[:5]:
        print(f"  - {f}")

    print(f"[DEBUG] reading {len(files)} files ...")
    dfs = [read_one_station_file(Path(fp)) for fp in files]

    print(f"[DEBUG] concat ...")
    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=['timestamp','station']).sort_values(['timestamp','station'])
    if KEEP_ONLY_ML:
        df = df[df['lane_type'] == 'ML']

    print(f"[DEBUG] month shape: {df.shape}")
    return df




def load_metadata(meta_path: str) -> pd.DataFrame:
    # فایل‌های متا معمولاً تب‌جدا هستند
    meta = pd.read_csv(meta_path, sep="\t", engine="python")
    rename_map = {
        'ID': 'station', 'Fwy': 'freeway', 'Dir': 'direction',
        'Latitude': 'lat', 'Longitude': 'lon', 'Length': 'meta_length',
        'Type': 'meta_lane_type', 'Lanes': 'n_lanes', 'Name': 'loc_name'
    }
    meta = meta.rename(columns=rename_map)
    meta['station'] = pd.to_numeric(meta['station'], errors='coerce')
    meta['freeway'] = pd.to_numeric(meta['freeway'], errors='coerce')
    meta['direction'] = meta['direction'].astype(str).str.strip()
    return meta

def merge_station_meta(st_df: pd.DataFrame, meta_df: pd.DataFrame) -> pd.DataFrame:
    merged = st_df.merge(
        meta_df[['station','freeway','direction','lat','lon','meta_length','meta_lane_type','n_lanes','loc_name']],
        on=['station','freeway','direction'],
        how='left',
        validate='many_to_one'
    )
    merged['station_length'] = merged['station_length'].fillna(merged['meta_length'])
    return merged

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2-lat1)
    dlon = radians(lon2-lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1))*cos(radians(lat2))*sin(dlon/2)**2
    return 2*R*asin(sqrt(a))

def build_adjacency(meta_nodes: pd.DataFrame, k=8, sigma_km=1.0):
    sensors = meta_nodes.dropna(subset=['lat','lon']).drop_duplicates('station') \
                        [['station','lat','lon']].reset_index(drop=True)
    stations = sensors['station'].astype(int).tolist()
    coords = sensors[['lat','lon']].to_numpy()
    N = len(stations)
    D = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        for j in range(N):
            if i == j: continue
            D[i, j] = haversine_km(coords[i,0], coords[i,1], coords[j,0], coords[j,1])

    with np.errstate(over='ignore'):
        W = np.exp(-(D**2)/(sigma_km**2)).astype(np.float32)
    np.fill_diagonal(W, 0.0)

    A = np.zeros_like(W)
    for i in range(N):
        nbrs = np.argsort(D[i])[:k+1]
        A[i, nbrs] = W[i, nbrs]
    A = np.maximum(A, A.T)
    return A, stations

def export_for_dcrnn(merged: pd.DataFrame, target_col: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    # نودهای یکتا برای ساخت گراف
    meta_nodes = (
        merged[['station','freeway','direction','lat','lon','loc_name']]
        .drop_duplicates('station')
        .dropna(subset=['lat','lon'])
        .sort_values('station')
    )

    # گراف و لیست ایستگاه‌ها
    A, stations = build_adjacency(meta_nodes, k=K_NEIGHBORS, sigma_km=SIGMA_KM)

    # wide pivot (زمان × ایستگاه)
    wide = (
        merged.pivot_table(index='timestamp', columns='station',
                           values=target_col, aggfunc='mean')
        .sort_index()
    )

    # خیلی مهم: هم‌تراز کردن ترتیب ستون‌ها با sensor_ids
    wide = wide.reindex(columns=stations)

    # ذخیره‌ی داده‌های کمکی
    meta_nodes.to_csv(out_dir / "meta_nodes.csv", index=False)
    np.save(out_dir / "adj_mx.npy", A)
    with (out_dir / "sensor_ids.json").open("w", encoding="utf-8") as f:
        json.dump(stations, f)

    # ذخیره‌ی سری زمانی ایستگاه‌ها (اول Parquet، در صورت نبودن موتور → CSV.GZ)
    try:
        wide.to_parquet(out_dir / f"traffic_{target_col}_wide.parquet")
        print("[OK] saved Parquet")
    except Exception as e:
        print(f"[WARN] Parquet engine not available ({e}). Saving as CSV.GZ ...")
        wide.to_csv(out_dir / f"traffic_{target_col}_wide.csv.gz", float_format="%.6f", compression="gzip")

    print(
        "[OK] saved:\n"
        f"- {out_dir/'meta_nodes.csv'}\n"
        f"- {out_dir/'adj_mx.npy'}\n"
        f"- {out_dir/'sensor_ids.json'}\n"
        f"- {out_dir/(f'traffic_{target_col}_wide.parquet' if (out_dir / f'traffic_{target_col}_wide.parquet').exists() else f'traffic_{target_col}_wide.csv.gz')}"
    )

def main():
    out_dir = Path(OUT_DIR)
    stations_month = load_month(DATA_PATTERN)
    meta = load_metadata(META_PATH)
    merged = merge_station_meta(stations_month, meta)
    merged = merged[~merged['lat'].isna() & ~merged['lon'].isna()]  # فقط ایستگاه‌های با مختصات
    export_for_dcrnn(merged, TARGET_COL, out_dir)

if __name__ == "__main__":
    main()
