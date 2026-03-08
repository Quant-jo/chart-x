# ============================================================
# part1_dino_training.py
# chart-x Part 1: DINO Contrastive Learning 통합 파이프라인
#
# 이 코드는 데이터를 재배포하지 않습니다.
# 사용자가 Binance 공개 API(https://data.binance.vision/)에서
# 직접 데이터를 수집해야 합니다.
#
# Step 0: HF + ccxt 데이터 수집 → 통합 zip
# Step 1: DINO contrastive 학습 → best weight 저장
# Step 2: stride=1 Embed 윈도우 임베딩 → npz 저장
# Step 3: Faiss IndexFlatIP → .index 저장
# ============================================================

# ---- Colab 환경 설정 ----
# !pip install -q ccxt huggingface_hub timm torchvision opencv-python faiss-cpu tqdm

from google.colab import drive
drive.mount('/content/drive')

import sys, subprocess, importlib

def _ensure(pkg, import_name=None):
    try:
        importlib.import_module(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

_ensure("ccxt")
_ensure("huggingface_hub", "huggingface_hub")
_ensure("timm")
_ensure("torchvision", "torchvision")
_ensure("opencv-python", "cv2")
_ensure("faiss-cpu", "faiss")
_ensure("tqdm", "tqdm")

import os, random, time, zipfile, json
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from zipfile import ZipFile, ZIP_DEFLATED

import ccxt
from huggingface_hub import hf_hub_download

from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import timm
from torchvision import transforms
import faiss


# ############################################################
# 글로벌 설정
# ############################################################

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)
torch.backends.cudnn.benchmark = True

# HF 데이터셋
USE_HF_2023   = True
HF_DATASET_ID = "arthurneuron/crypto-futures-ohlcv-1m"
HF_FILENAME   = "1m.zip"

# ccxt 수집 설정
NEW_DATA_DIR    = "./ccxt_1m_after_20231218_top30"
NEW_START_DATE  = "2023-12-18"
NEW_START_TS_MS = int(pd.Timestamp(NEW_START_DATE, tz="UTC").timestamp() * 1000)

# 윈도우 설정 (15분봉 기준)
HIST_LEN     = 10
FUT_LEN      = 10
TAIL_1M_LEN  = 15
STRIDE_TRAIN = 10
STRIDE_EMBED = 1
TOP_K        = 30

# 이미지 / 모델 설정
IMG_SIZE    = 256
IMG_EMB_DIM = 256
IMG_VERSION = 1  # 1: concat, 2: cross-attention

# 학습 설정
TRAIN_RATIO    = 0.8
N_EPOCHS_IMG   = 9
PATIENCE       = 2
BATCH_SIZE_IMG = 64
NUM_WORKERS_TRAIN = 0
PIN_MEMORY_TRAIN  = True

# 출력 경로 (Google Drive)
MERGED_ZIP_OUTPUT_PATH = "/content/drive/MyDrive/crypto_futures_1m_merged_20251201.zip"
DINO_BEST_WEIGHTS_PATH = "/content/drive/MyDrive/dino_stage1_v1_best.pth"
EMBED_OUTPUT_NPZ       = "/content/drive/MyDrive/crypto_futures_stage1_embed_v1.npz"
META_OUTPUT_CSV        = "/content/drive/MyDrive/crypto_futures_stage1_meta_v1.csv"
FAISS_INDEX_PATH       = "/content/drive/MyDrive/crypto_futures_stage1_embed_flatip.index"


# ############################################################
# Step 0: HF + ccxt 데이터 수집 → 통합 zip
# ############################################################

print("\n" + "="*60)
print(" Step 0: HF + ccxt 데이터 수집 → 통합 zip")
print("="*60)

# ---- 0-A. HF 1m.zip 다운로드/확인 ----

if USE_HF_2023:
    print(f"[HF] Download/check: {HF_DATASET_ID} / {HF_FILENAME}")
    t0_hf = time.time()
    hf_zip_path = hf_hub_download(
        repo_id=HF_DATASET_ID,
        filename=HF_FILENAME,
        repo_type="dataset",
    )
    print(f" -> hf_zip_path: {hf_zip_path} (시간: {time.time()-t0_hf:.1f}s)")
else:
    hf_zip_path = "./1m.zip"
    if not os.path.exists(hf_zip_path):
        raise FileNotFoundError(f"HF zip not found: {hf_zip_path}")

hf_zip = zipfile.ZipFile(hf_zip_path, "r")
hf_members = [
    f for f in hf_zip.namelist()
    if f.endswith(".csv") and f.startswith("1m/")
    and "__MACOSX" not in f and not os.path.basename(f).startswith("._")
]

hf_bases = sorted({
    os.path.basename(f).replace(".csv", "")
    for f in hf_members
})
print(f"[HF] symbols = {len(hf_bases)} (예: {hf_bases[:5]})")

# ---- 0-B. HF 전체 기간 심볼별 총 거래대금 → 상위 30개 ----

print("\n[Phase A-1] HF 전체 기간 심볼별 총 거래대금 기준 상위 30개 추출")

total_notional_records = []
for f in tqdm(hf_members, desc="[HF total notional]", dynamic_ncols=True):
    base = os.path.basename(f).replace(".csv", "")
    with hf_zip.open(f) as fp:
        df = pd.read_csv(fp, usecols=["d","c","v"])
    total_notional = float((df["c"] * df["v"]).sum())
    total_notional_records.append({"symbol": base, "total_notional": total_notional})

total_notional_df = pd.DataFrame(total_notional_records)
total_notional_df = total_notional_df.sort_values("total_notional", ascending=False).reset_index(drop=True)

top30_df = total_notional_df.head(TOP_K).copy()
print("\n[HF 기반 메이저 30 심볼]")
print(top30_df)

hf_top30_bases = top30_df["symbol"].tolist()
print("\n[HF Top30 bases] =", hf_top30_bases)

# ---- 0-C. HF Top30 심볼만 ccxt로 2023-12-18 이후 1m OHLCV 수집 ----

print("\n[ccxt] Fetch markets from Binance ...")
exchange = ccxt.binance()
exchange.enableRateLimit = True
markets_df = pd.DataFrame(exchange.fetch_markets())

swap_markets = markets_df.loc[
    (markets_df["swap"] == True) &
    (markets_df["contract"] == True) &
    (markets_df["settle"] == "USDT")
].copy()

def ccxt_symbol_to_base(sym: str) -> str:
    return sym.replace("/", "").split(":")[0]

swap_markets["base_name"] = swap_markets["symbol"].apply(ccxt_symbol_to_base)
base_to_ccxt = dict(zip(swap_markets["base_name"], swap_markets["symbol"]))

print(f"[ccxt] USDT perp symbols = {len(base_to_ccxt)}")

bases_to_fetch = [b for b in hf_top30_bases if b in base_to_ccxt]
print(f"[Phase A-2] HF Top30 중 ccxt 지원 심볼 수: {len(bases_to_fetch)}")

os.makedirs(NEW_DATA_DIR, exist_ok=True)

timeframe = "1m"
tf_ms     = 60 * 1000

print("\n[Phase A-2] ccxt 1m OHLCV 수집 시작")

for idx, base in enumerate(bases_to_fetch, start=1):
    ccxt_symbol = base_to_ccxt[base]
    outfile     = os.path.join(NEW_DATA_DIR, f"{base}.csv")

    accumulator = []
    t = NEW_START_TS_MS - tf_ms

    if os.path.exists(outfile):
        try:
            csv_existing = pd.read_csv(outfile, usecols=["d","o","h","l","c","v"])
            if not csv_existing.empty:
                last_d = int(csv_existing["d"].tail(1).iloc[0])
                t = max(last_d, NEW_START_TS_MS) - tf_ms
                accumulator.append(csv_existing)
                print(f"[NEW][{idx}/{len(bases_to_fetch)}] {base}: 기존 CSV 발견, last_d={pd.to_datetime(last_d, unit='ms', utc=True)}")
        except Exception as e:
            print(f"[WARN] {base} 기존 CSV 읽기 실패, 새로 생성: {e}")

    len_ohlcv = 0
    while True:
        time.sleep(exchange.rateLimit / 1000.0)
        since = t + tf_ms
        try:
            ohlcv = exchange.fetch_ohlcv(ccxt_symbol, timeframe, since=since, limit=1000)
        except Exception as e:
            print(f"[ERR] fetch_ohlcv 실패: {ccxt_symbol}, {e}")
            break

        if not ohlcv:
            break

        len_ohlcv += len(ohlcv)
        t = int(ohlcv[-1][0])

        accumulator.append(pd.DataFrame(
            ohlcv,
            columns=["d","o","h","l","c","v"]
        ))

        print(f"  {idx}/{len(bases_to_fetch)}",
              str(pd.to_datetime(t, unit="ms", utc=True)),
              ccxt_symbol, f"{len_ohlcv}")

    if accumulator:
        df_new = pd.concat(accumulator, ignore_index=True)
        df_new = df_new[df_new["d"] >= NEW_START_TS_MS].copy()
        df_new = df_new.drop_duplicates(subset=["d"]).sort_values("d").reset_index(drop=True)
        df_new.to_csv(outfile, index=False)
        print(f"[SAVE] {base}: {len(df_new):,} rows -> {outfile}")
    else:
        print(f"[SKIP] {base}: 새로 가져올 1m 데이터 없음")

print("\n[Phase A 완료] ccxt NEW 1m 데이터 수집 종료")

# ---- 0-D. HF + NEW 통합 ----

hf_files_by_base = {
    os.path.basename(f).replace(".csv", ""): f
    for f in hf_members
}

new_files_by_base = {}
for fname in os.listdir(NEW_DATA_DIR):
    if fname.lower().endswith(".csv"):
        base = os.path.splitext(fname)[0]
        new_files_by_base[base] = os.path.join(NEW_DATA_DIR, fname)

print(f"[NEW] symbols(from ccxt CSV) = {len(new_files_by_base)}")

def load_merged_1m(base_symbol: str):
    dfs = []
    hf_name = hf_files_by_base.get(base_symbol)
    if hf_name is not None:
        with hf_zip.open(hf_name) as f:
            df_hf = pd.read_csv(f, usecols=["d","o","h","l","c","v"])
        dfs.append(df_hf)
    new_path = new_files_by_base.get(base_symbol)
    if new_path is not None and os.path.exists(new_path):
        df_new = pd.read_csv(new_path, usecols=["d","o","h","l","c","v"])
        df_new = df_new[df_new["d"] >= NEW_START_TS_MS].copy()
        if not df_new.empty:
            dfs.append(df_new)
    if not dfs:
        return None
    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["d"]).sort_values("d").reset_index(drop=True)
    return df_all

# ---- 0-E. 일자별 거래대금 TOP10 ----

print("\n[Phase B] HF Top30 + NEW 통합 후, 일자별 거래대금 집계")

daily_records = []
for base in tqdm(hf_top30_bases, desc="[Daily notional Top30]", dynamic_ncols=True):
    df_all = load_merged_1m(base)
    if df_all is None or df_all.empty:
        continue
    ts = pd.to_datetime(df_all["d"], unit="ms", utc=True)
    df_all["date"] = ts.dt.date
    df_all["notional"] = df_all["c"] * df_all["v"]
    df_daily = (
        df_all.groupby("date")["notional"].sum()
        .reset_index().rename(columns={"notional": "daily_notional"})
    )
    df_daily["symbol"] = base
    daily_records.append(df_daily)

if not daily_records:
    raise RuntimeError("No daily records computed.")

daily_df = pd.concat(daily_records, ignore_index=True)
print(f"[Daily] rows = {len(daily_df)}, date 범위 = {daily_df['date'].min()} ~ {daily_df['date'].max()}")

daily_df_sorted = daily_df.sort_values(["date", "daily_notional"], ascending=[True, False])
daily_top10 = daily_df_sorted.groupby("date").head(10).reset_index(drop=True)

top10_by_date = {
    d: set(sub["symbol"].tolist())
    for d, sub in daily_top10.groupby("date")
}
symbols_in_top10 = set(daily_top10["symbol"].unique())
print(f"[Top10] 전체 기간 한 번이라도 TOP10 심볼 수 = {len(symbols_in_top10)}")

# ---- 0-F. HF+NEW 통합 zip 저장 ----

print("\n[Phase B] HF+NEW 1m 통합 zip 저장")
os.makedirs(os.path.dirname(MERGED_ZIP_OUTPUT_PATH), exist_ok=True)

with ZipFile(MERGED_ZIP_OUTPUT_PATH, "w", compression=ZIP_DEFLATED) as z_out:
    for base in hf_top30_bases:
        df_all = load_merged_1m(base)
        if df_all is None or df_all.empty:
            print(f"[WARN] {base}: merged df empty, skip")
            continue
        csv_bytes = df_all.to_csv(index=False).encode("utf-8")
        arcname   = f"1m/{base}.csv"
        z_out.writestr(arcname, csv_bytes)

    top10_serializable = {
        d.strftime("%Y-%m-%d"): sorted(list(sym_set))
        for d, sym_set in top10_by_date.items()
    }
    meta = {
        "HIST_LEN": HIST_LEN,
        "FUT_LEN": FUT_LEN,
        "STRIDE_TRAIN": STRIDE_TRAIN,
        "STRIDE_EMBED": STRIDE_EMBED,
        "hf_dataset_id": HF_DATASET_ID,
        "new_start_date": NEW_START_DATE,
        "top_k_total_notional": TOP_K,
        "top30_symbols": hf_top30_bases,
    }
    z_out.writestr("metadata/daily_top10.json", json.dumps(top10_serializable))
    z_out.writestr("metadata/config.json", json.dumps(meta))

print(f"[SAVE] 통합 zip 저장 완료: {MERGED_ZIP_OUTPUT_PATH}")

# HF zip 닫기 (이후로는 통합 zip만 사용)
hf_zip.close()


# ############################################################
# Step 1: DINO contrastive 학습 → best weight 저장
# ############################################################

print("\n" + "="*60)
print(" Step 1: DINO contrastive 학습 → best weight 저장")
print("="*60)

# ---- 1-A. 통합 zip 로드 + 메타데이터 ----

zip_path = MERGED_ZIP_OUTPUT_PATH

with zipfile.ZipFile(zip_path, "r") as z:
    with z.open("metadata/config.json") as f:
        cfg_json = json.load(f)
    with z.open("metadata/daily_top10.json") as f:
        daily_top10_json = json.load(f)

print("[Meta] config.json =", cfg_json)

HIST_LEN     = int(cfg_json.get("HIST_LEN", HIST_LEN))
FUT_LEN      = int(cfg_json.get("FUT_LEN", FUT_LEN))
STRIDE_TRAIN = int(cfg_json.get("STRIDE_TRAIN", STRIDE_TRAIN))
STRIDE_EMBED = int(cfg_json.get("STRIDE_EMBED", STRIDE_EMBED))

print(f"[Meta] HIST_LEN={HIST_LEN}, FUT_LEN={FUT_LEN}, STRIDE_TRAIN={STRIDE_TRAIN}, STRIDE_EMBED={STRIDE_EMBED}")

top10_by_date = {
    pd.to_datetime(d_str).date(): set(sym_list)
    for d_str, sym_list in daily_top10_json.items()
}
all_top10_symbols = sorted({sym for s in top10_by_date.values() for sym in s})
print(f"[Meta] unique Top10 symbols = {len(all_top10_symbols)}")

def list_valid_csvs(zip_path: str):
    valid = []
    with zipfile.ZipFile(zip_path, "r") as z:
        for f in z.namelist():
            if f.endswith(".csv") and f.startswith("1m/") and "__MACOSX" not in f and not os.path.basename(f).startswith("._"):
                valid.append(f)
    valid.sort()
    return valid

all_csv = list_valid_csvs(zip_path)
file_list_all = all_csv
print(f"[ZIP] valid tickers = {len(all_csv)}")

# ---- 1-B. 1m → 15m OHLCV + Bollinger Band(20) ----

def process_crypto_data_from_zip(zip_path, file_name_in_zip, min_len=HIST_LEN + FUT_LEN + 20):
    with zipfile.ZipFile(zip_path, "r") as z:
        with z.open(file_name_in_zip) as f:
            df = pd.read_csv(f, usecols=["d","o","h","l","c","v"])

    df = df.rename(columns={"d":"timestamp","o":"open","h":"high","l":"low","c":"close","v":"volume"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = df.set_index("timestamp").sort_index()

    # 1분봉 Bollinger Band(20)
    df_1m_bb = df.copy()
    mid_1m = df_1m_bb["close"].rolling(20).mean()
    std_1m = df_1m_bb["close"].rolling(20).std()
    df_1m_bb["bb_mid"]   = mid_1m
    df_1m_bb["bb_upper"] = mid_1m + 2*std_1m
    df_1m_bb["bb_lower"] = mid_1m - 2*std_1m
    df_1m_bb = df_1m_bb.dropna()

    # 15분봉 OHLCV
    ohlcv_15 = df_1m_bb.resample("15min", label="left", closed="left").agg({
        "open":"first","high":"max","low":"min","close":"last","volume":"sum"
    }).dropna()

    if len(ohlcv_15) < min_len:
        return None

    # 15분봉 Bollinger Band(20)
    mid = ohlcv_15["close"].rolling(20).mean()
    std = ohlcv_15["close"].rolling(20).std()
    ohlcv_15["bb_mid"]   = mid
    ohlcv_15["bb_upper"] = mid + 2*std
    ohlcv_15["bb_lower"] = mid - 2*std

    ohlcv_15 = ohlcv_15.dropna()
    if len(ohlcv_15) < min_len:
        return None
    return ohlcv_15, df_1m_bb


class OHLCV15mCache:
    def __init__(self, zip_path, max_items=32):
        self.zip_path  = zip_path
        self.max_items = max_items
        self.cache     = {}

    def get_df(self, file_name):
        if file_name in self.cache:
            return self.cache[file_name]
        res = process_crypto_data_from_zip(self.zip_path, file_name)
        if res is None:
            return None
        df_15, df_1m_bb = res
        if len(self.cache) >= self.max_items:
            oldest = next(iter(self.cache.keys()))
            del self.cache[oldest]
        self.cache[file_name] = (df_15, df_1m_bb)
        return df_15, df_1m_bb


GLOBAL_OHLCV_CACHE = OHLCV15mCache(zip_path, max_items=64)

# ---- 1-C. OpenCV 렌더링 함수 ----

def _moving_avg_np(x, k):
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    out = np.empty_like(x)
    for i in range(T):
        s = max(0, i - k + 1)
        out[i] = x[s:i+1].mean()
    return out


def render_ohlc_cv_from_raw(raw, out_size=IMG_SIZE):
    raw = np.asarray(raw, dtype=np.float32)
    T   = raw.shape[0]
    H   = W = out_size

    img = np.ones((H, W, 3), dtype=np.uint8) * 255

    o = raw[:,0]; h = raw[:,1]; l = raw[:,2]; c = raw[:,3]
    bb_mid   = raw[:,5]; bb_upper = raw[:,6]; bb_lower = raw[:,7]

    price_min = float(l.min())
    price_max = float(h.max())
    if price_max <= price_min:
        price_max = price_min + 1e-6

    pad_y    = int(H * 0.07)
    pad_x    = int(W * 0.07)
    usable_h = H - 2 * pad_y

    xs = np.linspace(pad_x, W - pad_x - 1, T)

    def price_to_y(p):
        p    = np.asarray(p, dtype=np.float32)
        norm = (p - price_min) / (price_max - price_min)
        return (H - pad_y - 1) - norm * (usable_h - 1)

    x_int   = xs.astype(np.int32)
    y_upper = price_to_y(bb_upper).astype(np.int32)
    y_lower = price_to_y(bb_lower).astype(np.int32)
    y_mid   = price_to_y(bb_mid).astype(np.int32)
    y_open  = price_to_y(o).astype(np.int32)
    y_close = price_to_y(c).astype(np.int32)
    y_high  = price_to_y(h).astype(np.int32)
    y_low   = price_to_y(l).astype(np.int32)

    # BB 밴드 채우기
    band_color = (222, 239, 255)
    for i in range(T):
        xi = int(x_int[i])
        cv2.line(img, (xi, int(y_lower[i])), (xi, int(y_upper[i])), band_color, thickness=1)

    pts_upper = np.stack([x_int, y_upper], axis=1).astype(np.int32)
    pts_lower = np.stack([x_int, y_lower], axis=1).astype(np.int32)
    pts_mid   = np.stack([x_int, y_mid],   axis=1).astype(np.int32)

    cv2.polylines(img, [pts_upper], isClosed=False, color=(0,165,255), thickness=1)
    cv2.polylines(img, [pts_lower], isClosed=False, color=(0,165,255), thickness=1)
    cv2.polylines(img, [pts_mid],   isClosed=False, color=(0,255,0),   thickness=1)

    # SMA 5/10
    sma5    = _moving_avg_np(c, 5)
    sma10   = _moving_avg_np(c, 10)
    y_sma5  = price_to_y(sma5).astype(np.int32)
    y_sma10 = price_to_y(sma10).astype(np.int32)

    pts_sma5  = np.stack([x_int, y_sma5],  axis=1).astype(np.int32)
    pts_sma10 = np.stack([x_int, y_sma10], axis=1).astype(np.int32)

    cv2.polylines(img, [pts_sma5],  isClosed=False, color=(0,0,255),   thickness=1)
    cv2.polylines(img, [pts_sma10], isClosed=False, color=(255,0,255), thickness=1)

    # 캔들스틱
    if T > 1:
        spacing = (x_int[-1] - x_int[0]) / (T - 1)
    else:
        spacing = W * 0.8
    half_w = max(1, int(spacing * 0.3))

    for i in range(T):
        xi = int(x_int[i])
        yo = int(y_open[i])
        yc = int(y_close[i])
        yh = int(y_high[i])
        yl = int(y_low[i])

        color = (0,0,255) if c[i] >= o[i] else (255,0,0)
        cv2.line(img, (xi, yh), (xi, yl), color, thickness=1)

        y1 = min(yo, yc)
        y2 = max(yo, yc)
        if y2 == y1:
            y2 = y1 + 1
        cv2.rectangle(img, (xi - half_w, y1), (xi + half_w, y2), color, thickness=-1)

    return img.astype(np.uint8)


def render_ohlc_cv_from_raw_candle_only(raw, out_size=IMG_SIZE):
    raw = np.asarray(raw, dtype=np.float32)
    T   = raw.shape[0]
    H   = W = out_size

    img = np.ones((H, W, 3), dtype=np.uint8) * 255

    o = raw[:, 0]
    h = raw[:, 1]
    l = raw[:, 2]
    c = raw[:, 3]

    price_min = float(l.min())
    price_max = float(h.max())
    if price_max <= price_min:
        price_max = price_min + 1e-6

    pad_y    = int(H * 0.07)
    pad_x    = int(W * 0.07)
    usable_h = H - 2 * pad_y

    xs = np.linspace(pad_x, W - pad_x - 1, T)

    def price_to_y(p):
        p    = np.asarray(p, dtype=np.float32)
        norm = (p - price_min) / (price_max - price_min)
        return (H - pad_y - 1) - norm * (usable_h - 1)

    x_int   = xs.astype(np.int32)
    y_open  = price_to_y(o).astype(np.int32)
    y_close = price_to_y(c).astype(np.int32)
    y_high  = price_to_y(h).astype(np.int32)
    y_low   = price_to_y(l).astype(np.int32)

    if T > 1:
        spacing = (x_int[-1] - x_int[0]) / (T - 1)
    else:
        spacing = W * 0.8
    half_w = max(1, int(spacing * 0.3))

    for i in range(T):
        xi = int(x_int[i])
        yo = int(y_open[i])
        yc = int(y_close[i])
        yh = int(y_high[i])
        yl = int(y_low[i])

        color = (0, 0, 255) if c[i] >= o[i] else (255, 0, 0)
        cv2.line(img, (xi, yh), (xi, yl), color, thickness=1)

        y1 = min(yo, yc)
        y2 = max(yc, yo)
        if y2 == y1:
            y2 = y1 + 1
        cv2.rectangle(img, (xi - half_w, y1), (xi + half_w, y2), color, thickness=-1)

    return img.astype(np.uint8)

# ---- 1-D. TS feature (vol_z) ----

def compute_ts_features_from_raw(raw):
    T, F = raw.shape
    assert F >= 8
    open_, high, low, close, volume, bb_mid, bb_upper, bb_lower = raw.T
    eps = 1e-8

    bw       = (bb_upper - bb_lower) / (bb_mid + eps)
    bw_slope = np.concatenate([[0.0], np.diff(bw)])

    mid_slope   = np.concatenate([[0.0], np.diff(bb_mid)])
    upper_slope = np.concatenate([[0.0], np.diff(bb_upper)])
    lower_slope = np.concatenate([[0.0], np.diff(bb_lower)])

    rel_pos = (close - bb_mid) / ((bb_upper - bb_lower) + eps)

    pos_bin = np.zeros(T, dtype=np.int64)
    pos_bin[close < bb_lower]                        = 0
    pos_bin[(close >= bb_lower) & (close < bb_mid)]  = 1
    pos_bin[(close >= bb_mid) & (close < bb_upper)]  = 2
    pos_bin[close >= bb_upper]                       = 3
    pos_onehot = np.eye(4, dtype=np.float32)[pos_bin]

    log_vol = np.log(volume + 1.0)
    mu      = float(log_vol.mean())
    sd      = float(log_vol.std())
    if sd < 1e-6:
        sd = 1.0
    vol_z      = (log_vol - mu) / sd
    spike_flag = (vol_z > 2.0).astype(np.float32)

    seq_feats = np.stack([
        bw,
        bw_slope,
        mid_slope,
        upper_slope,
        lower_slope,
        rel_pos,
        vol_z,
        spike_flag,
    ], axis=1)
    seq_feats = np.concatenate([seq_feats, pos_onehot], axis=1)

    return seq_feats, None, None

# ---- 1-E. Augmentation 3종 (time-reverse, price-invert, hard-negative) ----

def augment_raw_time_reverse(raw):
    return raw[::-1].copy()


def augment_raw_price_invert(raw):
    raw = raw.copy()
    open_, high, low, close, volume, bb_mid, bb_upper, bb_lower = raw.T
    pivot      = 0.5*(high.max() + low.min())
    open_inv   = 2*pivot - open_
    close_inv  = 2*pivot - close
    high_inv_t = 2*pivot - low
    low_inv_t  = 2*pivot - high
    high_inv   = np.maximum.reduce([open_inv, close_inv, high_inv_t])
    low_inv    = np.minimum.reduce([open_inv, close_inv, low_inv_t])
    bb_mid_inv   = 2*pivot - bb_mid
    bb_upper_inv = 2*pivot - bb_lower
    bb_lower_inv = 2*pivot - bb_upper
    raw_inv = np.stack([
        open_inv, high_inv, low_inv, close_inv,
        volume, bb_mid_inv, bb_upper_inv, bb_lower_inv
    ], axis=1).astype(raw.dtype)
    return raw_inv


def _modify_candle_shape(
    o, h, l, c,
    gmin, gmax,
    flip_color_prob=0.5,
    body_amp_range=(0.4, 1.2),
    wick_amp_range=(0.5, 1.5),
    clip_margin=0.1,
):
    price_range = max(float(h - l), 1e-6)
    flip        = (np.random.rand() < flip_color_prob)
    bullish     = (c >= o)

    body_amp  = np.random.uniform(*body_amp_range)
    base_body = max(abs(c - o) * body_amp, price_range * 0.2)

    if flip:
        if bullish:
            o_new = c + base_body
        else:
            o_new = c - base_body
    else:
        if bullish:
            o_new = c - base_body
        else:
            o_new = c + base_body

    wick_amp   = np.random.uniform(*wick_amp_range)
    long_upper = (np.random.rand() < 0.5)

    max_oc_new = max(o_new, c)
    min_oc_new = min(o_new, c)

    if long_upper:
        upper = max(price_range * 0.6, price_range * wick_amp)
        lower = max(price_range * 0.1, price_range * 0.2 * np.random.rand())
    else:
        upper = max(price_range * 0.1, price_range * 0.2 * np.random.rand())
        lower = max(price_range * 0.6, price_range * wick_amp)

    h_new = max_oc_new + upper
    l_new = min_oc_new - lower

    full_range = max(gmax - gmin, 1e-6)
    h_clip_max = gmax + full_range * clip_margin
    l_clip_min = gmin - full_range * clip_margin

    h_new = min(h_new, h_clip_max)
    l_new = max(l_new, l_clip_min)

    h_new = max(h_new, max_oc_new)
    l_new = min(l_new, min_oc_new)

    return o_new, h_new, l_new, c


def augment_raw_hard_negative_tail(raw, min_tail_len=1, max_tail_len=5):
    raw = raw.copy()
    T   = raw.shape[0]
    tail_len = np.random.randint(min_tail_len, max_tail_len+1)
    tail_len = max(1, min(tail_len, T))

    gmin = float(raw[:,2].min())
    gmax = float(raw[:,1].max())

    start = T - tail_len
    for i in range(start, T):
        o, h, l, c = raw[i,0], raw[i,1], raw[i,2], raw[i,3]
        o_new, h_new, l_new, c_new = _modify_candle_shape(
            o, h, l, c,
            gmin=gmin,
            gmax=gmax,
        )
        raw[i,0] = o_new
        raw[i,1] = h_new
        raw[i,2] = l_new
        raw[i,3] = c_new

    return raw

# ---- 1-F. Base 윈도우 구축 (Top10 + stride=STRIDE_TRAIN) ----

def build_hist_future_dataset_filtered(
    zip_path,
    file_list,
    top10_by_date,
    hist_len=HIST_LEN,
    fut_len=FUT_LEN,
    stride=1,
    max_windows=None,
):
    need  = hist_len + fut_len

    hist_raw_list = []
    fut_raw_list  = []
    fut_ret_list  = []
    tail_1m_list  = []

    meta_symbol_list   = []
    meta_file_list     = []
    meta_hist_start_ms = []
    meta_hist_end_ms   = []

    t0   = time.time()
    total_target = max_windows if max_windows is not None else "ALL"
    pbar = tqdm(file_list, desc=f"[BuildDataset stride={stride} max={total_target}]", dynamic_ncols=True)

    for fname in pbar:
        if (max_windows is not None) and (len(hist_raw_list) >= max_windows):
            break

        base_symbol = os.path.basename(fname).replace(".csv", "")
        res = GLOBAL_OHLCV_CACHE.get_df(fname)
        if res is None:
            continue
        df_15, df_1m_bb = res
        if len(df_15) < need:
            continue

        cols = ["open","high","low","close","volume","bb_mid","bb_upper","bb_lower"]
        vals_15 = df_15[cols].to_numpy(dtype=np.float32)
        idx_15  = df_15.index
        dates_15= idx_15.date

        max_start = len(df_15) - need
        start_idx = 0

        while start_idx <= max_start:
            if (max_windows is not None) and (len(hist_raw_list) >= max_windows):
                break

            end_hist_idx = start_idx + hist_len - 1

            hist_date = dates_15[end_hist_idx]
            if base_symbol not in top10_by_date.get(hist_date, set()):
                start_idx += stride
                continue

            hist_raw = vals_15[start_idx : start_idx + hist_len]
            fut_raw  = vals_15[start_idx + hist_len : start_idx + hist_len + fut_len]

            c0 = float(hist_raw[-1, 3])
            c1 = float(fut_raw[-1, 3])
            if c0 <= 0:
                start_idx += stride
                continue
            r = (c1 / c0) - 1.0

            hist_end_ts   = idx_15[end_hist_idx]
            hist_start_ts = idx_15[start_idx]

            tail_start    = hist_end_ts
            tail_end_excl = hist_end_ts + pd.Timedelta(minutes=15)
            tail_end_incl = tail_end_excl - pd.Timedelta(milliseconds=1)

            tail_df = df_1m_bb.loc[tail_start:tail_end_incl]
            if tail_df.empty:
                start_idx += stride
                continue

            if len(tail_df) >= TAIL_1M_LEN:
                tail_df = tail_df.iloc[-TAIL_1M_LEN:]
            else:
                pad_n   = TAIL_1M_LEN - len(tail_df)
                last_row= tail_df.iloc[-1:]
                pad_df  = pd.concat([last_row] * pad_n)
                tail_df = pd.concat([tail_df, pad_df])

            tail_raw = tail_df[cols].to_numpy(dtype=np.float32)

            hist_raw_list.append(hist_raw)
            fut_raw_list.append(fut_raw)
            fut_ret_list.append(r)
            tail_1m_list.append(tail_raw)

            meta_symbol_list.append(base_symbol)
            meta_file_list.append(fname)
            meta_hist_start_ms.append(int(hist_start_ts.value // 10**6))
            meta_hist_end_ms.append(int(hist_end_ts.value   // 10**6))

            start_idx += stride

    elapsed = time.time() - t0
    N       = len(hist_raw_list)
    print(f"[Dataset stride={stride}] N={N} windows | elapsed={elapsed:.1f}s | avg={elapsed/max(1,N):.4f}s/sample")

    if N == 0:
        raise RuntimeError("윈도우가 하나도 생성되지 않았습니다. Top10 필터/stride 설정 혹은 데이터 범위를 확인해주세요.")

    hist_raw_all    = np.stack(hist_raw_list, axis=0).astype(np.float32)
    fut_raw_all     = np.stack(fut_raw_list,  axis=0).astype(np.float32)
    fut_ret_all     = np.array(fut_ret_list,  dtype=np.float32)
    tail_1m_raw_all = np.stack(tail_1m_list,  axis=0).astype(np.float32)

    meta_all = {
        "symbol":       np.array(meta_symbol_list),
        "file_name":    np.array(meta_file_list),
        "hist_start_ms":np.array(meta_hist_start_ms, dtype=np.int64),
        "hist_end_ms":  np.array(meta_hist_end_ms,   dtype=np.int64),
    }
    return hist_raw_all, fut_raw_all, fut_ret_all, tail_1m_raw_all, meta_all


print("\n[Build-Base] Top10 + stride_train 기반 Base 윈도우 구축")
hist_raw_base_all, fut_raw_base_all, fut_ret_base_all, tail_1m_raw_base_all, meta_base = build_hist_future_dataset_filtered(
    zip_path,
    file_list_all,
    top10_by_date,
    hist_len=HIST_LEN,
    fut_len=FUT_LEN,
    stride=STRIDE_TRAIN,
    max_windows=None,
)
N_BASE_ALL = len(hist_raw_base_all)
print(f"[BaseData] N_BASE_ALL={N_BASE_ALL}, hist shape={hist_raw_base_all.shape}, fut shape={fut_raw_base_all.shape}")
print(f"[BaseData] tail_1m_raw_base_all shape = {tail_1m_raw_base_all.shape}")

# ---- 1-G. CV 이미지 memmap (DINO 학습용) ----

CV_MEMMAP_PATH_15M_BASE       = "base_hist_15m_cv_uint8.dat"
CV_MEMMAP_PATH_1M_BASE        = "base_hist_tail1m_cv_uint8.dat"
CV_MEMMAP_PATH_15M_LAST5_BASE = "base_hist_15m_last5_candle_cv_uint8.dat"
CV_MEMMAP_SHAPE_BASE          = (N_BASE_ALL, IMG_SIZE, IMG_SIZE, 3)


def precompute_cv_memmap(hist_like_raw_all, path, shape, out_size=IMG_SIZE):
    N = hist_like_raw_all.shape[0]
    mm   = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    pbar = tqdm(range(N), desc=f"[Precompute CV images] {os.path.basename(path)}", dynamic_ncols=True)
    for i in pbar:
        img = render_ohlc_cv_from_raw(hist_like_raw_all[i], out_size=out_size)
        mm[i] = img
    mm.flush()
    del mm
    mm_read = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return mm_read


def precompute_cv_memmap_last5_candle(hist_raw_all, path, shape, out_size=IMG_SIZE):
    N = hist_raw_all.shape[0]
    mm   = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    pbar = tqdm(range(N), desc=f"[Precompute CV last5 candle] {os.path.basename(path)}", dynamic_ncols=True)
    for i in pbar:
        raw_last5 = hist_raw_all[i][-5:]
        img       = render_ohlc_cv_from_raw_candle_only(raw_last5, out_size=out_size)
        mm[i]     = img
    mm.flush()
    del mm
    mm_read = np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    return mm_read


print("\n[Precompute-Base] OpenCV 차트 이미지 memmap 생성 (15m full / 1m tail / 15m last5 candle-only)")
cv_img_15m_base_all       = precompute_cv_memmap(hist_raw_base_all,       CV_MEMMAP_PATH_15M_BASE,       CV_MEMMAP_SHAPE_BASE, out_size=IMG_SIZE)
cv_img_tail1m_base_all    = precompute_cv_memmap(tail_1m_raw_base_all,    CV_MEMMAP_PATH_1M_BASE,        CV_MEMMAP_SHAPE_BASE, out_size=IMG_SIZE)
cv_img_15m_last5_base_all = precompute_cv_memmap_last5_candle(hist_raw_base_all, CV_MEMMAP_PATH_15M_LAST5_BASE, CV_MEMMAP_SHAPE_BASE, out_size=IMG_SIZE)

# ---- 1-H. Volume feature (vol_z) 계산 (Base) ----

print("\n[Volume-Base] Base 윈도우에 대해 vol_z 계산")
VOL_FEAT_IDX = 6

vol_seq_base_all = np.zeros((N_BASE_ALL, HIST_LEN), dtype=np.float32)
t0_vol = time.time()
for i in tqdm(range(N_BASE_ALL), desc="[Volume seq base]", dynamic_ncols=True):
    seq_feats, _, _ = compute_ts_features_from_raw(hist_raw_base_all[i])
    vol_seq = seq_feats[:, VOL_FEAT_IDX]
    vol_seq_base_all[i] = vol_seq.astype(np.float32)
print(f"[Volume-Base] vol_seq_base_all shape = {vol_seq_base_all.shape}, time={time.time()-t0_vol:.1f}s")

# ---- 1-I. DINO train/val split (윈도우 8:2) ----

indices_base_all   = np.arange(N_BASE_ALL)
np.random.shuffle(indices_base_all)
n_train             = int(N_BASE_ALL * TRAIN_RATIO)
train_idx           = indices_base_all[:n_train]
val_idx             = indices_base_all[n_train:]

print(f"[Split] train={len(train_idx)}, val={len(val_idx)} (from N_BASE_ALL={N_BASE_ALL})")

mem_idx = train_idx
qry_idx = val_idx

# ---- 1-J. HRMS contrastive loss ----

def contrastive_loss_with_negs(
    z_a,
    z_p,
    z_easy_neg,
    z_hard_neg=None,
    tau=0.2,
    sim_threshold=None,
    m_pos=0.2,
    m_ph=0.1,
    m_he=0.1,
    w_base=1.0,
    w_ph=1.0,
    w_he=0.5,
):
    z_a        = F.normalize(z_a,        dim=1)
    z_p        = F.normalize(z_p,        dim=1)
    z_easy_neg = F.normalize(z_easy_neg, dim=1)
    if z_hard_neg is not None:
        z_hard_neg = F.normalize(z_hard_neg, dim=1)

    B      = z_a.size(0)

    s_ap = (z_a * z_p).sum(dim=1)

    sim_aa_raw = z_a @ z_a.T
    sim_ap_raw = z_a @ z_p.T

    mask_self = torch.eye(B, dtype=torch.bool, device=z_a.device)

    if sim_threshold is not None:
        high_aa = (sim_aa_raw >= sim_threshold) & (~mask_self)
        high_ap = (sim_ap_raw >= sim_threshold) & (~mask_self)
    else:
        high_aa = torch.zeros_like(mask_self)
        high_ap = torch.zeros_like(mask_self)

    sim_aa = sim_aa_raw.masked_fill(mask_self | high_aa, -1e9)
    sim_ap = sim_ap_raw.masked_fill(mask_self | high_ap, -1e9)

    sim_easy_inbatch = torch.cat([sim_aa, sim_ap], dim=1)
    sim_easy_aug     = z_a @ z_easy_neg.T
    sim_easy         = torch.cat([sim_easy_inbatch, sim_easy_aug], dim=1)

    scale = 1.0 / max(float(tau), 1e-6)

    pos_term = torch.log1p(torch.exp(-scale * (s_ap - m_pos))) / scale

    neg_scores = scale * (sim_easy - m_pos)
    neg_scores = torch.clamp(neg_scores, max=50.0)
    neg_term   = torch.log1p(torch.sum(torch.exp(neg_scores), dim=1)) / scale

    base_loss = (pos_term + neg_term).mean()
    total_loss = w_base * base_loss

    if z_hard_neg is not None and z_hard_neg.numel() > 0:
        if z_hard_neg.size(0) == B:
            s_ah = (z_a * z_hard_neg).sum(dim=1)
        else:
            sim_ah_mat = z_a @ z_hard_neg.T
            s_ah, _    = sim_ah_mat.max(dim=1)

        diff_ph        = m_ph + s_ah - s_ap
        diff_ph_scaled = torch.clamp(scale * diff_ph, max=50.0)
        loss_ph        = torch.log1p(torch.exp(diff_ph_scaled)) / scale
        total_loss     = total_loss + w_ph * loss_ph.mean()

        if sim_easy.numel() > 0:
            s_ae_max, _ = sim_easy.max(dim=1)
            diff_he     = m_he + s_ae_max - s_ah
            diff_he_scaled = torch.clamp(scale * diff_he, max=50.0)
            loss_he        = torch.log1p(torch.exp(diff_he_scaled)) / scale
            total_loss     = total_loss + w_he * loss_he.mean()

    return total_loss

# ---- 1-K. DINOv3 ViT-S/16 이미지 encoder ----

print("\n[Model] Load DINOv3 ViT-S/16 backbone")
t0_dino = time.time()

dino_backbone = timm.create_model(
    "vit_small_patch16_dinov3.lvd1689m",
    pretrained=True,
    features_only=True,
    out_indices=[-1],
    img_size=IMG_SIZE,
).to(DEVICE)

print(f"[Model] DINO load time={time.time()-t0_dino:.1f}s")

for p in dino_backbone.parameters():
    p.requires_grad = False

cfg_dino = timm.data.resolve_model_data_config(dino_backbone)
MEAN = cfg_dino["mean"]
STD  = cfg_dino["std"]
img_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

feat_dim = dino_backbone.feature_info[-1]["num_chs"]
print(f"[Model] DINO feature_dim = {feat_dim}")


class ImageEncoderV1(nn.Module):
    def __init__(self, backbone, feat_dim, emb_dim=IMG_EMB_DIM):
        super().__init__()
        self.backbone = backbone
        self.proj     = nn.Linear(feat_dim * 6, emb_dim)

    def forward_features_single(self, x):
        feats = self.backbone(x)[0]
        g     = F.adaptive_avg_pool2d(feats, (1,1)).flatten(1)
        last_cols = feats[:, :, :, -2:]
        l     = last_cols.mean(dim=[2,3])
        h     = torch.cat([g, l], dim=1)
        return h

    def forward(self, x_15m, x_1m, x_15m5):
        h_15m  = self.forward_features_single(x_15m)
        h_1m   = self.forward_features_single(x_1m)
        h_15m5 = self.forward_features_single(x_15m5)
        h_cat  = torch.cat([h_15m, h_1m, h_15m5], dim=1)
        z      = self.proj(h_cat)
        z      = F.normalize(z, dim=1)
        return z


class ImageEncoderV2(nn.Module):
    def __init__(self, backbone, feat_dim, emb_dim=IMG_EMB_DIM, num_heads=None):
        super().__init__()
        self.backbone = backbone
        if num_heads is None:
            num_heads = max(1, feat_dim // 64)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm_q   = nn.LayerNorm(feat_dim)
        self.norm_out = nn.LayerNorm(feat_dim)
        self.proj     = nn.Linear(feat_dim * 4, emb_dim)

    def feats_to_tokens(self, feats):
        B, C, H, W = feats.shape
        return feats.view(B, C, H*W).transpose(1, 2).contiguous()

    def pool_from_feats(self, feats):
        g         = F.adaptive_avg_pool2d(feats, (1,1)).flatten(1)
        last_cols = feats[:, :, :, -2:]
        l         = last_cols.mean(dim=[2,3])
        return torch.cat([g, l], dim=1)

    def forward(self, x_15m_all, x_1m_tail, x_15m_last5):
        feats_15m_all   = self.backbone(x_15m_all)[0]
        feats_1m_tail   = self.backbone(x_1m_tail)[0]
        feats_15m_last5 = self.backbone(x_15m_last5)[0]

        q  = self.feats_to_tokens(feats_15m_last5)
        kv = self.feats_to_tokens(feats_15m_all)

        q_norm       = self.norm_q(q)
        attn_out, _  = self.cross_attn(q_norm, kv, kv)
        fused_tokens = self.norm_out(attn_out + q)

        B, C, H, W = feats_15m_last5.shape
        fused_feats = fused_tokens.transpose(1, 2).contiguous().view(B, C, H, W)

        h_15m = self.pool_from_feats(fused_feats)
        h_1m  = self.pool_from_feats(feats_1m_tail)

        h_cat = torch.cat([h_15m, h_1m], dim=1)
        z     = self.proj(h_cat)
        z     = F.normalize(z, dim=1)
        return z


if IMG_VERSION == 1:
    print("[ImageEncoder] Using Version 1: 15m full + 1m tail + 15m last5 concat")
    img_encoder = ImageEncoderV1(dino_backbone, feat_dim=feat_dim, emb_dim=IMG_EMB_DIM).to(DEVICE)
elif IMG_VERSION == 2:
    print("[ImageEncoder] Using Version 2: cross-attention (15m full K/V, last5 Q) + 1m tail concat")
    img_encoder = ImageEncoderV2(dino_backbone, feat_dim=feat_dim, emb_dim=IMG_EMB_DIM).to(DEVICE)
else:
    raise ValueError("IMG_VERSION must be 1 or 2")

# ---- 1-L. ImgContrastiveBaseDataset ----

class ImgContrastiveBaseDataset(Dataset):
    def __init__(
        self,
        hist_raw_all_15m,
        tail_1m_raw_all,
        indices,
        tf,
        cv_img_15m_all,
        cv_img_1m_all,
        cv_img_15m_last5_all,
        img_size=IMG_SIZE,
    ):
        self.hist_raw_all_15m     = hist_raw_all_15m
        self.tail_1m_raw_all      = tail_1m_raw_all
        self.indices              = indices
        self.tf                   = tf
        self.cv_img_15m_all       = cv_img_15m_all
        self.cv_img_1m_all        = cv_img_1m_all
        self.cv_img_15m_last5_all = cv_img_15m_last5_all
        self.img_size             = img_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i        = self.indices[idx]
        raw_15m  = self.hist_raw_all_15m[i]
        raw_1m   = self.tail_1m_raw_all[i]
        raw_15m5 = raw_15m[-5:]

        img_anchor_15m   = self.cv_img_15m_all[i]
        img_anchor_1m    = self.cv_img_1m_all[i]
        img_anchor_15m5  = self.cv_img_15m_last5_all[i]

        img_pos_15m   = img_anchor_15m.copy()
        img_pos_1m    = img_anchor_1m.copy()
        img_pos_15m5  = img_anchor_15m5.copy()

        # easy neg: time-reverse
        raw_rev_15m   = augment_raw_time_reverse(raw_15m)
        raw_rev_1m    = augment_raw_time_reverse(raw_1m)
        raw_rev_15m5  = augment_raw_time_reverse(raw_15m5)

        # easy neg: price-invert
        raw_inv_15m   = augment_raw_price_invert(raw_15m)
        raw_inv_1m    = augment_raw_price_invert(raw_1m)
        raw_inv_15m5  = augment_raw_price_invert(raw_15m5)

        img_rev_15m   = render_ohlc_cv_from_raw(raw_rev_15m, out_size=self.img_size)
        img_rev_1m    = render_ohlc_cv_from_raw(raw_rev_1m,  out_size=self.img_size)
        img_rev_15m5  = render_ohlc_cv_from_raw_candle_only(raw_rev_15m5, out_size=self.img_size)

        img_inv_15m   = render_ohlc_cv_from_raw(raw_inv_15m, out_size=self.img_size)
        img_inv_1m    = render_ohlc_cv_from_raw(raw_inv_1m,  out_size=self.img_size)
        img_inv_15m5  = render_ohlc_cv_from_raw_candle_only(raw_inv_15m5, out_size=self.img_size)

        # hard negative: tail candle modification
        raw_hard_15m   = augment_raw_hard_negative_tail(raw_15m)
        raw_hard_15m5  = raw_hard_15m[-5:]
        img_hard_15m   = render_ohlc_cv_from_raw(raw_hard_15m, out_size=self.img_size)
        img_hard_1m    = img_anchor_1m.copy()
        img_hard_15m5  = render_ohlc_cv_from_raw_candle_only(raw_hard_15m5, out_size=self.img_size)

        to_t = lambda img: self.tf(Image.fromarray(img))

        xa_15m   = to_t(img_anchor_15m)
        xa_1m    = to_t(img_anchor_1m)
        xa_15m5  = to_t(img_anchor_15m5)

        xp_15m   = to_t(img_pos_15m)
        xp_1m    = to_t(img_pos_1m)
        xp_15m5  = to_t(img_pos_15m5)

        xrev_15m  = to_t(img_rev_15m)
        xrev_1m   = to_t(img_rev_1m)
        xrev_15m5 = to_t(img_rev_15m5)

        xinv_15m  = to_t(img_inv_15m)
        xinv_1m   = to_t(img_inv_1m)
        xinv_15m5 = to_t(img_inv_15m5)

        xhard_15m  = to_t(img_hard_15m)
        xhard_1m   = to_t(img_hard_1m)
        xhard_15m5 = to_t(img_hard_15m5)

        return (
            xa_15m, xa_1m, xa_15m5,
            xp_15m, xp_1m, xp_15m5,
            xrev_15m, xrev_1m, xrev_15m5,
            xinv_15m, xinv_1m, xinv_15m5,
            xhard_15m, xhard_1m, xhard_15m5,
        )


train_ds_img = ImgContrastiveBaseDataset(
    hist_raw_base_all,
    tail_1m_raw_base_all,
    train_idx,
    img_tf,
    cv_img_15m_base_all,
    cv_img_tail1m_base_all,
    cv_img_15m_last5_base_all,
    img_size=IMG_SIZE,
)
val_ds_img = ImgContrastiveBaseDataset(
    hist_raw_base_all,
    tail_1m_raw_base_all,
    val_idx,
    img_tf,
    cv_img_15m_base_all,
    cv_img_tail1m_base_all,
    cv_img_15m_last5_base_all,
    img_size=IMG_SIZE,
)

train_loader_img = DataLoader(
    train_ds_img,
    batch_size=BATCH_SIZE_IMG,
    shuffle=True,
    num_workers=NUM_WORKERS_TRAIN,
    pin_memory=PIN_MEMORY_TRAIN,
)
val_loader_img = DataLoader(
    val_ds_img,
    batch_size=BATCH_SIZE_IMG,
    shuffle=False,
    num_workers=NUM_WORKERS_TRAIN,
    pin_memory=PIN_MEMORY_TRAIN,
)

# ---- 1-M. sim_threshold 추정 ----

class ImgEmbedBaseDataset(Dataset):
    def __init__(self, indices, tf, cv_img_15m_all, cv_img_1m_all, cv_img_15m_last5_all, img_size=IMG_SIZE):
        self.indices              = indices
        self.tf                   = tf
        self.cv_img_15m_all       = cv_img_15m_all
        self.cv_img_1m_all        = cv_img_1m_all
        self.cv_img_15m_last5_all = cv_img_15m_last5_all
        self.img_size             = img_size

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i        = self.indices[idx]
        img_15m  = self.cv_img_15m_all[i]
        img_1m   = self.cv_img_1m_all[i]
        img_15m5 = self.cv_img_15m_last5_all[i]
        to_t     = lambda img: self.tf(Image.fromarray(img))
        return to_t(img_15m), to_t(img_1m), to_t(img_15m5)


@torch.no_grad()
def compute_img_embeddings_base(
    model,
    indices,
    batch_size=128,
    cv_img_15m_all=None,
    cv_img_1m_all=None,
    cv_img_15m_last5_all=None,
    img_size=IMG_SIZE,
):
    ds = ImgEmbedBaseDataset(
        indices, img_tf,
        cv_img_15m_all, cv_img_1m_all, cv_img_15m_last5_all,
        img_size=img_size,
    )
    dl   = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    embs = []
    t0   = time.time()
    pbar = tqdm(dl, desc="[Embed Img base]", dynamic_ncols=True)
    for x_15m, x_1m, x_15m5 in pbar:
        x_15m  = x_15m.to(DEVICE, non_blocking=True)
        x_1m   = x_1m.to(DEVICE, non_blocking=True)
        x_15m5 = x_15m5.to(DEVICE, non_blocking=True)
        z      = model(x_15m, x_1m, x_15m5)
        embs.append(z.detach().cpu())
    print(f"[Embed Img base] time={time.time()-t0:.1f}s")
    return torch.cat(embs, dim=0)


@torch.no_grad()
def cosine_sim_matrix(query_emb, mem_emb):
    q   = query_emb.to(DEVICE)
    m   = mem_emb.to(DEVICE)
    sim = q @ m.T
    return sim.cpu()


def estimate_sim_threshold(mem_emb, qry_emb, topk=3, max_queries=256):
    Nq = qry_emb.size(0)
    if Nq == 0:
        return 0.9
    idx   = np.arange(Nq)
    np.random.shuffle(idx)
    use_q = idx[:min(max_queries, Nq)]

    sims_all = []
    for qi in use_q:
        q    = qry_emb[qi:qi+1]
        sims = cosine_sim_matrix(q, mem_emb)[0].numpy()
        k    = min(topk, len(sims))
        top_idx  = np.argpartition(-sims, k-1)[:k]
        top_vals = sims[top_idx]
        sims_all.extend(top_vals.tolist())

    thr = float(np.mean(sims_all)) if len(sims_all) > 0 else 0.9
    print(f"[SimThresh] estimated sim threshold (top{topk} mean, {len(use_q)} queries) = {thr:.4f}")
    return thr


print("\n[Pre-ImgTrain] 초기 Image encoder로 sim_threshold 추정")
mem_img_emb_pre = compute_img_embeddings_base(
    img_encoder, mem_idx, batch_size=128,
    cv_img_15m_all=cv_img_15m_base_all,
    cv_img_1m_all=cv_img_tail1m_base_all,
    cv_img_15m_last5_all=cv_img_15m_last5_base_all,
    img_size=IMG_SIZE,
)
qry_img_emb_pre = compute_img_embeddings_base(
    img_encoder, qry_idx, batch_size=128,
    cv_img_15m_all=cv_img_15m_base_all,
    cv_img_1m_all=cv_img_tail1m_base_all,
    cv_img_15m_last5_all=cv_img_15m_last5_base_all,
    img_size=IMG_SIZE,
)
mem_img_emb_pre = F.normalize(mem_img_emb_pre, dim=1)
qry_img_emb_pre = F.normalize(qry_img_emb_pre, dim=1)

SIM_THRESHOLD = estimate_sim_threshold(mem_img_emb_pre, qry_img_emb_pre, topk=3, max_queries=256)

# ---- 1-N. 학습 루프 (train/val + early stopping) ----

def train_img_encoder_contrastive(
    model,
    train_loader,
    val_loader,
    n_epochs,
    patience,
    lr=1e-3,
    wd=1e-4,
    tau=0.2,
    sim_threshold=None,
):
    optimizer        = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_val_loss    = float("inf")
    best_state       = None
    epochs_no_improve= 0
    t0_total         = time.time()

    for epoch in range(1, n_epochs+1):
        t0_epoch   = time.time()
        model.train()
        tot_loss   = 0.0
        tot_batches= 0

        pbar_train = tqdm(train_loader, desc=f"[IMG Train] Epoch {epoch:02d}", dynamic_ncols=True)
        for batch in pbar_train:
            (
                xa_15m, xa_1m, xa_15m5,
                xp_15m, xp_1m, xp_15m5,
                xrev_15m, xrev_1m, xrev_15m5,
                xinv_15m, xinv_1m, xinv_15m5,
                xhard_15m, xhard_1m, xhard_15m5,
            ) = batch

            xa_15m    = xa_15m.to(DEVICE, non_blocking=True)
            xa_1m     = xa_1m.to(DEVICE, non_blocking=True)
            xa_15m5   = xa_15m5.to(DEVICE, non_blocking=True)
            xp_15m    = xp_15m.to(DEVICE, non_blocking=True)
            xp_1m     = xp_1m.to(DEVICE, non_blocking=True)
            xp_15m5   = xp_15m5.to(DEVICE, non_blocking=True)
            xrev_15m  = xrev_15m.to(DEVICE, non_blocking=True)
            xrev_1m   = xrev_1m.to(DEVICE, non_blocking=True)
            xrev_15m5 = xrev_15m5.to(DEVICE, non_blocking=True)
            xinv_15m  = xinv_15m.to(DEVICE, non_blocking=True)
            xinv_1m   = xinv_1m.to(DEVICE, non_blocking=True)
            xinv_15m5 = xinv_15m5.to(DEVICE, non_blocking=True)
            xhard_15m = xhard_15m.to(DEVICE, non_blocking=True)
            xhard_1m  = xhard_1m.to(DEVICE, non_blocking=True)
            xhard_15m5= xhard_15m5.to(DEVICE, non_blocking=True)

            za    = model(xa_15m,   xa_1m,   xa_15m5)
            zp    = model(xp_15m,   xp_1m,   xp_15m5)
            zrev  = model(xrev_15m, xrev_1m, xrev_15m5)
            zinv  = model(xinv_15m, xinv_1m, xinv_15m5)
            zhard = model(xhard_15m, xhard_1m, xhard_15m5)

            z_easy = torch.cat([zrev, zinv], dim=0)

            loss = contrastive_loss_with_negs(
                za, zp,
                z_easy_neg=z_easy,
                z_hard_neg=zhard,
                tau=tau,
                sim_threshold=sim_threshold,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tot_loss   += loss.item()
            tot_batches+= 1
            pbar_train.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = tot_loss / max(1, tot_batches)

        model.eval()
        val_loss    = 0.0
        val_batches = 0
        pbar_val    = tqdm(val_loader, desc=f"[IMG Val]   Epoch {epoch:02d}", dynamic_ncols=True)
        with torch.no_grad():
            for batch in pbar_val:
                (
                    xa_15m, xa_1m, xa_15m5,
                    xp_15m, xp_1m, xp_15m5,
                    xrev_15m, xrev_1m, xrev_15m5,
                    xinv_15m, xinv_1m, xinv_15m5,
                    xhard_15m, xhard_1m, xhard_15m5,
                ) = batch

                xa_15m    = xa_15m.to(DEVICE, non_blocking=True)
                xa_1m     = xa_1m.to(DEVICE, non_blocking=True)
                xa_15m5   = xa_15m5.to(DEVICE, non_blocking=True)
                xp_15m    = xp_15m.to(DEVICE, non_blocking=True)
                xp_1m     = xp_1m.to(DEVICE, non_blocking=True)
                xp_15m5   = xp_15m5.to(DEVICE, non_blocking=True)
                xrev_15m  = xrev_15m.to(DEVICE, non_blocking=True)
                xrev_1m   = xrev_1m.to(DEVICE, non_blocking=True)
                xrev_15m5 = xrev_15m5.to(DEVICE, non_blocking=True)
                xinv_15m  = xinv_15m.to(DEVICE, non_blocking=True)
                xinv_1m   = xinv_1m.to(DEVICE, non_blocking=True)
                xinv_15m5 = xinv_15m5.to(DEVICE, non_blocking=True)
                xhard_15m = xhard_15m.to(DEVICE, non_blocking=True)
                xhard_1m  = xhard_1m.to(DEVICE, non_blocking=True)
                xhard_15m5= xhard_15m5.to(DEVICE, non_blocking=True)

                za    = model(xa_15m,   xa_1m,   xa_15m5)
                zp    = model(xp_15m,   xp_1m,   xp_15m5)
                zrev  = model(xrev_15m, xrev_1m, xrev_15m5)
                zinv  = model(xinv_15m, xinv_1m, xinv_15m5)
                zhard = model(xhard_15m, xhard_1m, xhard_15m5)

                z_easy = torch.cat([zrev, zinv], dim=0)

                loss = contrastive_loss_with_negs(
                    za, zp,
                    z_easy_neg=z_easy,
                    z_hard_neg=zhard,
                    tau=tau,
                    sim_threshold=sim_threshold,
                )

                val_loss    += loss.item()
                val_batches += 1
                pbar_val.set_postfix({"val_loss": f"{loss.item():.4f}"})

        val_loss   = val_loss / max(1, val_batches)
        epoch_time = time.time() - t0_epoch
        print(f"[IMG Epoch {epoch:02d}] train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | time={epoch_time:.1f}s")

        if val_loss < best_val_loss - 1e-4:
            best_val_loss     = val_loss
            best_state        = model.state_dict()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"[IMG] Early stopping at epoch {epoch}")
                break

    total_time = time.time() - t0_total
    print(f"=> [IMG] Best val_loss={best_val_loss:.4f} | total_time={total_time/60:.1f}min")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


print(f"\n[Train] Image encoder (v{IMG_VERSION}, HRMS + hard neg, {N_EPOCHS_IMG} epochs, patience={PATIENCE})")
img_encoder = train_img_encoder_contrastive(
    img_encoder,
    train_loader_img,
    val_loader_img,
    n_epochs=N_EPOCHS_IMG,
    patience=PATIENCE,
    lr=1e-3,
    wd=1e-4,
    tau=0.2,
    sim_threshold=SIM_THRESHOLD,
)

# ---- 학습된 DINO best weight 저장 ----
os.makedirs(os.path.dirname(DINO_BEST_WEIGHTS_PATH), exist_ok=True)
torch.save(img_encoder.state_dict(), DINO_BEST_WEIGHTS_PATH)
print(f"[Save] Best Stage1 DINO weights saved to: {DINO_BEST_WEIGHTS_PATH}")


# ############################################################
# Step 2: stride=1 Embed 윈도우 임베딩 → npz 저장
# ############################################################

print("\n" + "="*60)
print(" Step 2: stride=1 Embed 윈도우 임베딩 → npz 저장")
print("="*60)

# ---- 2-A. Embed 윈도우 구축 (Top10 + stride=1) ----

def build_hist_future_dataset_filtered_embed(
    zip_path,
    file_list,
    top10_by_date,
    hist_len=HIST_LEN,
    fut_len=FUT_LEN,
    stride=STRIDE_EMBED,
    max_windows=None,
):
    need  = hist_len + fut_len

    hist_raw_list = []
    fut_raw_list  = []
    fut_ret_list  = []
    tail_1m_list  = []

    meta_symbol_list   = []
    meta_file_list     = []
    meta_hist_start_ms = []
    meta_hist_end_ms   = []

    t0   = time.time()
    total_target = max_windows if max_windows is not None else "ALL"
    pbar = tqdm(file_list, desc=f"[BuildEmbed stride={stride} max={total_target}]", dynamic_ncols=True)

    for fname in pbar:
        if (max_windows is not None) and (len(hist_raw_list) >= max_windows):
            break

        base_symbol = os.path.basename(fname).replace(".csv", "")
        res = GLOBAL_OHLCV_CACHE.get_df(fname)
        if res is None:
            continue
        df_15, df_1m_bb = res
        if len(df_15) < need:
            continue

        cols = ["open","high","low","close","volume","bb_mid","bb_upper","bb_lower"]
        vals_15 = df_15[cols].to_numpy(dtype=np.float32)
        idx_15  = df_15.index
        dates_15= idx_15.date

        max_start = len(df_15) - need
        start_idx = 0

        while start_idx <= max_start:
            if (max_windows is not None) and (len(hist_raw_list) >= max_windows):
                break

            end_hist_idx = start_idx + hist_len - 1

            hist_date = dates_15[end_hist_idx]
            if base_symbol not in top10_by_date.get(hist_date, set()):
                start_idx += stride
                continue

            hist_raw = vals_15[start_idx : start_idx + hist_len]
            fut_raw  = vals_15[start_idx + hist_len : start_idx + hist_len + fut_len]

            c0 = float(hist_raw[-1, 3])
            c1 = float(fut_raw[-1, 3])
            if c0 <= 0:
                start_idx += stride
                continue
            r = (c1 / c0) - 1.0

            hist_end_ts   = idx_15[end_hist_idx]
            hist_start_ts = idx_15[start_idx]

            tail_start    = hist_end_ts
            tail_end_excl = hist_end_ts + pd.Timedelta(minutes=15)
            tail_end_incl = tail_end_excl - pd.Timedelta(milliseconds=1)

            tail_df = df_1m_bb.loc[tail_start:tail_end_incl]
            if tail_df.empty:
                start_idx += stride
                continue

            if len(tail_df) >= TAIL_1M_LEN:
                tail_df = tail_df.iloc[-TAIL_1M_LEN:]
            else:
                pad_n   = TAIL_1M_LEN - len(tail_df)
                last_row= tail_df.iloc[-1:]
                pad_df  = pd.concat([last_row] * pad_n)
                tail_df = pd.concat([tail_df, pad_df])

            tail_raw = tail_df[cols].to_numpy(dtype=np.float32)

            hist_raw_list.append(hist_raw)
            fut_raw_list.append(fut_raw)
            fut_ret_list.append(r)
            tail_1m_list.append(tail_raw)

            meta_symbol_list.append(base_symbol)
            meta_file_list.append(fname)
            meta_hist_start_ms.append(int(hist_start_ts.value // 10**6))
            meta_hist_end_ms.append(int(hist_end_ts.value   // 10**6))

            start_idx += stride

    elapsed = time.time() - t0
    N       = len(hist_raw_list)
    print(f"[Embed stride={stride}] N={N} windows | elapsed={elapsed:.1f}s | avg={elapsed/max(1,N):.4f}s/sample")

    if N == 0:
        raise RuntimeError("Embed 윈도우가 하나도 생성되지 않았습니다.")

    hist_raw_all    = np.stack(hist_raw_list, axis=0).astype(np.float32)
    fut_raw_all     = np.stack(fut_raw_list,  axis=0).astype(np.float32)
    fut_ret_all     = np.array(fut_ret_list,  dtype=np.float32)
    tail_1m_raw_all = np.stack(tail_1m_list,  axis=0).astype(np.float32)

    meta_all = {
        "symbol":       np.array(meta_symbol_list),
        "file_name":    np.array(meta_file_list),
        "hist_start_ms":np.array(meta_hist_start_ms, dtype=np.int64),
        "hist_end_ms":  np.array(meta_hist_end_ms,   dtype=np.int64),
    }
    return hist_raw_all, fut_raw_all, fut_ret_all, tail_1m_raw_all, meta_all


print("\n[Build-Embed] Top10 + stride_embed 기반 임베딩용 윈도우 구축")
hist_raw_embed_all, fut_raw_embed_all, fut_ret_embed_all, tail_1m_raw_embed_all, meta_embed = build_hist_future_dataset_filtered_embed(
    zip_path,
    file_list_all,
    top10_by_date,
    hist_len=HIST_LEN,
    fut_len=FUT_LEN,
    stride=STRIDE_EMBED,
    max_windows=None,
)
N_EMBED_ALL = len(hist_raw_embed_all)
print(f"[EmbedData] N_EMBED_ALL={N_EMBED_ALL}, hist shape={hist_raw_embed_all.shape}, fut shape={fut_raw_embed_all.shape}")
print(f"[EmbedData] tail_1m_raw_embed_all shape = {tail_1m_raw_embed_all.shape}")

# ---- 2-B. Volume feature (vol_z) 계산 (Embed) ----

print("\n[Volume-Embed] vol_z 계산")
vol_seq_embed_all = np.zeros((N_EMBED_ALL, HIST_LEN), dtype=np.float32)
t0_vol_e = time.time()
for i in tqdm(range(N_EMBED_ALL), desc="[Volume seq embed]", dynamic_ncols=True):
    seq_feats, _, _ = compute_ts_features_from_raw(hist_raw_embed_all[i])
    vol_seq = seq_feats[:, VOL_FEAT_IDX]
    vol_seq_embed_all[i] = vol_seq.astype(np.float32)
print(f"[Volume-Embed] vol_seq_embed_all shape = {vol_seq_embed_all.shape}, time={time.time()-t0_vol_e:.1f}s")

# ---- 2-C. On-the-fly 렌더링 기반 이미지 임베딩 계산 ----

class ImgEmbedEmbedDataset(Dataset):
    def __init__(self, hist_raw_all, tail_1m_raw_all, tf, img_size=IMG_SIZE):
        self.hist_raw_all     = hist_raw_all
        self.tail_1m_raw_all  = tail_1m_raw_all
        self.tf               = tf
        self.img_size         = img_size

    def __len__(self):
        return len(self.hist_raw_all)

    def __getitem__(self, idx):
        raw_15m  = self.hist_raw_all[idx]
        raw_1m   = self.tail_1m_raw_all[idx]
        raw_15m5 = raw_15m[-5:]

        img_15m  = render_ohlc_cv_from_raw(raw_15m,  out_size=self.img_size)
        img_1m   = render_ohlc_cv_from_raw(raw_1m,   out_size=self.img_size)
        img_15m5 = render_ohlc_cv_from_raw_candle_only(raw_15m5, out_size=self.img_size)

        to_t = lambda img: self.tf(Image.fromarray(img))
        return to_t(img_15m), to_t(img_1m), to_t(img_15m5)


@torch.no_grad()
def compute_img_embeddings_embed(
    model,
    hist_raw_all,
    tail_1m_raw_all,
    batch_size=128,
    img_size=IMG_SIZE,
):
    ds = ImgEmbedEmbedDataset(hist_raw_all, tail_1m_raw_all, img_tf, img_size=img_size)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    embs = []
    t0   = time.time()
    pbar = tqdm(dl, desc="[Embed Img embed(all)]", dynamic_ncols=True)
    for x_15m, x_1m, x_15m5 in pbar:
        x_15m  = x_15m.to(DEVICE, non_blocking=True)
        x_1m   = x_1m.to(DEVICE, non_blocking=True)
        x_15m5 = x_15m5.to(DEVICE, non_blocking=True)
        z      = model(x_15m, x_1m, x_15m5)
        embs.append(z.detach().cpu())
    print(f"[Embed Img embed(all)] time={time.time()-t0:.1f}s")
    return torch.cat(embs, dim=0)


print("\n[Stage1-Embed] 임베딩 계산 시작")
img_encoder.eval()

embed_img_emb = compute_img_embeddings_embed(
    img_encoder,
    hist_raw_embed_all,
    tail_1m_raw_embed_all,
    batch_size=128,
    img_size=IMG_SIZE,
)
embed_img_emb = F.normalize(embed_img_emb, dim=1).cpu().numpy().astype(np.float32)
print(f"[Embed] embed_img_emb shape = {embed_img_emb.shape}")

# ---- 2-D. Embed npz/meta 저장 ----

os.makedirs(os.path.dirname(EMBED_OUTPUT_NPZ), exist_ok=True)

np.savez_compressed(
    EMBED_OUTPUT_NPZ,
    img_emb=embed_img_emb,
    hist_raw=hist_raw_embed_all,
    fut_raw=fut_raw_embed_all,
    fut_ret=fut_ret_embed_all,
    tail_1m_raw=tail_1m_raw_embed_all,
    vol_seq=vol_seq_embed_all,
    symbol=meta_embed["symbol"],
    file_name=meta_embed["file_name"],
    hist_start_ms=meta_embed["hist_start_ms"],
    hist_end_ms=meta_embed["hist_end_ms"],
)
print(f"[SAVE] Stage1 임베딩 npz 저장: {EMBED_OUTPUT_NPZ}")

meta_df_embed = pd.DataFrame({
    "symbol":        meta_embed["symbol"],
    "file_name":     meta_embed["file_name"],
    "hist_start_ms": meta_embed["hist_start_ms"],
    "hist_end_ms":   meta_embed["hist_end_ms"],
    "fut_ret":       fut_ret_embed_all,
})
meta_df_embed.to_csv(META_OUTPUT_CSV, index=False)
print(f"[SAVE] Stage1 메타데이터 csv 저장: {META_OUTPUT_CSV}")


# ############################################################
# Step 3: Faiss IndexFlatIP → .index 저장
# ############################################################

print("\n" + "="*60)
print(" Step 3: Faiss IndexFlatIP → .index 저장")
print("="*60)

# L2 정규화 (cosine similarity = dot product)
emb = embed_img_emb.astype(np.float32)
norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
emb = emb / norms

d = emb.shape[1]
print(f"[Faiss] Build IndexFlatIP (exact KNN) for d={d}, N={N_EMBED_ALL}")

t0_faiss = time.time()
index = faiss.IndexFlatIP(d)
index.add(emb)
print(f"[Faiss] index.is_trained={index.is_trained}, ntotal={index.ntotal}")
print(f"[Faiss] 인덱스 생성 완료. 걸린시간={time.time()-t0_faiss:.1f}s")

faiss.write_index(index, FAISS_INDEX_PATH)
print(f"[Faiss] Saved index to: {FAISS_INDEX_PATH}")


# ############################################################
# Done
# ############################################################

print("\n" + "="*60)
print(" Part 1 파이프라인 완료!")
print("="*60)
print(f"  통합 zip:     {MERGED_ZIP_OUTPUT_PATH}")
print(f"  DINO weight:  {DINO_BEST_WEIGHTS_PATH}")
print(f"  Embed npz:    {EMBED_OUTPUT_NPZ}")
print(f"  Embed meta:   {META_OUTPUT_CSV}")
print(f"  Faiss index:  {FAISS_INDEX_PATH}")
