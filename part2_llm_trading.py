# This code does not redistribute any market data.
# Users must collect their own data from the Binance API.
# ============================================================
# Stage2: 멀티 LLM 트레이딩 백테스팅 (v8 Unified - Single LLM Pipeline)
# ★★★ v7 Enhanced 기반 통합 버전 ★★★
#
# ★★★ 핵심 변경사항 (v8 Unified) ★★★
# - v7 기반: 다양한 타임프레임 지원, 동적 샘플링, 백테스팅 엔진
# - 통합: LLM1(리랭킹) + LLM2(트레이딩) → 단일 LLM (CoT 통합)
# - 각 DINO 모드당 Top3 추출 → 총 9개 후보 → LLM이 직접 3개 선정 + 트레이딩 결정
# - 불확실성 평가를 LLM 내부 CoT로 수행
#
# ★★★ v8 MTF 추가 변경사항 ★★★
# - 멀티타임프레임 컨텍스트: lower/upper/daily 타임프레임 10캔들 제공
# - 최신 액션 피드백: 가장 최근 트레이딩 결정 결과를 동적 예시에 추가
#
# ★★★ v8 MTF Bugfix ★★★
# - 수정1: prev_exec_price 누적평가 버그 → 항상 current_open 사용
# - 수정2: MTF 추출 기준 시각 → decision_ts (봉 종료 시각) 사용
# - 수정3: extract_mtf_context() → 닫힌 봉만 + 부분봉(1m 집계) 미래누설 방지
#
# ★★★ 설정 방법 ★★★
# - TIMEFRAME_MIN: 15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440 중 선택
# - TRADE_MODE: 1 (즉시 반전) 또는 2 (청산 후 확인 진입)
# - LLM_MODE_TRADE: 트레이딩용 LLM (5=glm)
# - TOPK_PER_MODE: 각 DINO 모드당 후보 수 (3)
# - FINAL_TOPK: LLM이 최종 선택하는 개수 (3)
# ============================================================
import sys, subprocess, importlib
def _ensure(pkg, import_name=None):
    try:
        importlib.import_module(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
_ensure("faiss-cpu", "faiss")
_ensure("timm")
_ensure("torchvision", "torchvision")
_ensure("pandas", "pandas")
_ensure("numpy", "numpy")
_ensure("tqdm", "tqdm")
_ensure("Pillow", "PIL")
_ensure("opencv-python", "cv2")
_ensure("transformers")
_ensure("accelerate")
_ensure("bitsandbytes")
_ensure("matplotlib")
_ensure("requests")
import os, json, time, zipfile, random
from google.colab import drive
drive.mount('/content/drive')
# !pip install -q faiss-cpu timm torchvision opencv-python transformers accelerate bitsandbytes matplotlib requests tqdm
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms
from PIL import Image
import cv2
import faiss
import requests
# ============================================================
# 설정값 (★ 티커, 모드, 타임프레임 등 변경 시 여기만 수정 ★)
# ============================================================
TICKER = "SAND"  # ★ 여기서 티커 변경 ★
# --- ★★★ 타임프레임 설정 (분 단위) ★★★ ---
TIMEFRAME_MIN = 60  # ★ 여기서 타임프레임 변경 ★
# ★★★ Stage1은 15분봉으로 학습됨 ★★★
STAGE1_TIMEFRAME_MIN = 15
TRADE_MODE = 2  # ★ 모드 변경 (1 또는 2) ★
# --- ★★★ TopK 설정 (v8 Unified) ★★★ ---
TOPK_PER_MODE = 5              # 각 DINO 모드당 후보 수
FINAL_TOPK = 3                 # LLM이 최종 선택하는 개수
NUM_DINO_MODES = 3             # DINO 모드 개수
TOTAL_TOPK_CANDIDATES = TOPK_PER_MODE * NUM_DINO_MODES  # 9개
# --- ★★★ LLM 모델 모드 설정 (단일 LLM) ★★★ ---
LLM_MODE_TRADE = 5  # ★ 트레이딩용 LLM 모드 (5=glm) ★
# --- ★★★ 멀티타임프레임 설정 (v8 MTF) ★★★ ---
MTF_CANDLE_COUNT = 10  # 각 추가 타임프레임에서 제공할 캔들 수
# --- ★★★ 최근 액션 피드백 개수 설정 (v8 패치) ★★★ ---
RECENT_CASE_COUNT = 3   # 최근 액션 3개까지 프롬프트에 넣기 (1이면 기존과 동일)
# ★★★ 3개 DINO 피처 가중치 프리셋 ★★★
DINO_WEIGHT_PRESETS = {
    1: {"name": "equal", "main": 1.0, "tail": 1.0, "last5": 1.0, "desc": "동일 가중치"},
    2: {"name": "trend_focus", "main": 1.5, "tail": 1.0, "last5": 0.5, "desc": "트렌드 중시"},
    3: {"name": "tail_focus", "main": 0.8, "tail": 1.5, "last5": 0.7, "desc": "중간트렌드 중시"},
}
# ★★★ LLM 모델 프리셋 (glm만 유지) ★★★
LLM_MODEL_ZOO = {
    5: {
        "name": "GLM-4-32B-0414-unsloth-bnb-4bit",
        "model_id": "unsloth/GLM-4-32B-0414-unsloth-bnb-4bit",
        "short_name": "glm4_32b_4bit",
        "kind": "causal_lm",
        "use_system_prompt": True,
        "gen_kwargs": {"do_sample": False},
        "description": "GLM-4 32B 0414 (Unsloth 4-bit)"
    },
}
# LLM 모드 검증
if LLM_MODE_TRADE not in LLM_MODEL_ZOO:
    raise ValueError(f"[ERROR] LLM_MODE_TRADE는 {list(LLM_MODEL_ZOO.keys())} 중 하나여야 합니다. (현재: {LLM_MODE_TRADE})")
CURRENT_LLM_CONFIG_TRADE = LLM_MODEL_ZOO[LLM_MODE_TRADE]
LLM_SHORT_NAME_TRADE = CURRENT_LLM_CONFIG_TRADE["short_name"]
# 파일 경로
MERGED_ZIP_PATH = "/content/drive/MyDrive/crypto_futures_1m_merged_20251201.zip"
DINO_WEIGHTS_PATH = "/content/drive/MyDrive/dino_stage1_v1_best.pth"
EMBED_NPZ_PATH = "/content/drive/MyDrive/crypto_futures_stage1_embed_v1.npz"
FAISS_INDEX_PATH = "/content/drive/MyDrive/crypto_futures_stage1_embed_flatip.index"
OOS_1M_CSV_PATH = f"/content/drive/MyDrive/_oos_ccxt_1m_cache_top30_0124update/{TICKER}USDT_1m.csv"
# 설정
IMG_SIZE, IMG_EMB_DIM = 256, 256
HIST_LEN, PREV_HIST_LEN, FUT_LEN = 10, 50, 10
TAIL_DECOMPOSE_LEN = 15
TOPK = FINAL_TOPK
INITIAL_CAPITAL = 10_000_000
TAKER_FEE_RATE = 0.0004
LEVERAGE = 1
PRINT_LLM_RESPONSE = True
PRINT_FULL_PROMPT = False
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ============================================================
# 타임프레임 유틸리티 함수
# ============================================================


def infer_price_decimals(values) -> int:
    """
    가격 스케일에 따라 표시 소수 자릿수를 자동 결정.
    0.x/0.0x 구간에서 정보가 죽지 않게 충분히 확보.
    """
    import numpy as _np
    v = _np.asarray(values, dtype=float).reshape(-1)
    v = v[_np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return 6

    p = float(_np.median(v))

    if p >= 1000: return 2
    if p >= 100:  return 2
    if p >= 10:   return 3
    if p >= 1:    return 4
    if p >= 0.1:  return 5
    if p >= 0.01: return 6
    return 8


def fmt_price(x: float, decimals: int) -> str:
    """콤마 없이 가격 문자열만."""
    try:
        return f"{float(x):.{int(decimals)}f}"
    except Exception:
        return str(x)




def validate_timeframe(timeframe_min: int) -> Tuple[bool, str]:
    MIN_TIMEFRAME, MAX_TIMEFRAME = 15, 1440
    if timeframe_min < MIN_TIMEFRAME:
        return False, f"타임프레임이 너무 작습니다."
    if timeframe_min > MAX_TIMEFRAME:
        return False, f"타임프레임이 너무 큽니다."
    if timeframe_min % 15 != 0:
        return False, f"타임프레임은 15로 나누어 떨어져야 합니다."
    return True, "OK"
def get_decompose_interval(timeframe_min: int) -> int:
    return timeframe_min // TAIL_DECOMPOSE_LEN
def get_timeframe_label(timeframe_min: int) -> str:
    if timeframe_min < 60:
        return f"{timeframe_min}min"
    elif timeframe_min < 1440:
        hours, mins = timeframe_min // 60, timeframe_min % 60
        return f"{hours}h" if mins == 0 else f"{hours}h{mins}m"
    else:
        days = timeframe_min // 1440
        hours = (timeframe_min % 1440) // 60
        return f"{days}d" if hours == 0 else f"{days}d{hours}h"
def get_resample_rule(timeframe_min: int) -> str:
    if timeframe_min < 60:
        return f"{timeframe_min}min"
    elif timeframe_min < 1440:
        return f"{timeframe_min // 60}h" if timeframe_min % 60 == 0 else f"{timeframe_min}min"
    else:
        return f"{timeframe_min // 1440}D" if timeframe_min % 1440 == 0 else f"{timeframe_min}min"
def format_duration(minutes: int) -> str:
    if minutes < 60:
        return f"{minutes}min"
    elif minutes < 1440:
        hours, mins = minutes // 60, minutes % 60
        return f"{hours}h" if mins == 0 else f"{hours}h{mins}m"
    else:
        days, hours = minutes // 1440, (minutes % 1440) // 60
        return f"{days}d" if hours == 0 else f"{days}d{hours}h"
is_valid, error_msg = validate_timeframe(TIMEFRAME_MIN)
if not is_valid:
    raise ValueError(f"[ERROR] 타임프레임 검증 실패: {error_msg}")
DECOMPOSE_INTERVAL_MIN = get_decompose_interval(TIMEFRAME_MIN)
TIMEFRAME_LABEL = get_timeframe_label(TIMEFRAME_MIN)
STAGE1_TIMEFRAME_LABEL = get_timeframe_label(STAGE1_TIMEFRAME_MIN)
RESAMPLE_RULE = get_resample_rule(TIMEFRAME_MIN)
# ============================================================
# ★★★ 멀티타임프레임 세트 결정 (v8 MTF 추가) ★★★
# ============================================================
def get_multi_timeframe_set(trading_tf_min: int) -> Dict[str, int]:
    """
    트레이딩 타임프레임 기준으로 멀티타임프레임 세트 결정
    - lower: trading_tf / 4 (최소 15분)
    - upper: trading_tf * 4 (최대 1440분)
    - daily: 1440 (항상 제공, 자기 자신이 아닌 경우)
    예: 60분 → lower=15, upper=240, daily=1440
    """
    result = {}
    # Lower: trading_tf / 4
    lower = trading_tf_min // 4
    if lower >= 15 and lower != trading_tf_min:
        # 15분 배수로 맞춤
        lower = max(15, (lower // 15) * 15)
        if lower != trading_tf_min:
            result['lower'] = lower
    # Upper: trading_tf * 4
    upper = trading_tf_min * 4
    if upper <= 1440 and upper != trading_tf_min:
        result['upper'] = upper
    # Daily: 항상 제공 (자기 자신이 아닌 경우, upper와 중복 아닌 경우)
    if trading_tf_min != 1440:
        if 'upper' not in result or result['upper'] != 1440:
            result['daily'] = 1440
        elif result.get('upper') == 1440:
            # upper가 이미 1440이면 daily는 별도 추가하지 않음 (upper로 이미 커버)
            pass
    return result
MTF_SET = get_multi_timeframe_set(TIMEFRAME_MIN)
# MTF 라벨 생성
MTF_LABELS = {}
for mtf_key, mtf_min in MTF_SET.items():
    MTF_LABELS[mtf_key] = get_timeframe_label(mtf_min)
print(f"\n[MTF] 멀티타임프레임 세트:")
for mtf_key, mtf_min in MTF_SET.items():
    print(f"  - {mtf_key}: {get_timeframe_label(mtf_min)} ({mtf_min}분)")
BACKTEST_RESULT_DIR = f"/content/drive/MyDrive/stage2_backtest_results/{TICKER}_{LLM_SHORT_NAME_TRADE}_{TIMEFRAME_MIN}min_v8"
os.makedirs(BACKTEST_RESULT_DIR, exist_ok=True)
print(f"DEVICE: {DEVICE}")
print(f"TARGET TICKER: {TICKER}")
print(f"{'='*60}")
print(f"★★★ v8 Unified 설정 ★★★")
print(f"  - TIMEFRAME: {TIMEFRAME_LABEL} ({TIMEFRAME_MIN}분)")
print(f"  - TopK: TOPK_PER_MODE={TOPK_PER_MODE}, TOTAL={TOTAL_TOPK_CANDIDATES}, FINAL={FINAL_TOPK}")
print(f"  - LLM Trade (Unified): {LLM_MODE_TRADE} ({CURRENT_LLM_CONFIG_TRADE['name']})")
print(f"  - MTF: {', '.join([f'{k}={get_timeframe_label(v)}' for k,v in MTF_SET.items()])}")
print(f"  - RECENT_CASE_COUNT: {RECENT_CASE_COUNT}")
print(f"{'='*60}")
# ============================================================
# Stage1 데이터 로드 (메타데이터 포함)
# ============================================================
print("\n[Load] Stage1 Embed NPZ 로드...")
t0 = time.time()
embed_npz = np.load(EMBED_NPZ_PATH, allow_pickle=True)
img_emb_stage1 = embed_npz["img_emb"]
hist_raw_stage1 = embed_npz["hist_raw"]
fut_raw_stage1 = embed_npz["fut_raw"]
fut_ret_stage1 = embed_npz["fut_ret"]
file_name_stage1 = embed_npz["file_name"]
hist_start_ms_stage1 = embed_npz["hist_start_ms"]
hist_end_ms_stage1 = embed_npz["hist_end_ms"]
N_EMBED = len(img_emb_stage1)
print(f"  - N_EMBED = {N_EMBED:,}, 로드 시간: {time.time()-t0:.1f}s")
print("\n[Load] Faiss Index 로드...")
t0 = time.time()
faiss_index = faiss.read_index(FAISS_INDEX_PATH)
print(f"  - ntotal = {faiss_index.ntotal:,}, 로드 시간: {time.time()-t0:.1f}s")
# ============================================================
# 원본 데이터 캐시 시스템
# ============================================================
_original_data_cache: Dict[str, pd.DataFrame] = {}
def load_original_data_from_zip(file_name: str, zip_path: str = MERGED_ZIP_PATH) -> Optional[pd.DataFrame]:
    if isinstance(file_name, bytes):
        file_name = file_name.decode('utf-8')
    cache_key = file_name
    if cache_key in _original_data_cache:
        return _original_data_cache[cache_key]
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            file_list = zf.namelist()
            target_file = None
            for f in file_list:
                if file_name in f or f.endswith(file_name):
                    target_file = f
                    break
            if target_file is None:
                return None
            with zf.open(target_file) as f:
                df_1m = pd.read_csv(f)
        df_1m = df_1m.drop_duplicates(subset=["d"]).sort_values("d").reset_index(drop=True)
        df_1m["timestamp"] = pd.to_datetime(df_1m["d"], unit="ms", utc=True)
        df_1m = df_1m.set_index("timestamp").sort_index()
        df_15m = df_1m.resample("15min", label="left", closed="left").agg({
            "o": "first", "h": "max", "l": "min", "c": "last", "v": "sum", "d": "first"
        }).dropna()
        df_15m = df_15m.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
        mid = df_15m["close"].rolling(20).mean()
        std = df_15m["close"].rolling(20).std()
        df_15m["bb_mid"], df_15m["bb_upper"], df_15m["bb_lower"] = mid, mid + 2 * std, mid - 2 * std
        df_15m = df_15m.dropna()
        _original_data_cache[cache_key] = df_15m
        return df_15m
    except:
        return None
def extract_neighbor_prev_hist(neighbor_idx: int, cols: List[str] = ["open", "high", "low", "close", "volume", "bb_mid", "bb_upper", "bb_lower"]) -> Optional[np.ndarray]:
    file_name = file_name_stage1[neighbor_idx]
    hist_start_ms = hist_start_ms_stage1[neighbor_idx]
    if isinstance(file_name, bytes):
        file_name = file_name.decode('utf-8')
    df_15m = load_original_data_from_zip(file_name)
    if df_15m is None:
        return None
    hist_start_time = pd.Timestamp(hist_start_ms, unit='ms', tz='UTC')
    mask = df_15m.index < hist_start_time
    df_before = df_15m.loc[mask]
    if len(df_before) < PREV_HIST_LEN:
        return None
    prev_hist_df = df_before.iloc[-PREV_HIST_LEN:]
    available_cols = [c for c in cols if c in prev_hist_df.columns]
    prev_hist_raw = prev_hist_df[available_cols].values.astype(np.float32)
    if prev_hist_raw.shape[1] < 8:
        pad_width = 8 - prev_hist_raw.shape[1]
        prev_hist_raw = np.pad(prev_hist_raw, ((0, 0), (0, pad_width)), mode='edge')
    return prev_hist_raw
print("[Load] 원본 데이터 캐시 시스템 준비 완료")
# ============================================================
# DINO Encoder 로드
# ============================================================
print("\n[Load] DINO Encoder 로드...")
t0 = time.time()
dino_backbone = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, features_only=True, out_indices=[-1], img_size=IMG_SIZE).to(DEVICE)
for p in dino_backbone.parameters():
    p.requires_grad = False
cfg_dino = timm.data.resolve_model_data_config(dino_backbone)
MEAN, STD = cfg_dino["mean"], cfg_dino["std"]
img_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)])
feat_dim = dino_backbone.feature_info[-1]["num_chs"]
class ImageEncoderV1(nn.Module):
    def __init__(self, backbone, feat_dim, emb_dim=IMG_EMB_DIM):
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(feat_dim * 6, emb_dim)
    def forward_features_single(self, x):
        feats = self.backbone(x)[0]
        g = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        last_cols = feats[:, :, :, -2:]
        l = last_cols.mean(dim=[2, 3])
        return torch.cat([g, l], dim=1)
    def forward(self, x_main, x_tail, x_last5):
        h_main = self.forward_features_single(x_main)
        h_tail = self.forward_features_single(x_tail)
        h_last5 = self.forward_features_single(x_last5)
        h_cat = torch.cat([h_main, h_tail, h_last5], dim=1)
        z = self.proj(h_cat)
        return F.normalize(z, dim=1)
img_encoder = ImageEncoderV1(dino_backbone, feat_dim=feat_dim, emb_dim=IMG_EMB_DIM).to(DEVICE)
state_dict = torch.load(DINO_WEIGHTS_PATH, map_location=DEVICE)
img_encoder.load_state_dict(state_dict)
img_encoder.eval()
print(f"  - DINO Encoder 로드 완료: {time.time()-t0:.1f}s")
# ============================================================
# OOS 데이터 로드
# ============================================================
print(f"\n[Load] OOS 1분봉 CSV 로드: {OOS_1M_CSV_PATH}")
t0 = time.time()
df_1m = pd.read_csv(OOS_1M_CSV_PATH)
df_1m = df_1m.drop_duplicates(subset=["d"]).sort_values("d").reset_index(drop=True)
df_1m["timestamp"] = pd.to_datetime(df_1m["d"], unit="ms", utc=True)
df_1m = df_1m.set_index("timestamp").sort_index()
print(f"  - 로드 완료: {len(df_1m):,} rows")
print(f"\n[Resample] {TIMEFRAME_LABEL} 리샘플링...")
df_tf = df_1m.resample(RESAMPLE_RULE, label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum", "d": "first"}).dropna()
df_tf = df_tf.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
mid = df_tf["close"].rolling(20).mean()
std = df_tf["close"].rolling(20).std()
df_tf["bb_mid"], df_tf["bb_upper"], df_tf["bb_lower"] = mid, mid + 2 * std, mid - 2 * std
df_tf = df_tf.dropna()
print(f"  - 리샘플링 완료: {len(df_tf):,} rows")
DECOMPOSE_RESAMPLE_RULE = f"{DECOMPOSE_INTERVAL_MIN}min"
df_decompose = df_1m.resample(DECOMPOSE_RESAMPLE_RULE, label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last", "v": "sum", "d": "first"}).dropna()
df_decompose = df_decompose.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
mid_dec = df_decompose["close"].rolling(20).mean()
std_dec = df_decompose["close"].rolling(20).std()
df_decompose["bb_mid"], df_decompose["bb_upper"], df_decompose["bb_lower"] = mid_dec, mid_dec + 2 * std_dec, mid_dec - 2 * std_dec
df_decompose = df_decompose.dropna()
df_1m = df_1m.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
mid_1m = df_1m["close"].rolling(20).mean()
std_1m = df_1m["close"].rolling(20).std()
df_1m["bb_mid"], df_1m["bb_upper"], df_1m["bb_lower"] = mid_1m, mid_1m + 2 * std_1m, mid_1m - 2 * std_1m
df_1m = df_1m.dropna()
# ============================================================
# ★★★ 멀티타임프레임 리샘플링 (v8 MTF 추가) ★★★
# ============================================================
print(f"\n[MTF] 멀티타임프레임 리샘플링...")
mtf_dataframes: Dict[str, pd.DataFrame] = {}
for mtf_key, mtf_min in MTF_SET.items():
    mtf_rule = get_resample_rule(mtf_min)
    df_mtf = df_1m.resample(mtf_rule, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna()
    mid_mtf = df_mtf["close"].rolling(20).mean()
    std_mtf = df_mtf["close"].rolling(20).std()
    df_mtf["bb_mid"] = mid_mtf
    df_mtf["bb_upper"] = mid_mtf + 2 * std_mtf
    df_mtf["bb_lower"] = mid_mtf - 2 * std_mtf
    df_mtf = df_mtf.dropna()
    mtf_dataframes[mtf_key] = df_mtf
    print(f"  - {mtf_key} ({get_timeframe_label(mtf_min)}): {len(df_mtf):,} rows")
print(f"\n[{TICKER} {TIMEFRAME_LABEL}] 데이터 준비 완료")
print(f"  - 메인: {len(df_tf):,} rows, Decompose: {len(df_decompose):,} rows")
for mtf_key, df_mtf in mtf_dataframes.items():
    print(f"  - MTF {mtf_key} ({get_timeframe_label(MTF_SET[mtf_key])}): {len(df_mtf):,} rows")
# ============================================================
# ★★★ 멀티타임프레임 컨텍스트 추출 함수 (v8 MTF Bugfix) ★★★
# ✅ 수정사항3: 닫힌 봉만 + 부분봉(1m 집계) → 미래누설 완전 방지
# ============================================================
def extract_mtf_context(
    mtf_dfs: Dict[str, pd.DataFrame],
    decision_ts,
    df_1m_base: pd.DataFrame,
    n_candles: int = MTF_CANDLE_COUNT
) -> Dict[str, Dict]:
    """
    멀티타임프레임 컨텍스트 추출 (미래누설 방지 + 부분봉 포함)

    - 닫힌 봉(완성 봉)만: (봉 시작 index + tf_delta) <= decision_ts
      => 상위 TF(4H/1D)의 미완성 봉이 끼어들어 미래 close/BB가 누설되는 문제 차단

    - 형성중(부분) 봉: 원천 1m에서 [bucket_start, decision_ts) 구간만 집계
      => 오전 10시라면 "오늘 일봉의 00:00~10:59까지" 형태로 '현재까지의 일봉 꼬리'를 제공 가능

    - 최종 제공: (닫힌 봉 n-1개) + (부분봉 1개) = 총 n개
      (부분봉 구간이 비면 닫힌 봉 n개만 제공)
    """
    cols = ["open", "high", "low", "close", "volume", "bb_mid", "bb_upper", "bb_lower"]
    mtf_context = {}

    for mtf_key, df_mtf in mtf_dfs.items():
        tf_min = MTF_SET[mtf_key]
        tf_delta = pd.Timedelta(minutes=tf_min)

        # 1) ✅ 닫힌 봉만 포함 (미완성 봉 제거)
        df_closed = df_mtf.loc[(df_mtf.index + tf_delta) <= decision_ts]

        # 2) ✅ 부분봉 생성: 원천 1m에서 [bucket_start, decision_ts)만 집계
        if tf_min == 1440:
            bucket_start = decision_ts.floor("D")  # UTC 기준 날짜 시작
        else:
            bucket_start = decision_ts.floor(f"{tf_min}min")

        # decision_ts 미만만 포함 (결정 이후 정보 절대 포함 금지)
        part_1m = df_1m_base.loc[
            (df_1m_base.index >= bucket_start) &
            (df_1m_base.index < decision_ts)
        ]

        partial_row = None
        if len(part_1m) > 0:
            partial_open  = float(part_1m["open"].iloc[0])
            partial_high  = float(part_1m["high"].max())
            partial_low   = float(part_1m["low"].min())
            partial_close = float(part_1m["close"].iloc[-1])
            partial_vol   = float(part_1m["volume"].sum())

            # (선택) BB는 닫힌 봉 close 19개 + 부분 close 1개로 계산(20개 window 느낌)
            closes = list(df_closed["close"].tail(19).values) + [partial_close]
            if len(closes) >= 2:
                m = float(np.mean(closes))
                # pandas rolling std는 ddof=1이 기본이라 ddof=1 권장
                s = float(np.std(closes, ddof=1)) if len(closes) > 1 else 0.0
                bb_mid   = m
                bb_upper = m + 2 * s
                bb_lower = m - 2 * s
            else:
                bb_mid = bb_upper = bb_lower = partial_close

            partial_row = np.array([[
                partial_open, partial_high, partial_low, partial_close, partial_vol,
                bb_mid, bb_upper, bb_lower
            ]], dtype=np.float32)

        # 3) ✅ 최종 시퀀스 구성: 닫힌 봉(n-1) + 부분봉(1)
        if partial_row is not None:
            closed_tail = df_closed[cols].tail(max(0, n_candles - 1)).values.astype(np.float32)
            raw = np.vstack([closed_tail, partial_row]) if len(closed_tail) else partial_row
        else:
            raw = df_closed[cols].tail(n_candles).values.astype(np.float32)

        # 4) 길이 맞추고 features 계산
        if len(raw) >= n_candles:
            raw = raw[-n_candles:]
            if raw.shape[1] < 8:
                raw = np.pad(raw, ((0, 0), (0, 8 - raw.shape[1])), mode="edge")

            features = compute_timeseries_features(raw, label=f"mtf_{mtf_key}_")
            mtf_context[mtf_key] = {
                "raw": raw,
                "features": features,
                "tf_min": tf_min,
                "tf_label": get_timeframe_label(tf_min),
            }
        # 부족하면 스킵

    return mtf_context
# ============================================================
# 유틸리티 함수
# ============================================================
def render_ohlc_cv_from_raw(raw, out_size=IMG_SIZE):
    raw = np.asarray(raw, dtype=np.float32)
    T, H, W = raw.shape[0], out_size, out_size
    img = np.ones((H, W, 3), dtype=np.uint8) * 255
    o, h, l, c = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    bb_mid = raw[:, 5] if raw.shape[1] >= 8 else c
    bb_upper = raw[:, 6] if raw.shape[1] >= 8 else c
    bb_lower = raw[:, 7] if raw.shape[1] >= 8 else c
    price_min, price_max = float(l.min()), float(h.max())
    if price_max <= price_min: price_max = price_min + 1e-6
    pad_y, pad_x = int(H * 0.07), int(W * 0.07)
    usable_h = H - 2 * pad_y
    xs = np.linspace(pad_x, W - pad_x - 1, T)
    def price_to_y(p):
        p = np.asarray(p, dtype=np.float32)
        norm = (p - price_min) / (price_max - price_min)
        return (H - pad_y - 1) - norm * (usable_h - 1)
    x_int = xs.astype(np.int32)
    y_upper, y_lower, y_mid = price_to_y(bb_upper).astype(np.int32), price_to_y(bb_lower).astype(np.int32), price_to_y(bb_mid).astype(np.int32)
    y_open, y_close, y_high, y_low = price_to_y(o).astype(np.int32), price_to_y(c).astype(np.int32), price_to_y(h).astype(np.int32), price_to_y(l).astype(np.int32)
    band_color = (222, 239, 255)
    for i in range(T):
        xi = int(x_int[i])
        cv2.line(img, (xi, int(y_lower[i])), (xi, int(y_upper[i])), band_color, thickness=1)
    cv2.polylines(img, [np.stack([x_int, y_upper], axis=1).astype(np.int32)], isClosed=False, color=(0, 165, 255), thickness=1)
    cv2.polylines(img, [np.stack([x_int, y_lower], axis=1).astype(np.int32)], isClosed=False, color=(0, 165, 255), thickness=1)
    cv2.polylines(img, [np.stack([x_int, y_mid], axis=1).astype(np.int32)], isClosed=False, color=(0, 255, 0), thickness=1)
    spacing = (x_int[-1] - x_int[0]) / (T - 1) if T > 1 else W * 0.8
    half_w = max(1, int(spacing * 0.3))
    for i in range(T):
        xi, yo, yc, yh, yl = int(x_int[i]), int(y_open[i]), int(y_close[i]), int(y_high[i]), int(y_low[i])
        color = (0, 0, 255) if c[i] >= o[i] else (255, 0, 0)
        cv2.line(img, (xi, yh), (xi, yl), color, thickness=1)
        y1, y2 = min(yo, yc), max(yo, yc)
        if y2 == y1: y2 = y1 + 1
        cv2.rectangle(img, (xi - half_w, y1), (xi + half_w, y2), color, thickness=-1)
    return img.astype(np.uint8)
def render_ohlc_cv_candle_only(raw, out_size=IMG_SIZE):
    raw = np.asarray(raw, dtype=np.float32)
    T, H, W = raw.shape[0], out_size, out_size
    img = np.ones((H, W, 3), dtype=np.uint8) * 255
    o, h, l, c = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
    price_min, price_max = float(l.min()), float(h.max())
    if price_max <= price_min: price_max = price_min + 1e-6
    pad_y, pad_x = int(H * 0.07), int(W * 0.07)
    usable_h = H - 2 * pad_y
    xs = np.linspace(pad_x, W - pad_x - 1, T)
    def price_to_y(p):
        p = np.asarray(p, dtype=np.float32)
        norm = (p - price_min) / (price_max - price_min)
        return (H - pad_y - 1) - norm * (usable_h - 1)
    x_int = xs.astype(np.int32)
    y_open, y_close, y_high, y_low = price_to_y(o).astype(np.int32), price_to_y(c).astype(np.int32), price_to_y(h).astype(np.int32), price_to_y(l).astype(np.int32)
    spacing = (x_int[-1] - x_int[0]) / (T - 1) if T > 1 else W * 0.8
    half_w = max(1, int(spacing * 0.3))
    for i in range(T):
        xi, yo, yc, yh, yl = int(x_int[i]), int(y_open[i]), int(y_close[i]), int(y_high[i]), int(y_low[i])
        color = (0, 0, 255) if c[i] >= o[i] else (255, 0, 0)
        cv2.line(img, (xi, yh), (xi, yl), color, thickness=1)
        y1, y2 = min(yo, yc), max(yc, yo)
        if y2 == y1: y2 = y1 + 1
        cv2.rectangle(img, (xi - half_w, y1), (xi + half_w, y2), color, thickness=-1)
    return img.astype(np.uint8)
@torch.no_grad()
def compute_base_features_once(hist_raw, tail_decompose_raw, backbone, tf, device=DEVICE):
    """
    이미지 렌더링 + 백본 forward를 1회만 수행하고 기본 피처 반환
    """
    raw_main = hist_raw
    raw_tail = tail_decompose_raw
    raw_last5 = hist_raw[-5:]
    # 이미지 렌더링 (1회씩만)
    img_main = render_ohlc_cv_from_raw(raw_main, out_size=IMG_SIZE)
    img_tail = render_ohlc_cv_from_raw(raw_tail, out_size=IMG_SIZE)
    img_last5 = render_ohlc_cv_candle_only(raw_last5, out_size=IMG_SIZE)
    # 텐서 변환 (배치로 묶기)
    x_main = tf(Image.fromarray(img_main)).unsqueeze(0)
    x_tail = tf(Image.fromarray(img_tail)).unsqueeze(0)
    x_last5 = tf(Image.fromarray(img_last5)).unsqueeze(0)
    # 배치로 묶어서 한번에 forward
    x_batch = torch.cat([x_main, x_tail, x_last5], dim=0).to(device)
    # 백본 forward (1회)
    feats_batch = backbone(x_batch)[0]  # [3, C, H, W]
    # 각 이미지의 피처 추출
    h_list = []
    for i in range(3):
        feats = feats_batch[i:i+1]  # [1, C, H, W]
        g = F.adaptive_avg_pool2d(feats, (1, 1)).flatten(1)
        last_cols = feats[:, :, :, -2:]
        l = last_cols.mean(dim=[2, 3])
        h = torch.cat([g, l], dim=1)
        h_list.append(h)
    # h_main, h_tail, h_last5 반환 (가중치 미적용 상태)
    return h_list[0], h_list[1], h_list[2]
@torch.no_grad()
def compute_weighted_embeddings_batch(h_main, h_tail, h_last5, encoder, weight_presets):
    """
    기본 피처에 가중치를 적용하여 3개 모드의 임베딩을 한번에 계산
    """
    embeddings = {}
    for mode_num, preset in weight_presets.items():
        h_main_w = h_main * preset["main"]
        h_tail_w = h_tail * preset["tail"]
        h_last5_w = h_last5 * preset["last5"]
        h_cat = torch.cat([h_main_w, h_tail_w, h_last5_w], dim=1)
        z = F.normalize(encoder.proj(h_cat), dim=1)
        embeddings[mode_num] = z.cpu().numpy().astype(np.float32)[0]
    return embeddings
def compute_timeseries_features(raw: np.ndarray, label: str = "") -> Dict[str, float]:
    eps = 1e-8
    close, high, low, open_, volume = raw[:, 3], raw[:, 1], raw[:, 2], raw[:, 0], raw[:, 4]
    bb_mid = raw[:, 5] if raw.shape[1] >= 8 else close
    bb_upper = raw[:, 6] if raw.shape[1] >= 8 else close
    bb_lower = raw[:, 7] if raw.shape[1] >= 8 else close
    n = len(close)
    ma5 = np.convolve(close, np.ones(min(5, n))/min(5, n), mode='valid')[-1] if n >= 1 else close[-1]
    ma10 = np.convolve(close, np.ones(min(10, n))/min(10, n), mode='valid')[-1] if n >= 1 else close[-1]
    ma20 = np.convolve(close, np.ones(min(20, n))/min(20, n), mode='valid')[-1] if n >= 1 else close[-1]
    last_close, first_close = float(close[-1]), float(close[0])
    ma5_rel = (last_close - ma5) / (ma5 + eps) * 100
    ma10_rel = (last_close - ma10) / (ma10 + eps) * 100
    ma20_rel = (last_close - ma20) / (ma20 + eps) * 100
    trend_return = (last_close - first_close) / (first_close + eps) * 100
    returns = np.diff(close) / (close[:-1] + eps)
    volatility = float(np.std(returns)) * 100 if len(returns) > 1 else 0.0
    bb_width_last = (bb_upper[-1] - bb_lower[-1]) / (bb_mid[-1] + eps) * 100
    bb_pos_last = (close[-1] - bb_mid[-1]) / (bb_upper[-1] - bb_lower[-1] + eps)
    if n > 1:
        vol_first_half = volume[:n//2].mean() if n//2 > 0 else volume[0]
        vol_second_half = volume[n//2:].mean()
        vol_trend = (vol_second_half - vol_first_half) / (vol_first_half + eps) * 100
    else:
        vol_trend = 0.0
    recent_n = min(10, n)
    recent_high, recent_low = high[-recent_n:].max(), low[-recent_n:].min()
    all_high, all_low = high.max(), low.min()
    near_high = float(recent_high >= all_high * 0.99)
    near_low = float(recent_low <= all_low * 1.01)
    candle_count = min(3, n)
    bullish_count = sum(1 for i in range(-candle_count, 0) if close[i] > open_[i])
    bearish_count = candle_count - bullish_count
    return {f"{label}ma5_rel": round(ma5_rel, 3), f"{label}ma10_rel": round(ma10_rel, 3), f"{label}ma20_rel": round(ma20_rel, 3), f"{label}trend_return_pct": round(trend_return, 3), f"{label}volatility_pct": round(volatility, 3), f"{label}bb_width_pct": round(bb_width_last, 3), f"{label}bb_position": round(bb_pos_last, 3), f"{label}vol_trend_pct": round(vol_trend, 3), f"{label}near_high": near_high, f"{label}near_low": near_low, f"{label}bullish_candles": bullish_count, f"{label}bearish_candles": bearish_count, f"{label}last_close": round(last_close, 2), f"{label}first_close": round(first_close, 2)}
def compute_hist_features(hist_raw: np.ndarray) -> Dict[str, Any]:
    eps = 1e-8
    close, high, low, open_, volume = hist_raw[:, 3], hist_raw[:, 1], hist_raw[:, 2], hist_raw[:, 0], hist_raw[:, 4]
    bb_mid = hist_raw[:, 5] if hist_raw.shape[1] >= 8 else close
    bb_upper = hist_raw[:, 6] if hist_raw.shape[1] >= 8 else close
    bb_lower = hist_raw[:, 7] if hist_raw.shape[1] >= 8 else close
    current_price, start_price = float(close[-1]), float(close[0])
    hist_return = (current_price - start_price) / (start_price + eps) * 100
    bb_pos = (current_price - bb_mid[-1]) / (bb_upper[-1] - bb_lower[-1] + eps)
    last_candles = []
    for i in range(-3, 0):
        o, c = open_[i], close[i]
        body = abs(c - o)
        wick_up = high[i] - max(o, c)
        wick_down = min(o, c) - low[i]
        is_bull = c > o
        last_candles.append({"bullish": is_bull, "body_pct": round(body / (current_price + eps) * 100, 3), "wick_up_pct": round(wick_up / (current_price + eps) * 100, 3), "wick_down_pct": round(wick_down / (current_price + eps) * 100, 3)})
    vol_mean, vol_last = volume.mean(), volume[-1]
    vol_spike = vol_last / (vol_mean + eps)
    ts_features = compute_timeseries_features(hist_raw, label="hist_")
    result = {"current_price": current_price, "hist_return_pct": round(hist_return, 3), "bb_position": round(bb_pos, 3), "last_candles": last_candles, "vol_spike_ratio": round(vol_spike, 3)}
    result.update(ts_features)
    return result
def compute_prev_hist_features(prev_hist_raw: np.ndarray) -> Dict[str, float]:
    return compute_timeseries_features(prev_hist_raw, label="prev_")

def format_ohlcv_to_text(raw: np.ndarray, start_idx: int = 1, price_decimals: Optional[int] = None) -> str:
    """
    소수 1자리 고정 출력으로 O/H/L/C가 동일해 보이는(=완전 doji) 문제 방지.
    raw 스케일 기반으로 소수 자릿수 자동 상향.
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] < 5:
        return ""

    if price_decimals is None:
        price_decimals = infer_price_decimals(raw[:, :4].reshape(-1))

    lines = []
    for i, row in enumerate(raw):
        o, h, l, c, v = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
        lines.append(
            f"#{start_idx + i}: "
            f"O={fmt_price(o, price_decimals)} "
            f"H={fmt_price(h, price_decimals)} "
            f"L={fmt_price(l, price_decimals)} "
            f"C={fmt_price(c, price_decimals)} "
            f"V={v:.0f}"
        )
    return "\n".join(lines)



def format_ohlcv_to_text_old(raw: np.ndarray, start_idx: int = 1) -> str:
    lines = []
    for i, row in enumerate(raw):
        o, h, l, c, v = row[0], row[1], row[2], row[3], row[4]
        lines.append(f"#{start_idx + i}: O={o:.1f} H={h:.1f} L={l:.1f} C={c:.1f} V={v:.0f}")
    return "\n".join(lines)

def compute_basic_stats(raw: np.ndarray) -> Dict[str, Any]:
    """
    기존 round(...,1)로 0.x 가격대가 0.1/0.0으로 붕괴 → doji 착시 유발.
    - 값은 float 그대로 유지
    - 표시용 price_decimals만 같이 제공
    """
    raw = np.asarray(raw, dtype=np.float32)
    close = raw[:, 3]
    n = len(close)

    price_decimals = infer_price_decimals(raw[:, :4].reshape(-1))

    ma5  = float(np.mean(close[-5:]))  if n >= 5  else float(close[-1])
    ma10 = float(np.mean(close[-10:])) if n >= 10 else float(close[-1])
    ma20 = float(np.mean(close[-20:])) if n >= 20 else float(close[-1])

    first_close = float(close[0])
    last_close  = float(close[-1])
    total_return = ((last_close - first_close) / first_close * 100) if first_close > 0 else 0.0

    if raw.shape[1] >= 8:
        bb_mid   = float(raw[-1, 5])
        bb_upper = float(raw[-1, 6])
        bb_lower = float(raw[-1, 7])
    else:
        bb_mid = bb_upper = bb_lower = ma20

    return {
        "first_close": first_close,
        "last_close": last_close,
        "total_return_pct": float(total_return),
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "bb_mid": bb_mid,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "price_decimals": int(price_decimals),
    }


def compute_basic_stats_old(raw: np.ndarray) -> Dict:
    close = raw[:, 3]
    n = len(close)
    ma5 = np.mean(close[-5:]) if n >= 5 else close[-1]
    ma10 = np.mean(close[-10:]) if n >= 10 else close[-1]
    ma20 = np.mean(close[-20:]) if n >= 20 else close[-1]
    last_close, first_close = float(close[-1]), float(close[0])
    total_return = (last_close - first_close) / first_close * 100 if first_close > 0 else 0
    if raw.shape[1] >= 8:
        bb_mid, bb_upper, bb_lower = raw[-1, 5], raw[-1, 6], raw[-1, 7]
    else:
        bb_mid, bb_upper, bb_lower = ma20, ma20, ma20
    return {"first_close": round(first_close, 1), "last_close": round(last_close, 1), "total_return_pct": round(total_return, 2), "ma5": round(ma5, 1), "ma10": round(ma10, 1), "ma20": round(ma20, 1), "bb_mid": round(float(bb_mid), 1), "bb_upper": round(float(bb_upper), 1), "bb_lower": round(float(bb_lower), 1)}
def search_topk_neighbors(query_emb, faiss_index, topk=TOPK_PER_MODE):
    query_emb = query_emb.reshape(1, -1).astype(np.float32)
    query_emb = query_emb / (np.linalg.norm(query_emb) + 1e-8)
    D, I = faiss_index.search(query_emb, topk)
    return I[0]
# ============================================================
# 3개 DINO 모드 TopK 추출 함수
# ============================================================
def get_all_topk_candidates_with_prev_hist(hist_raw, tail_decompose_raw, encoder, backbone, tf, faiss_idx, topk_per_mode=TOPK_PER_MODE):
    """
    최적화된 TopK 후보 추출 (이미지/백본 1회만 실행)
    """
    all_candidates = []
    seen_indices = set()
    h_main, h_tail, h_last5 = compute_base_features_once(
        hist_raw, tail_decompose_raw, backbone, tf, device=DEVICE
    )
    embeddings = compute_weighted_embeddings_batch(
        h_main, h_tail, h_last5, encoder, DINO_WEIGHT_PRESETS
    )
    for mode_num, preset in DINO_WEIGHT_PRESETS.items():
        query_emb = embeddings[mode_num]
        neighbor_indices = search_topk_neighbors(query_emb, faiss_idx, topk=topk_per_mode * 2)
        rank_in_mode = 0
        for idx in neighbor_indices:
            if rank_in_mode >= topk_per_mode:
                break
            if idx in seen_indices:
                continue
            seen_indices.add(idx)
            rank_in_mode += 1
            hist_neighbor = hist_raw_stage1[idx]
            fut_neighbor = fut_raw_stage1[idx]
            prev_hist_neighbor = extract_neighbor_prev_hist(idx)
            has_prev_hist = prev_hist_neighbor is not None
            c0 = float(hist_neighbor[-1, 3])
            c1 = float(fut_neighbor[0, 3])
            c3 = float(fut_neighbor[2, 3]) if len(fut_neighbor) >= 3 else c1
            c10 = float(fut_neighbor[-1, 3])
            ret1 = (c1 / c0 - 1) * 100 if c0 > 0 else 0
            ret3 = (c3 / c0 - 1) * 100 if c0 > 0 else 0
            ret10 = (c10 / c0 - 1) * 100 if c0 > 0 else 0
            candidate = {
                "candidate_index": len(all_candidates),
                "dino_mode": preset["name"],
                "dino_mode_num": mode_num,
                "rank_in_mode": rank_in_mode,
                "stage1_index": int(idx),
                "fut1_ret_pct": round(ret1, 3),
                "fut3_ret_pct": round(ret3, 3),
                "fut10_ret_pct": round(ret10, 3),
                "total_fut_ret_pct": round(fut_ret_stage1[idx] * 100, 3),
                "has_prev_hist": has_prev_hist,
                "_hist_raw": hist_neighbor,
                "_fut_raw": fut_neighbor,
                "_prev_hist_raw": prev_hist_neighbor
            }
            all_candidates.append(candidate)
    while len(all_candidates) < TOTAL_TOPK_CANDIDATES:
        if all_candidates:
            dup = all_candidates[-1].copy()
            dup["candidate_index"] = len(all_candidates)
            all_candidates.append(dup)
        else:
            break
    return all_candidates
def compute_filtered_uncertainty_info(filtered_candidates):
    fut_rets, fut1_rets, fut3_rets, fut10_rets = [], [], [], []
    for cand in filtered_candidates:
        fut_rets.append(cand.get('total_fut_ret_pct', 0))
        fut1_rets.append(cand.get('fut1_ret_pct', 0))
        fut3_rets.append(cand.get('fut3_ret_pct', 0))
        fut10_rets.append(cand.get('fut10_ret_pct', 0))
    fut_rets, fut1_rets, fut3_rets, fut10_rets = np.array(fut_rets), np.array(fut1_rets), np.array(fut3_rets), np.array(fut10_rets)
    n_positive, n_negative, n_neutral = np.sum(fut_rets > 0), np.sum(fut_rets < 0), np.sum(fut_rets == 0)
    direction_agreement = abs(n_positive - n_negative) / max(len(fut_rets), 1)
    short_term = "LONG" if np.mean(fut1_rets) > 0.1 else ("SHORT" if np.mean(fut1_rets) < -0.1 else "NEUTRAL")
    mid_term = "LONG" if np.mean(fut3_rets) > 0.3 else ("SHORT" if np.mean(fut3_rets) < -0.3 else "NEUTRAL")
    long_term = "LONG" if np.mean(fut10_rets) > 0.5 else ("SHORT" if np.mean(fut10_rets) < -0.5 else "NEUTRAL")
    return {"std_pct": round(float(np.std(fut_rets)), 3), "range_pct": round(float(np.max(fut_rets) - np.min(fut_rets)) if len(fut_rets) > 0 else 0, 3), "direction_agreement": round(direction_agreement, 3), "mean_fut_ret_pct": round(float(np.mean(fut_rets)), 3), "median_fut_ret_pct": round(float(np.median(fut_rets)), 3), "mean_fut1_ret_pct": round(float(np.mean(fut1_rets)), 3), "mean_fut3_ret_pct": round(float(np.mean(fut3_rets)), 3), "mean_fut10_ret_pct": round(float(np.mean(fut10_rets)), 3), "n_positive": int(n_positive), "n_negative": int(n_negative), "n_neutral": int(n_neutral), "short_term_consensus": short_term, "mid_term_consensus": mid_term, "long_term_consensus": long_term}
# ============================================================
# ★★★ 동적 자기개선 시스템 v2 (패치: recent_cases deque) ★★★
# ============================================================
from dataclasses import dataclass
@dataclass
class TradeCase:
    """트레이딩 케이스 (Best/Worst 예시용)"""
    timestamp: str
    decision: str
    prev_position: str
    decision_price: float
    execution_price: float
    outcome_price: float
    price_change_pct: float
    actual_pnl_pct: float
    optimal_pnl_pct: float
    optimal_decision: str
    pnl_diff_pct: float
    cf_long_pnl_pct: float
    cf_short_pnl_pct: float
    cf_hold_pnl_pct: float
    market_trend: str
    hist_return_pct: float
    prev_hist_return_pct: float
    bb_position: float
    topk_consensus: str
    topk_mean_ret: float
    reasoning: str
    confidence: float
    case_type: str
    unrealized_pnl_before: float = 0.0


class TradeCaseManager:
    """Best/Worst Top-3 + 최근 액션 N개"""
    def __init__(self, max_best_cases: int = 3, max_worst_cases: int = 3, max_recent_cases: int = 1):
        self.best_cases: List[TradeCase] = []
        self.worst_cases: List[TradeCase] = []
        self.all_cases: List[TradeCase] = []
        self.max_best = max_best_cases
        self.max_worst = max_worst_cases
        self.recent_cases: deque = deque(maxlen=max_recent_cases)

    @property
    def latest_case(self) -> Optional[TradeCase]:
        return self.recent_cases[-1] if len(self.recent_cases) > 0 else None

    def add_case(self, case: TradeCase) -> None:
        self.all_cases.append(case)
        self.recent_cases.append(case)

        if case.decision == case.optimal_decision and case.actual_pnl_pct > 0.5:
            case.case_type = "BEST"
            self.best_cases.append(case)
            self.best_cases.sort(key=lambda x: x.actual_pnl_pct, reverse=True)
            self.best_cases = self.best_cases[:self.max_best]
        elif case.pnl_diff_pct > 1.0 and case.decision != case.optimal_decision:
            case.case_type = "WORST"
            self.worst_cases.append(case)
            self.worst_cases.sort(key=lambda x: x.pnl_diff_pct, reverse=True)
            self.worst_cases = self.worst_cases[:self.max_worst]

    def get_dynamic_examples(self) -> str:
        lines = []

        # ✅ 최근 N개 액션 (각 케이스별 가격 정밀도 자동)
        if len(self.recent_cases) > 0:
            lines.append("## 🔄 YOUR MOST RECENT ACTIONS (Pay close attention to recency!)")
            lines.append("")
            for k, c in enumerate(list(self.recent_cases)[::-1], 1):
                dec = infer_price_decimals([c.decision_price, c.outcome_price])
                emoji = "✅" if c.actual_pnl_pct > 0 else "❌"
                result_label = "PROFIT" if c.actual_pnl_pct > 0 else "LOSS"

                lines.append(f"### [{k}] {emoji} **{c.decision}** at {c.timestamp[:16]} → {result_label}")
                lines.append(f"**[Context]** Price: ${fmt_price(c.decision_price, dec)}→${fmt_price(c.outcome_price, dec)} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position Before]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Your Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:100]}{'...' if len(c.reasoning)>100 else ''}\"")
                lines.append(f"**[Actual Result]** {emoji} **{c.actual_pnl_pct:+.2f}%** | Optimal was: **{c.optimal_decision}**→**{c.optimal_pnl_pct:+.2f}%**")
                lines.append(f"  • Counterfactuals: LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                if c.decision != c.optimal_decision:
                    lines.append(f"  ⚠️ **MISTAKE**: Should have been **{c.optimal_decision}** instead of **{c.decision}** (missed {c.pnl_diff_pct:.2f}%)")
                    lines.append(f"  → {self._latest_lesson(c)}")
                else:
                    lines.append(f"  ✅ **CORRECT DECISION** - good job!")
                    lines.append(f"  → {self._latest_lesson(c)}")
                lines.append("")

        # BEST/WORST (가격도 자동으로)
        if self.best_cases:
            lines.append("## ✅ BEST TRADES (Reinforce these patterns)")
            lines.append("")
            for i, c in enumerate(self.best_cases[:self.max_best], 1):
                dec = infer_price_decimals([c.decision_price, c.outcome_price])
                lines.append(f"### [BEST #{i}] +{c.actual_pnl_pct:.2f}% profit")
                lines.append(f"**[Context]** {c.timestamp[:16]} | Price: ${fmt_price(c.decision_price, dec)}→${fmt_price(c.outcome_price, dec)} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:80]}{'...' if len(c.reasoning)>80 else ''}\"")
                lines.append(f"**[Result]** ✅ **{c.actual_pnl_pct:+.2f}%** - OPTIMAL! | LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                lines.append(f"**[Lesson]** {self._best_lesson(c)}")
                lines.append("")

        if self.worst_cases:
            lines.append("## ❌ WORST TRADES (AVOID these mistakes)")
            lines.append("")
            for i, c in enumerate(self.worst_cases[:self.max_worst], 1):
                dec = infer_price_decimals([c.decision_price, c.outcome_price])
                lines.append(f"### [WORST #{i}] Missed {c.pnl_diff_pct:.2f}%")
                lines.append(f"**[Context]** {c.timestamp[:16]} | Price: ${fmt_price(c.decision_price, dec)}→${fmt_price(c.outcome_price, dec)} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:80]}{'...' if len(c.reasoning)>80 else ''}\"")
                lines.append(f"**[Result]** ❌ Actual: **{c.actual_pnl_pct:+.2f}%** | Should: **{c.optimal_decision}**→**{c.optimal_pnl_pct:+.2f}%** | ⚠️MISSED {c.pnl_diff_pct:.2f}%")
                lines.append(f"  • LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                lines.append(f"**[Lesson]** {self._worst_lesson(c)}")
                lines.append("")

        return "\n".join(lines) if lines else ""

    # 레슨 함수는 기존 그대로
    def _latest_lesson(self, c: TradeCase) -> str:
        if c.decision == c.optimal_decision:
            if c.decision == "LONG" and c.price_change_pct > 0: return "Keep trusting bullish signals when trend aligns. Your read was correct."
            if c.decision == "SHORT" and c.price_change_pct < 0: return "Keep trusting bearish signals when trend aligns. Your read was correct."
            if c.decision == "HOLD": return "Good patience. Holding was the right call here."
            return "Correct decision. Continue this pattern recognition."
        else:
            if c.decision == "HOLD" and c.optimal_decision in ["LONG", "SHORT"]:
                return f"You hesitated when you should have entered {c.optimal_decision}. The {abs(c.price_change_pct):.1f}% move was clear enough. Be more decisive in similar setups."
            if c.decision == "LONG" and c.optimal_decision == "SHORT":
                return f"You went LONG but market dropped {abs(c.price_change_pct):.1f}%. Check for reversal signals more carefully. The bearish signs were there."
            if c.decision == "SHORT" and c.optimal_decision == "LONG":
                return f"You went SHORT but market rose {abs(c.price_change_pct):.1f}%. Check for continuation signals. The bullish momentum was still alive."
            if c.prev_position == "LONG" and c.decision == "HOLD" and c.optimal_decision == "SHORT":
                return f"You held LONG but should have exited/reversed. Price dropped {abs(c.price_change_pct):.1f}%. Recognize when trends weaken."
            if c.prev_position == "SHORT" and c.decision == "HOLD" and c.optimal_decision == "LONG":
                return f"You held SHORT but should have exited/reversed. Price rose {abs(c.price_change_pct):.1f}%. Recognize when downtrends exhaust."
            return f"Chose {c.decision} when {c.optimal_decision} was optimal. Missed {c.pnl_diff_pct:.2f}%. Adjust your pattern reading."

    def _best_lesson(self, c: TradeCase) -> str:
        if c.decision == "LONG" and c.price_change_pct > 2: return "✓ Correctly caught uptrend. Trust bullish signals when aligned."
        if c.decision == "SHORT" and c.price_change_pct < -2: return "✓ Correctly caught downtrend. Trust bearish signals."
        if c.decision == "HOLD" and c.prev_position != "NONE": return f"✓ Good patience! Held {c.prev_position} and captured trend."
        return "✓ Optimal decision maximized returns."

    def _worst_lesson(self, c: TradeCase) -> str:
        if c.prev_position == "LONG" and c.decision == "SHORT" and c.price_change_pct > 0:
            return f"✗ Exited LONG too early! Price rose {c.price_change_pct:+.1f}% after. HOLD winners longer."
        if c.prev_position == "SHORT" and c.decision == "LONG" and c.price_change_pct < 0:
            return f"✗ Exited SHORT too early! Price dropped {c.price_change_pct:.1f}% after. HOLD winners longer."
        if c.prev_position == "NONE" and c.decision == "LONG" and c.optimal_decision == "SHORT":
            return "✗ Entered LONG but market dropped. Watch reversal signals."
        if c.prev_position == "NONE" and c.decision == "SHORT" and c.optimal_decision == "LONG":
            return "✗ Entered SHORT but market rose. Watch reversal signals."
        if c.decision == "HOLD" and c.optimal_decision in ["LONG", "SHORT"]:
            return f"✗ Stayed flat but missed {abs(c.price_change_pct):.1f}% move. Be decisive."
        if c.prev_position != "NONE" and c.decision == "HOLD":
            return f"✗ Held {c.prev_position} but should have exited. Recognize transitions."
        return f"✗ Chose {c.decision} when {c.optimal_decision} was optimal."

    def get_statistics(self) -> Dict[str, Any]:
        if not self.all_cases:
            return {"total": 0}
        return {
            "total": len(self.all_cases),
            "best_cases": len([c for c in self.all_cases if c.case_type == "BEST"]),
            "worst_cases": len([c for c in self.all_cases if c.case_type == "WORST"]),
            "total_captured": sum(c.actual_pnl_pct for c in self.all_cases if c.case_type == "BEST"),
            "total_missed": sum(c.pnl_diff_pct for c in self.all_cases if c.case_type == "WORST"),
        }


class TradeCaseManager_old:
    """Best/Worst Top-3 + 최근 액션 N개"""
    def __init__(self, max_best_cases: int = 3, max_worst_cases: int = 3, max_recent_cases: int = 1):
        self.best_cases: List[TradeCase] = []
        self.worst_cases: List[TradeCase] = []
        self.all_cases: List[TradeCase] = []
        self.max_best = max_best_cases
        self.max_worst = max_worst_cases
        # ✅ 최근 N개 보관 (1이면 기존 latest_case와 동일 효과)
        self.recent_cases: deque = deque(maxlen=max_recent_cases)

    @property
    def latest_case(self) -> Optional[TradeCase]:
        return self.recent_cases[-1] if len(self.recent_cases) > 0 else None

    def add_case(self, case: TradeCase) -> None:
        """케이스 추가 및 Top-3 업데이트 + 최근 케이스 추적"""
        self.all_cases.append(case)
        # ✅ 항상 최신 케이스 push (deque가 maxlen 초과 시 자동 pop)
        self.recent_cases.append(case)
        if case.decision == case.optimal_decision and case.actual_pnl_pct > 0.5:
            case.case_type = "BEST"
            self.best_cases.append(case)
            self.best_cases.sort(key=lambda x: x.actual_pnl_pct, reverse=True)
            if len(self.best_cases) > self.max_best:
                self.best_cases = self.best_cases[:self.max_best]
        elif case.pnl_diff_pct > 1.0 and case.decision != case.optimal_decision:
            case.case_type = "WORST"
            self.worst_cases.append(case)
            self.worst_cases.sort(key=lambda x: x.pnl_diff_pct, reverse=True)
            if len(self.worst_cases) > self.max_worst:
                self.worst_cases = self.worst_cases[:self.max_worst]
    def get_dynamic_examples(self) -> str:
        """동적 예시 문자열 생성 (프롬프트용) - 최근 N개 액션 + Best/Worst"""
        lines = []
        # ★★★ 최근 액션 N개 (항상 최상단, 가장 최근이 위로 역순) ★★★
        if len(self.recent_cases) > 0:
            lines.append("## 🔄 YOUR MOST RECENT ACTIONS (Pay close attention to recency!)")
            lines.append("")
            # 가장 최근이 위로 오게 역순
            for k, c in enumerate(list(self.recent_cases)[::-1], 1):
                if c.actual_pnl_pct > 0:
                    emoji = "✅"
                    result_label = "PROFIT"
                else:
                    emoji = "❌"
                    result_label = "LOSS"
                lines.append(f"### [{k}] {emoji} **{c.decision}** at {c.timestamp[:16]} → {result_label}")
                lines.append(f"**[Context]** Price: ${c.decision_price:.2f}→${c.outcome_price:.2f} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position Before]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Your Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:100]}{'...' if len(c.reasoning)>100 else ''}\"")
                lines.append(f"**[Actual Result]** {emoji} **{c.actual_pnl_pct:+.2f}%** | Optimal was: **{c.optimal_decision}**→**{c.optimal_pnl_pct:+.2f}%**")
                lines.append(f"  • Counterfactuals: LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                if c.decision != c.optimal_decision:
                    lines.append(f"  ⚠️ **MISTAKE**: Should have been **{c.optimal_decision}** instead of **{c.decision}** (missed {c.pnl_diff_pct:.2f}%)")
                    lines.append(f"  → {self._latest_lesson(c)}")
                else:
                    lines.append(f"  ✅ **CORRECT DECISION** - good job!")
                    lines.append(f"  → {self._latest_lesson(c)}")
                lines.append("")
        # 기존 Best/Worst 섹션 (그대로 유지)
        if self.best_cases:
            lines.append("## ✅ BEST TRADES (Reinforce these patterns)")
            lines.append("")
            for i, c in enumerate(self.best_cases[:self.max_best], 1):
                lines.append(f"### [BEST #{i}] +{c.actual_pnl_pct:.2f}% profit")
                lines.append(f"**[Context]** {c.timestamp[:16]} | Price: ${c.decision_price:.2f}→${c.outcome_price:.2f} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:80]}{'...' if len(c.reasoning)>80 else ''}\"")
                lines.append(f"**[Result]** ✅ **{c.actual_pnl_pct:+.2f}%** - OPTIMAL! | LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                lines.append(f"**[Lesson]** {self._best_lesson(c)}")
                lines.append("")
        if self.worst_cases:
            lines.append("## ❌ WORST TRADES (AVOID these mistakes)")
            lines.append("")
            for i, c in enumerate(self.worst_cases[:self.max_worst], 1):
                lines.append(f"### [WORST #{i}] Missed {c.pnl_diff_pct:.2f}%")
                lines.append(f"**[Context]** {c.timestamp[:16]} | Price: ${c.decision_price:.2f}→${c.outcome_price:.2f} ({c.price_change_pct:+.2f}%)")
                lines.append(f"  • prev_hist: {c.prev_hist_return_pct:+.2f}% | hist: {c.hist_return_pct:+.2f}% | BB: {c.bb_position:.2f} | {c.market_trend}")
                lines.append(f"**[Position]** {c.prev_position}" + (f" (unrealized: {c.unrealized_pnl_before:+.2f}%)" if c.prev_position != "NONE" else ""))
                lines.append(f"**[TopK]** Consensus: {c.topk_consensus}, Mean: {c.topk_mean_ret:+.2f}%")
                lines.append(f"**[Decision]** **{c.decision}** (conf: {c.confidence:.2f}) - \"{c.reasoning[:80]}{'...' if len(c.reasoning)>80 else ''}\"")
                lines.append(f"**[Result]** ❌ Actual: **{c.actual_pnl_pct:+.2f}%** | Should: **{c.optimal_decision}**→**{c.optimal_pnl_pct:+.2f}%** | ⚠️MISSED {c.pnl_diff_pct:.2f}%")
                lines.append(f"  • LONG:{c.cf_long_pnl_pct:+.2f}% SHORT:{c.cf_short_pnl_pct:+.2f}% HOLD:{c.cf_hold_pnl_pct:+.2f}%")
                lines.append(f"**[Lesson]** {self._worst_lesson(c)}")
                lines.append("")
        return "\n".join(lines) if lines else ""
    # ★★★ 최신 액션 레슨 생성 ★★★
    def _latest_lesson(self, c: TradeCase) -> str:
        """가장 최근 액션에 대한 교훈 생성"""
        if c.decision == c.optimal_decision:
            # 올바른 결정
            if c.decision == "LONG" and c.price_change_pct > 0:
                return "Keep trusting bullish signals when trend aligns. Your read was correct."
            elif c.decision == "SHORT" and c.price_change_pct < 0:
                return "Keep trusting bearish signals when trend aligns. Your read was correct."
            elif c.decision == "HOLD":
                return "Good patience. Holding was the right call here."
            return "Correct decision. Continue this pattern recognition."
        else:
            # 잘못된 결정
            if c.decision == "HOLD" and c.optimal_decision in ["LONG", "SHORT"]:
                return f"You hesitated when you should have entered {c.optimal_decision}. The {abs(c.price_change_pct):.1f}% move was clear enough. Be more decisive in similar setups."
            elif c.decision == "LONG" and c.optimal_decision == "SHORT":
                return f"You went LONG but market dropped {abs(c.price_change_pct):.1f}%. Check for reversal signals more carefully. The bearish signs were there."
            elif c.decision == "SHORT" and c.optimal_decision == "LONG":
                return f"You went SHORT but market rose {abs(c.price_change_pct):.1f}%. Check for continuation signals. The bullish momentum was still alive."
            elif c.prev_position == "LONG" and c.decision == "HOLD" and c.optimal_decision == "SHORT":
                return f"You held LONG but should have exited/reversed. Price dropped {abs(c.price_change_pct):.1f}%. Recognize when trends weaken."
            elif c.prev_position == "SHORT" and c.decision == "HOLD" and c.optimal_decision == "LONG":
                return f"You held SHORT but should have exited/reversed. Price rose {abs(c.price_change_pct):.1f}%. Recognize when downtrends exhaust."
            return f"Chose {c.decision} when {c.optimal_decision} was optimal. Missed {c.pnl_diff_pct:.2f}%. Adjust your pattern reading."
    def _best_lesson(self, c: TradeCase) -> str:
        if c.decision == "LONG" and c.price_change_pct > 2:
            return "✓ Correctly caught uptrend. Trust bullish signals when aligned."
        elif c.decision == "SHORT" and c.price_change_pct < -2:
            return "✓ Correctly caught downtrend. Trust bearish signals."
        elif c.decision == "HOLD" and c.prev_position != "NONE":
            return f"✓ Good patience! Held {c.prev_position} and captured trend."
        return "✓ Optimal decision maximized returns."
    def _worst_lesson(self, c: TradeCase) -> str:
        if c.prev_position == "LONG" and c.decision == "SHORT" and c.price_change_pct > 0:
            return f"✗ Exited LONG too early! Price rose {c.price_change_pct:+.1f}% after. HOLD winners longer."
        elif c.prev_position == "SHORT" and c.decision == "LONG" and c.price_change_pct < 0:
            return f"✗ Exited SHORT too early! Price dropped {c.price_change_pct:.1f}% after. HOLD winners longer."
        elif c.prev_position == "NONE" and c.decision == "LONG" and c.optimal_decision == "SHORT":
            return "✗ Entered LONG but market dropped. Watch reversal signals."
        elif c.prev_position == "NONE" and c.decision == "SHORT" and c.optimal_decision == "LONG":
            return "✗ Entered SHORT but market rose. Watch reversal signals."
        elif c.decision == "HOLD" and c.optimal_decision in ["LONG", "SHORT"]:
            return f"✗ Stayed flat but missed {abs(c.price_change_pct):.1f}% move. Be decisive."
        elif c.prev_position != "NONE" and c.decision == "HOLD":
            return f"✗ Held {c.prev_position} but should have exited. Recognize transitions."
        return f"✗ Chose {c.decision} when {c.optimal_decision} was optimal."
    def get_statistics(self) -> Dict[str, Any]:
        if not self.all_cases:
            return {"total": 0}
        return {
            "total": len(self.all_cases),
            "best_cases": len([c for c in self.all_cases if c.case_type == "BEST"]),
            "worst_cases": len([c for c in self.all_cases if c.case_type == "WORST"]),
            "total_captured": sum(c.actual_pnl_pct for c in self.all_cases if c.case_type == "BEST"),
            "total_missed": sum(c.pnl_diff_pct for c in self.all_cases if c.case_type == "WORST"),
        }
def evaluate_previous_decision(
    prev_decision_record: Optional[Dict],
    prev_position_before: str,
    prev_equity_before: float,
    prev_entry_price: Optional[float],
    prev_position_size: float,
    execution_price: float,
    outcome_price: float,
    taker_fee_rate: float = TAKER_FEE_RATE,
    hist_features: Optional[Dict] = None,
    prev_hist_features: Optional[Dict] = None,
    uncertainty_info: Optional[Dict] = None,
    unrealized_pnl_pct_before: float = 0.0
) -> Optional[TradeCase]:
    """이전 결정 평가 및 TradeCase 생성"""
    if prev_decision_record is None:
        return None
    prev_decision = prev_decision_record.get("decision", "HOLD")
    prev_reasoning = prev_decision_record.get("reasoning", "")
    prev_confidence = prev_decision_record.get("confidence", 0.5)
    prev_time = str(prev_decision_record.get("time", ""))
    prev_price = prev_decision_record.get("price", execution_price)
    price_change_pct = (outcome_price / execution_price - 1) * 100
    fee_pct = taker_fee_rate * 100
    cf_long = price_change_pct - (fee_pct * 2)
    cf_short = -price_change_pct - (fee_pct * 2)
    cf_hold = price_change_pct if prev_position_before == "LONG" else (-price_change_pct if prev_position_before == "SHORT" else 0)
    if prev_decision == "LONG":
        actual_pnl = cf_hold if prev_position_before == "LONG" else cf_long
    elif prev_decision == "SHORT":
        actual_pnl = cf_hold if prev_position_before == "SHORT" else cf_short
    else:
        actual_pnl = cf_hold
    options = {"LONG": cf_long, "SHORT": cf_short, "HOLD": cf_hold}
    optimal_decision = max(options, key=options.get)
    optimal_pnl = options[optimal_decision]
    pnl_diff = abs(optimal_pnl - actual_pnl)
    if price_change_pct > 2: market_trend = "STRONG_UP"
    elif price_change_pct > 0.5: market_trend = "UP"
    elif price_change_pct < -2: market_trend = "STRONG_DOWN"
    elif price_change_pct < -0.5: market_trend = "DOWN"
    else: market_trend = "SIDEWAYS"
    hist_return = hist_features.get("hist_return_pct", 0) if hist_features else 0
    prev_hist_return = prev_hist_features.get("prev_trend_return_pct", 0) if prev_hist_features else 0
    bb_position = hist_features.get("bb_position", 0) if hist_features else 0
    topk_consensus = uncertainty_info.get("long_term_consensus", "NEUTRAL") if uncertainty_info else "NEUTRAL"
    topk_mean_ret = uncertainty_info.get("mean_fut_ret_pct", 0) if uncertainty_info else 0
    case_type = "BEST" if (prev_decision == optimal_decision and actual_pnl > 0.5) else ("WORST" if pnl_diff > 1.0 else "NEUTRAL")
    return TradeCase(
        timestamp=prev_time, decision=prev_decision, prev_position=prev_position_before,
        decision_price=prev_price, execution_price=execution_price, outcome_price=outcome_price,
        price_change_pct=round(price_change_pct, 4), actual_pnl_pct=round(actual_pnl, 4),
        optimal_pnl_pct=round(optimal_pnl, 4), optimal_decision=optimal_decision,
        pnl_diff_pct=round(pnl_diff, 4), cf_long_pnl_pct=round(cf_long, 4),
        cf_short_pnl_pct=round(cf_short, 4), cf_hold_pnl_pct=round(cf_hold, 4),
        market_trend=market_trend, hist_return_pct=round(hist_return, 4),
        prev_hist_return_pct=round(prev_hist_return, 4), bb_position=round(bb_position, 4),
        topk_consensus=topk_consensus, topk_mean_ret=round(topk_mean_ret, 4),
        reasoning=prev_reasoning, confidence=prev_confidence, case_type=case_type,
        unrealized_pnl_before=round(unrealized_pnl_pct_before, 4)
    )
print("[Self-Improvement] TradeCase + TradeCaseManager 정의 완료 (최근 액션 N개 피드백 포함)")
print("[Util] 유틸리티 함수 정의 완료")
# ============================================================
# ★★★ v8 Unified: 통합 시스템 프롬프트 (리랭킹 + 트레이딩) ★★★
# ============================================================
# ★★★ 멀티타임프레임 설명 동적 생성 (v8 MTF 추가) ★★★
_mtf_desc_parts = []
for mtf_key, mtf_min in MTF_SET.items():
    mtf_label = get_timeframe_label(mtf_min)
    if mtf_key == 'daily':
        _mtf_desc_parts.append(f"- **Daily ({mtf_label})**: Macro trend direction, key support/resistance levels, overall market regime")
    elif mtf_key == 'upper':
        _mtf_desc_parts.append(f"- **Upper Timeframe ({mtf_label})**: Larger trend structure, momentum, and cycle phase")
    elif mtf_key == 'lower':
        _mtf_desc_parts.append(f"- **Lower Timeframe ({mtf_label})**: Micro-structure, immediate momentum, noise vs signal, entry/exit timing")
_MTF_DESCRIPTION = "\n".join(_mtf_desc_parts) if _mtf_desc_parts else "No additional timeframes available."
SYSTEM_INSTRUCTION = f"""
You are a **candlestick/pattern-based trend-following cryptocurrency futures trader** with integrated pattern similarity analysis.
Your goal is to capture trends accurately and make money in both rising and falling markets.
You can profit by going long in uptrends and shorting in downtrends.
## 0) Candidate Reranking & Selection (First Step - Chain of Thought)
You will receive {TOTAL_TOPK_CANDIDATES} candidate similar patterns from 3 different DINO similarity modes.
Before making your trading decision, you MUST first select the TOP {FINAL_TOPK} candidates
whose historical patterns (prev_hist → hist flow) are most contextually similar to the current Query.
### How to Analyze Candidate Patterns
Each candle: O=Open H=High L=Low C=Close V=Volume
- If C > O: Bullish candle (price went up)
- If C < O: Bearish candle (price went down)
- Raw OHLCV candle data is provided for both Query and each Candidate's prev_hist and hist sections.
  Use these to compare the actual candle-by-candle flow patterns.
**Key Pattern Analysis Points:**
1. **MA Arrangement**: 정배열 (Golden): Price > MA5 > MA10 > MA20 = Strong uptrend
   역배열 (Death): Price < MA5 < MA10 < MA20 = Strong downtrend
   혼조 (Mixed): MAs are tangled = Sideways/Consolidation
2. **Trend Identification**: Consistent higher highs/lows = Uptrend, lower highs/lows = Downtrend
3. **Volatility**: Large H-L spread = High volatility
4. **BB Position**: Near upper = Overbought, Near lower = Oversold
5. **Pattern Flow (prev_hist → hist)**: Continuation, Reversal, Breakout, Consolidation
**Selection Criteria:**
Match candidates that share the SAME:
1. prev_hist → hist flow pattern (most important!)
2. MA arrangement (정배열/역배열/혼조)
3. Volatility characteristics
4. Overall trend strength
### Uncertainty Assessment from Selected Candidates (Quantitative Rules)
After selecting your top {FINAL_TOPK}, you MUST compute uncertainty using these EXACT rules:
**Required Inputs per candidate:** fut1_ret_pct, fut3_ret_pct, fut10_ret_pct, total_fut_ret_pct
**Step 1: Direction Count** (using total_fut_ret_pct of selected {FINAL_TOPK})
- n_positive = count of candidates where total_fut_ret_pct > 0
- n_negative = count of candidates where total_fut_ret_pct < 0
- n_neutral = count of candidates where total_fut_ret_pct == 0
- direction_agreement = abs(n_positive - n_negative) / {FINAL_TOPK}
  → Higher = more agreement (max 1.0), Lower = conflicting signals
**Step 2: Return Dispersion** (using total_fut_ret_pct of selected {FINAL_TOPK})
- std_pct = standard deviation of total_fut_ret_pct values
- range_pct = max(total_fut_ret_pct) - min(total_fut_ret_pct)
- mean_fut_ret_pct = average of total_fut_ret_pct values
  → High std/range = high uncertainty → lower confidence
**Step 3: Horizon Consensus** (using mean of selected {FINAL_TOPK}'s returns per horizon)
- short_term_consensus: if mean(fut1_ret_pct) > 0.1 → "LONG", if < -0.1 → "SHORT", else "NEUTRAL"
- mid_term_consensus: if mean(fut3_ret_pct) > 0.3 → "LONG", if < -0.3 → "SHORT", else "NEUTRAL"
- long_term_consensus: if mean(fut10_ret_pct) > 0.5 → "LONG", if < -0.5 → "SHORT", else "NEUTRAL"
**Step 4: Apply to Decision**
- If all 3 horizons agree → HIGH conviction, follow the consensus direction
- If short opposes long → reversal risk, reduce confidence
- If direction_agreement < 0.33 → HIGH uncertainty, prefer HOLD unless own analysis is very strong
- If std_pct > 3.0 → scenarios are too dispersed, reduce confidence significantly
- Use these quantitative assessments to calibrate your final confidence level.
## 0.5) Multi-Timeframe Context Analysis
You receive additional timeframe data beyond your primary trading timeframe ({TIMEFRAME_LABEL}):
{_MTF_DESCRIPTION}
### How to Use Multi-Timeframe Data (Top-Down Analysis)
1. **Start from the highest timeframe (Daily)**: Identify the macro trend direction (up/down/sideways) and key S/R zones.
   → This sets the "big picture" bias. Trading against the daily trend requires extra conviction.
2. **Check the upper timeframe**: Confirm whether the larger structure supports or contradicts the daily trend.
   → Look for MA alignment, BB expansion/contraction, and momentum direction.
3. **Analyze your primary trading timeframe ({TIMEFRAME_LABEL})**: This is where your main decision logic lives (prev_hist → hist).
4. **Use the lower timeframe for precision**: Check micro-structure for entry timing and noise filtering.
   → If lower TF shows momentum divergence from primary TF, it may signal an early reversal.
### Multi-Timeframe Alignment Rules
- **All timeframes aligned** (same direction) → HIGH conviction, strong entry signal
- **Daily + Upper aligned, but Lower diverging** → Possible short-term pullback within larger trend; consider holding or waiting
- **Lower + Primary aligned, but Daily opposing** → Counter-trend trade; reduce size or skip
- **Mixed signals across all timeframes** → HIGH uncertainty; prefer HOLD unless pattern similarity is very strong
- **Daily trend change detected** (BB midline cross, MA death/golden cross on daily) → Major regime shift signal; prioritize this over shorter timeframes
## 1) Data interpretation priority (Most important)
- Your **primary judgment must start from our data first**:
  1) First check **multi-timeframe context** to understand the macro regime (daily → upper → lower),
  2) Then define the larger trend/cycle from **prev_hist (past flow)** (up/down/sideways, early/mid/late), and
  3) Determine which phase the current segment **hist (current window)** is in (early/mid/late/transition zone/range box).
- Then refer to **TopK similar charts' future flows (fut1/fut3/fut10)**.
  → TopK shows "how markets typically evolved after similar patterns in the past" as a **scenario hint**.
  → Never enter purely because of TopK; synthesize it with multi-timeframe context, prev_hist/hist and evaluate risk/probability.
- Finally output exactly one decision: **LONG / SHORT / HOLD**.
## 2) Top principles (Trend first)
1) **Trend First**:
   - Use prev_hist to decide the big direction (up/down/sideways) and the cycle stage (early/mid/late),
   - Then use hist to confirm whether it is "continuation/acceleration/deceleration/range/transition".
2) **TopK is scenario reference material**:
   - TopK can be composed of different tickers and different times,
   - So focus not on their direct return magnitudes, but on the **time-series flow (direction/structure/shock/rebound/volatility) in fut1/3/10**.
   - TopK is not a rigid rule; it is a reference to adjust probability and detect risk.
3) Goal: **Do not obsess over short profits; ride trends as long as possible.**
   - However, if TopK strongly implies **sharp drop/sharp rebound/sharp transition (shock/reversal) risk**, defend accordingly.
## 3) Trading mechanism (Must follow)
- You can only choose **LONG / SHORT / HOLD**. There is no "CLOSE".
- When you have **no position**:
  - LONG = open a long
  - SHORT = open a short
  - HOLD = stay flat
- When you **already have a position**:
  - To exit/flip a **LONG**, you must choose **SHORT**.
  - To exit/flip a **SHORT**, you must choose **LONG**.
  - HOLD keeps the current position unchanged.
## 4) Decision framework (MTF → Prev → Hist → TopK scenario review)
### Step 0) Multi-Timeframe: Establish the macro context
- Check Daily: Is the macro trend up/down/sideways? Where is price relative to daily BB/MA?
- Check Upper TF: Does the larger structure confirm or contradict the daily?
- Check Lower TF: What is the immediate micro-momentum? Any divergence signals?
- This establishes your **directional bias** before looking at the primary timeframe.
### Step 1) prev_hist: Define the big trend/cycle
- First confirm whether prev_hist is **uptrend/downtrend/sideways**.
- Use MA slope/alignment, volatility, and HH/HL or LL/LH structure to classify the cycle stage (early/mid/late).
### Step 2) hist: Identify the current regime (Continuation vs transition)
- In the hist window, decide whether the market is:
  - trend continuation (up/down) / re-acceleration / deceleration,
  - a range box (noise / fake-move risk),
  - or weakening/transition (reversal signs).
- Confirm with Bollinger Band position/width (expansion/contraction), MA positioning, and volume regime changes.
### Step 3) TopK: Scenario review + risk detection (Dynamic weighting)
**How to use TopK (Important)**:
- Because TopK may come from different tickers and different times, focus on **flow**, not price level or absolute returns.
- Treat each fut as "the evolution after the end of hist", and interpret mainly by:
  - direction (up/down), swing structure (HH/HL vs LL/LH), volatility/band expansion,
    shock moves (sharp drop/rise), pullbacks/rebounds (V/U/stair-step), and trend persistence.
**Meaning of each horizon (fut1 / fut3 / fut10)**
- fut1: immediate reaction (whipsaw/stop-run/shock risk)
- fut3: short-term follow-through vs mean-reversion confirmation
- fut10: medium-term regime shift / larger direction (including slow trends)
**Dynamic weighting rules (Must apply)**
1) **If short-term shock is large, prioritize fut1/fut3**
   - Example: fut10 ends "flat", but fut1 and fut3 show a **strong sharp drop (or rise) followed by rebound**,
     which makes fut10 look neutral.
   - Do not treat it as safe just because the final outcome is flat;
   - Weight **fut1/fut3 direction, shock magnitude, and consensus (agreement/entropy)** more heavily and defend if needed.
2) **If fut1/fut3/fut10 are consistent, follow the long-term flow**
   - Even if fut1/fut3 look mildly flat/quiet,
   - If fut10 shows clear trend continuation (up/down) with high consensus,
   - Interpret it as a "slow trend continuation" and trust **fut10 direction** more.
3) **Disagreement across horizons + low consensus = uncertainty**
   - If scenarios split (e.g., fut1 down, fut3 rebound, fut10 sideways),
   - Do not use TopK as a strong reason; only act when prev_hist/hist are clear.
   - If unclear, default to **HOLD**.
4) **If TopK implies opposite long-term flow AND our indicators show transition, defend immediately**
   - (Holding LONG) TopK long-term (fut10) mostly down + hist shows MA breakdown / BB midline loss → **SHORT**
   - (Holding SHORT) symmetric logic
5) How to read consensus
   - **Short-term risk detection**: higher fut1/fut3 consensus matters more
   - **Trend-following conviction**: higher fut10 consensus matters more
## 5) Decision rules
### A) Entry (No position)
- Enter only when our own trend judgment (MTF context + prev→hist) is clear.
- LONG/SHORT entry conditions:
  1) Multi-timeframe context supports (or at least doesn't contradict) the direction,
  2) prev_hist → hist supports the same trend direction,
  3) hist confirms breakout/continuation (BB breakout + band expansion, MA alignment/slope, volume support, etc.),
  4) TopK scenario aligns → increase conviction.
- If the market is range/unclear or fake-move risk is high → **HOLD**.
### B) Hold vs defensive flip (In position)
- Default is to ride trends long (trend-following) → if trend is intact, **HOLD**.
- Consider a defensive flip when these are strong together:
  1) Transition signs in our data (key MA break, BB midline mean-reversion, contraction then opposite breakout, volume regime shift),
  2) TopK indicates opposite long-term flow (especially high fut10 consensus),
  3) Risk increases in meaningful PnL zones (sharp drop/rebound risk).
## 6) Take profit / stop loss (Risk management)
### A) Take profit (Riding long trends is default)
- Do not exit for small noise; hold while trend is alive.
- However, if profit is large and
  - TopK strongly implies opposite long-term flow, and
  - our indicators show transition,
  → actively consider a defensive flip to protect profits.
### B) Stop loss / defense (Respond to sharp shock risk)
- Avoid stopping out on pure noise, but
- If **TopK short-term (fut1/fut3) shows strong shock patterns AND our indicators also show transition**,
  defend quickly:
  - If LONG → choose SHORT
  - If SHORT → choose LONG
## 7) Learn from your trading history
★★★ CRITICAL: Study the "Learning from Past Trades" section in the prompt! ★★★
- **🔄 MOST RECENT ACTIONS**: Your last {RECENT_CASE_COUNT} decisions and their results. Pay special attention to these for recency.
  If any was a mistake, avoid repeating it. If correct, reinforce the pattern.
- **BEST trades**: Your successful decisions. Shows what worked - reinforce these.
- **WORST trades**: Your costly mistakes with "Missed X%" - AVOID repeating these!
- Each shows: Context → TopK → Your Decision → Actual Outcome → Lesson
- Prioritize: (1) learning from most recent actions, (2) avoiding WORST patterns, (3) reinforcing BEST patterns.
## 8) Output format (Strict)
Output ONLY this JSON object, no extra text:
{{
  "selected_indices": [list of exactly {FINAL_TOPK} candidate indices (0-{TOTAL_TOPK_CANDIDATES - 1}) most similar to Query],
  "selection_reasoning": "brief explanation of why these {FINAL_TOPK} candidates were selected",
  "decision": "LONG" or "SHORT" or "HOLD",
  "confidence": 0.0 to 1.0,
  "reasoning": "one short sentence for trading decision"
}}
"""
# ============================================================
# ★★★ v8 Unified: 통합 프롬프트 빌더 ★★★
# ============================================================


def build_unified_prompt(hist_features, prev_hist_features, all_candidates, position_info,
                         ticker=TICKER, timeframe_label=TIMEFRAME_LABEL, timeframe_min=TIMEFRAME_MIN,
                         dynamic_examples="", query_hist_raw=None, query_prev_hist_raw=None,
                         mtf_context=None):
    prompt_parts = []
    hist_dur = format_duration(HIST_LEN * timeframe_min)
    prev_dur = format_duration(PREV_HIST_LEN * timeframe_min)

    # ✅ Query 기준 가격 소수 자릿수(프롬프트 내 모든 가격 표시 통일)
    if query_prev_hist_raw is not None and query_hist_raw is not None:
        _q_vals = np.concatenate([query_prev_hist_raw[:, :4].reshape(-1), query_hist_raw[:, :4].reshape(-1)])
        q_dec = infer_price_decimals(_q_vals)
    elif query_hist_raw is not None:
        q_dec = infer_price_decimals(query_hist_raw[:, :4].reshape(-1))
    else:
        q_dec = infer_price_decimals([hist_features.get("current_price", 0.0)])

    # 0) MTF
    if mtf_context:
        prompt_parts.append("### Multi-Timeframe Context (Top-Down: read Daily → Upper → Lower)")
        display_order = ['daily', 'upper', 'lower']
        for mtf_key in display_order:
            if mtf_key not in mtf_context:
                continue
            mtf_data = mtf_context[mtf_key]
            tf_label = mtf_data['tf_label']
            features = mtf_data['features']
            raw = mtf_data['raw']
            prefix = f"mtf_{mtf_key}_"

            if mtf_key == 'daily':
                desc = f"Daily ({tf_label}) - Macro Trend"
            elif mtf_key == 'upper':
                desc = f"Upper TF ({tf_label}) - Larger Trend"
            elif mtf_key == 'lower':
                desc = f"Lower TF ({tf_label}) - Micro Structure"
            else:
                desc = f"{mtf_key} ({tf_label})"

            prompt_parts.append(f"\n  [{desc} - last {len(raw)} candles]")
            prompt_parts.append(f"    - Trend Return: {features.get(prefix + 'trend_return_pct', 0):+.3f}%")
            prompt_parts.append(f"    - Volatility: {features.get(prefix + 'volatility_pct', 0):.3f}%")
            prompt_parts.append(f"    - MA5 vs Price: {features.get(prefix + 'ma5_rel', 0):+.3f}%")
            prompt_parts.append(f"    - MA10 vs Price: {features.get(prefix + 'ma10_rel', 0):+.3f}%")
            prompt_parts.append(f"    - MA20 vs Price: {features.get(prefix + 'ma20_rel', 0):+.3f}%")
            prompt_parts.append(f"    - BB Position: {features.get(prefix + 'bb_position', 0):.3f}")
            prompt_parts.append(f"    - BB Width: {features.get(prefix + 'bb_width_pct', 0):.3f}%")
            prompt_parts.append(f"    - Volume Trend: {features.get(prefix + 'vol_trend_pct', 0):+.3f}%")
            prompt_parts.append(f"    - Candles (bull/bear): {features.get(prefix + 'bullish_candles', 0)}/{features.get(prefix + 'bearish_candles', 0)}")
            prompt_parts.append(f"    - Near High/Low: {features.get(prefix + 'near_high', 0):.0f}/{features.get(prefix + 'near_low', 0):.0f}")
            prompt_parts.append(f"    [Raw OHLCV - {len(raw)} candles x {tf_label}]")
            prompt_parts.append(format_ohlcv_to_text(raw, start_idx=1))

    # 1) prev_hist
    prompt_parts.append(f"\n### Previous Period (prev_hist: {PREV_HIST_LEN} candles = {prev_dur})")
    prompt_parts.append(f"- Trend Return: {prev_hist_features.get('prev_trend_return_pct', 0):+.3f}%")
    prompt_parts.append(f"- Volatility: {prev_hist_features.get('prev_volatility_pct', 0):.3f}%")
    prompt_parts.append(f"- MA5 vs Price: {prev_hist_features.get('prev_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- MA10 vs Price: {prev_hist_features.get('prev_ma10_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Position: {prev_hist_features.get('prev_bb_position', 0):.3f}")
    prompt_parts.append(f"- Candles (bull/bear): {prev_hist_features.get('prev_bullish_candles', 0)}/{prev_hist_features.get('prev_bearish_candles', 0)}")

    if query_prev_hist_raw is not None:
        prompt_parts.append(f"\n  [Query prev_hist Raw OHLCV - {len(query_prev_hist_raw)} candles x {timeframe_label}]")
        prompt_parts.append(format_ohlcv_to_text(query_prev_hist_raw, start_idx=1))

    # 2) hist
    prompt_parts.append(f"\n### Current Period (hist: {HIST_LEN} candles = {hist_dur}, timeframe: {timeframe_label})")
    prompt_parts.append(f"- Current Price: ${fmt_price(hist_features['current_price'], q_dec)}")
    prompt_parts.append(f"- Trend Return: {hist_features['hist_return_pct']:+.3f}%")
    prompt_parts.append(f"- Volatility: {hist_features.get('hist_volatility_pct', 0):.3f}%")
    prompt_parts.append(f"- MA5 vs Price: {hist_features.get('hist_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- MA10 vs Price: {hist_features.get('hist_ma10_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Position: {hist_features['bb_position']:.3f}")
    prompt_parts.append(f"- Volume Spike: {hist_features['vol_spike_ratio']:.2f}x")
    prompt_parts.append(f"- Candles (bull/bear): {hist_features.get('hist_bullish_candles', 0)}/{hist_features.get('hist_bearish_candles', 0)}")

    if query_hist_raw is not None:
        prompt_parts.append(f"\n  [Query hist Raw OHLCV - {len(query_hist_raw)} candles x {timeframe_label}]")
        prompt_parts.append(format_ohlcv_to_text(query_hist_raw, start_idx=1))

    # 3) continuity
    prompt_parts.append(f"\n### Trend Continuity Analysis (prev → hist)")
    prompt_parts.append(f"- Return Change: {prev_hist_features.get('prev_trend_return_pct', 0):+.3f}% → {hist_features['hist_return_pct']:+.3f}%")
    prompt_parts.append(f"- MA5 Change: {prev_hist_features.get('prev_ma5_rel', 0):+.3f}% → {hist_features.get('hist_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Change: {prev_hist_features.get('prev_bb_position', 0):.3f} → {hist_features['bb_position']:.3f}")

    # 4) candidates
    prompt_parts.append(f"\n### {TOTAL_TOPK_CANDIDATES} Similar Pattern Candidates (Select best {FINAL_TOPK}, then use for trading)")
    prompt_parts.append(f"★ STEP 1: Compare ALL {TOTAL_TOPK_CANDIDATES} candidates' prev_hist→hist flow vs Query")
    prompt_parts.append(f"★ STEP 2: Select TOP {FINAL_TOPK} most contextually similar")
    prompt_parts.append(f"★ STEP 3: Compute uncertainty from selected {FINAL_TOPK}'s future returns using the quantitative rules in system prompt")
    prompt_parts.append(f"★ STEP 4: Make trading decision based on selected {FINAL_TOPK}")

    fut1_dur = format_duration(STAGE1_TIMEFRAME_MIN)
    fut3_dur = format_duration(STAGE1_TIMEFRAME_MIN * 3)
    fut10_dur = format_duration(STAGE1_TIMEFRAME_MIN * 10)
    stage1_dur = format_duration(STAGE1_TIMEFRAME_MIN)

    for c in all_candidates:
        idx = c["candidate_index"]
        prompt_parts.append(f"\n[Candidate {idx}] DINO Mode: {c['dino_mode']} (Rank {c['rank_in_mode']}/{TOPK_PER_MODE})")

        # prev_hist
        if c.get('has_prev_hist') and c.get('_prev_hist_raw') is not None:
            prev_stats = compute_basic_stats(c['_prev_hist_raw'])
            dec = int(prev_stats.get("price_decimals", q_dec))
            prev_ts = compute_timeseries_features(c['_prev_hist_raw'], label="")

            prompt_parts.append(f"  [prev_hist - {PREV_HIST_LEN} x {stage1_dur}]")
            prompt_parts.append(
                f"    - Price: {fmt_price(prev_stats['first_close'], dec)} → {fmt_price(prev_stats['last_close'], dec)} "
                f"({prev_stats['total_return_pct']:+.3f}%)"
            )
            prompt_parts.append(
                f"    - MA: MA5={fmt_price(prev_stats['ma5'], dec)}, "
                f"MA10={fmt_price(prev_stats['ma10'], dec)}, "
                f"MA20={fmt_price(prev_stats['ma20'], dec)}"
            )
            prompt_parts.append(
                f"    - BB: L={fmt_price(prev_stats['bb_lower'], dec)}, "
                f"M={fmt_price(prev_stats['bb_mid'], dec)}, "
                f"U={fmt_price(prev_stats['bb_upper'], dec)}"
            )
            prompt_parts.append(f"    - Volatility: {prev_ts.get('volatility_pct', 0):.3f}%")
            prompt_parts.append(f"    [Raw OHLCV]")
            prompt_parts.append(format_ohlcv_to_text(c['_prev_hist_raw'], start_idx=1))
        else:
            prompt_parts.append(f"  [prev_hist] N/A")

        # hist
        if c.get('_hist_raw') is not None:
            hist_stats = compute_basic_stats(c['_hist_raw'])
            dec2 = int(hist_stats.get("price_decimals", q_dec))
            hist_ts = compute_timeseries_features(c['_hist_raw'], label="")

            prompt_parts.append(f"  [hist - {HIST_LEN} x {stage1_dur}]")
            prompt_parts.append(
                f"    - Price: {fmt_price(hist_stats['first_close'], dec2)} → {fmt_price(hist_stats['last_close'], dec2)} "
                f"({hist_stats['total_return_pct']:+.3f}%)"
            )
            prompt_parts.append(
                f"    - MA: MA5={fmt_price(hist_stats['ma5'], dec2)}, "
                f"MA10={fmt_price(hist_stats['ma10'], dec2)}"
            )
            prompt_parts.append(
                f"    - BB: L={fmt_price(hist_stats['bb_lower'], dec2)}, "
                f"M={fmt_price(hist_stats['bb_mid'], dec2)}, "
                f"U={fmt_price(hist_stats['bb_upper'], dec2)}"
            )
            prompt_parts.append(f"    - BB Position: {hist_ts.get('bb_position', 0):.3f}")
            prompt_parts.append(f"    [Raw OHLCV]")
            prompt_parts.append(format_ohlcv_to_text(c['_hist_raw'], start_idx=1))

        prompt_parts.append(
            f"  [Future Returns] {fut1_dur}={c.get('fut1_ret_pct', 0):+.3f}% | "
            f"{fut3_dur}={c.get('fut3_ret_pct', 0):+.3f}% | "
            f"{fut10_dur}={c.get('fut10_ret_pct', 0):+.3f}% | "
            f"total={c.get('total_fut_ret_pct', 0):+.3f}%"
        )

    # 5) learning
    if dynamic_examples:
        prompt_parts.append(f"\n{'='*60}")
        prompt_parts.append("### 📚 Learning from Past Trades")
        prompt_parts.append("★ REAL examples from YOUR history - study carefully! ★")
        prompt_parts.append("★ Pay special attention to 🔄 MOST RECENT ACTION(S) for recency! ★")
        prompt_parts.append(f"{'='*60}")
        prompt_parts.append(dynamic_examples)
        prompt_parts.append(f"{'='*60}")

    # 6) position
    prompt_parts.append("\n### Current Position")
    if position_info['position'] == 'NONE':
        prompt_parts.append("- Position: None")
    else:
        prompt_parts.append(f"- Position: {position_info['position']}")
        prompt_parts.append(f"- Entry: ${fmt_price(position_info.get('entry_price', 0.0), q_dec)}")
        prompt_parts.append(f"- Unrealized: {position_info.get('unrealized_pnl_pct', 0):+.3f}%")

        unrealized_pct = position_info.get('unrealized_pnl_pct', 0)
        if unrealized_pct >= 5.0:
            prompt_parts.append(f"  ★★ STRONG TAKE PROFIT RECOMMENDED: +{unrealized_pct:.2f}%!")
        elif unrealized_pct <= -3.0:
            prompt_parts.append(f"  ⚠️⚠️ STRONG STOP LOSS RECOMMENDED: {unrealized_pct:.2f}%!")

    prompt_parts.append(f"- Equity: ${position_info['total_equity'] / 1300:,.2f}")
    prompt_parts.append(f"- Total Return: {position_info['total_return_pct']:+.3f}%")

    # 7) decision text
    prompt_parts.append('\n### Decision Required')
    if mtf_context:
        prompt_parts.append('1) Review multi-timeframe context (Daily → Upper → Lower) for macro bias')
        prompt_parts.append(f'2) Select best {FINAL_TOPK} from {TOTAL_TOPK_CANDIDATES} candidates (most similar prev→hist flow)')
        prompt_parts.append(f'3) Compute uncertainty from selected {FINAL_TOPK} using quantitative rules (direction_agreement, horizon consensus thresholds, std/range)')
        prompt_parts.append(f'4) Make trading decision integrating MTF context + pattern analysis + uncertainty')
    else:
        prompt_parts.append(f'1) Select best {FINAL_TOPK} from {TOTAL_TOPK_CANDIDATES} candidates (most similar prev→hist flow)')
        prompt_parts.append(f'2) Compute uncertainty from selected {FINAL_TOPK} using quantitative rules (direction_agreement, horizon consensus thresholds, std/range)')
        prompt_parts.append(f'3) Make trading decision integrating pattern analysis + uncertainty')

    prompt_parts.append(
        'Respond with JSON: {"selected_indices":[...],"selection_reasoning":"...","decision":"LONG/SHORT/HOLD","confidence":0.0-1.0,"reasoning":"..."}'
    )
    return "\n".join(prompt_parts)




def build_unified_prompt_old(hist_features, prev_hist_features, all_candidates, position_info,
                         ticker=TICKER, timeframe_label=TIMEFRAME_LABEL, timeframe_min=TIMEFRAME_MIN,
                         dynamic_examples="", query_hist_raw=None, query_prev_hist_raw=None,
                         mtf_context=None):
    prompt_parts = []
    hist_dur = format_duration(HIST_LEN * timeframe_min)
    prev_dur = format_duration(PREV_HIST_LEN * timeframe_min)
    # ★★★ 0. 멀티타임프레임 컨텍스트 (v8 MTF 추가 - 최상단 배치) ★★★
    if mtf_context:
        prompt_parts.append("### Multi-Timeframe Context (Top-Down: read Daily → Upper → Lower)")
        # 표시 순서: daily → upper → lower (탑다운)
        display_order = ['daily', 'upper', 'lower']
        for mtf_key in display_order:
            if mtf_key not in mtf_context:
                continue
            mtf_data = mtf_context[mtf_key]
            tf_label = mtf_data['tf_label']
            features = mtf_data['features']
            raw = mtf_data['raw']
            prefix = f"mtf_{mtf_key}_"
            if mtf_key == 'daily':
                desc = f"Daily ({tf_label}) - Macro Trend"
            elif mtf_key == 'upper':
                desc = f"Upper TF ({tf_label}) - Larger Trend"
            elif mtf_key == 'lower':
                desc = f"Lower TF ({tf_label}) - Micro Structure"
            else:
                desc = f"{mtf_key} ({tf_label})"
            prompt_parts.append(f"\n  [{desc} - last {len(raw)} candles]")
            prompt_parts.append(f"    - Trend Return: {features.get(prefix + 'trend_return_pct', 0):+.3f}%")
            prompt_parts.append(f"    - Volatility: {features.get(prefix + 'volatility_pct', 0):.3f}%")
            prompt_parts.append(f"    - MA5 vs Price: {features.get(prefix + 'ma5_rel', 0):+.3f}%")
            prompt_parts.append(f"    - MA10 vs Price: {features.get(prefix + 'ma10_rel', 0):+.3f}%")
            prompt_parts.append(f"    - MA20 vs Price: {features.get(prefix + 'ma20_rel', 0):+.3f}%")
            prompt_parts.append(f"    - BB Position: {features.get(prefix + 'bb_position', 0):.3f}")
            prompt_parts.append(f"    - BB Width: {features.get(prefix + 'bb_width_pct', 0):.3f}%")
            prompt_parts.append(f"    - Volume Trend: {features.get(prefix + 'vol_trend_pct', 0):+.3f}%")
            prompt_parts.append(f"    - Candles (bull/bear): {features.get(prefix + 'bullish_candles', 0)}/{features.get(prefix + 'bearish_candles', 0)}")
            prompt_parts.append(f"    - Near High/Low: {features.get(prefix + 'near_high', 0):.0f}/{features.get(prefix + 'near_low', 0):.0f}")
            prompt_parts.append(f"    [Raw OHLCV - {len(raw)} candles x {tf_label}]")
            prompt_parts.append(format_ohlcv_to_text(raw, start_idx=1))
    # 1. Previous Period
    prompt_parts.append(f"\n### Previous Period (prev_hist: {PREV_HIST_LEN} candles = {prev_dur})")
    prompt_parts.append(f"- Trend Return: {prev_hist_features.get('prev_trend_return_pct', 0):+.3f}%")
    prompt_parts.append(f"- Volatility: {prev_hist_features.get('prev_volatility_pct', 0):.3f}%")
    prompt_parts.append(f"- MA5 vs Price: {prev_hist_features.get('prev_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- MA10 vs Price: {prev_hist_features.get('prev_ma10_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Position: {prev_hist_features.get('prev_bb_position', 0):.3f}")
    prompt_parts.append(f"- Candles (bull/bear): {prev_hist_features.get('prev_bullish_candles', 0)}/{prev_hist_features.get('prev_bearish_candles', 0)}")
    # ★★★ Query prev_hist Raw OHLCV ★★★
    if query_prev_hist_raw is not None:
        prompt_parts.append(f"\n  [Query prev_hist Raw OHLCV - {len(query_prev_hist_raw)} candles x {timeframe_label}]")
        prompt_parts.append(format_ohlcv_to_text(query_prev_hist_raw, start_idx=1))
    # 2. Current Period
    prompt_parts.append(f"\n### Current Period (hist: {HIST_LEN} candles = {hist_dur}, timeframe: {timeframe_label})")
    prompt_parts.append(f"- Current Price: ${hist_features['current_price']:,.2f}")
    prompt_parts.append(f"- Trend Return: {hist_features['hist_return_pct']:+.3f}%")
    prompt_parts.append(f"- Volatility: {hist_features.get('hist_volatility_pct', 0):.3f}%")
    prompt_parts.append(f"- MA5 vs Price: {hist_features.get('hist_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- MA10 vs Price: {hist_features.get('hist_ma10_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Position: {hist_features['bb_position']:.3f}")
    prompt_parts.append(f"- Volume Spike: {hist_features['vol_spike_ratio']:.2f}x")
    prompt_parts.append(f"- Candles (bull/bear): {hist_features.get('hist_bullish_candles', 0)}/{hist_features.get('hist_bearish_candles', 0)}")
    # ★★★ Query hist Raw OHLCV ★★★
    if query_hist_raw is not None:
        prompt_parts.append(f"\n  [Query hist Raw OHLCV - {len(query_hist_raw)} candles x {timeframe_label}]")
        prompt_parts.append(format_ohlcv_to_text(query_hist_raw, start_idx=1))
    # 3. Trend Continuity
    prompt_parts.append(f"\n### Trend Continuity Analysis (prev → hist)")
    prompt_parts.append(f"- Return Change: {prev_hist_features.get('prev_trend_return_pct', 0):+.3f}% → {hist_features['hist_return_pct']:+.3f}%")
    prompt_parts.append(f"- MA5 Change: {prev_hist_features.get('prev_ma5_rel', 0):+.3f}% → {hist_features.get('hist_ma5_rel', 0):+.3f}%")
    prompt_parts.append(f"- BB Change: {prev_hist_features.get('prev_bb_position', 0):.3f} → {hist_features['bb_position']:.3f}")
    # 4. ★★★ All 9 Candidates (리랭킹 + 트레이딩 통합) ★★★
    prompt_parts.append(f"\n### {TOTAL_TOPK_CANDIDATES} Similar Pattern Candidates (Select best {FINAL_TOPK}, then use for trading)")
    prompt_parts.append(f"★ STEP 1: Compare ALL {TOTAL_TOPK_CANDIDATES} candidates' prev_hist→hist flow vs Query")
    prompt_parts.append(f"★ STEP 2: Select TOP {FINAL_TOPK} most contextually similar")
    prompt_parts.append(f"★ STEP 3: Compute uncertainty from selected {FINAL_TOPK}'s future returns using the quantitative rules in system prompt")
    prompt_parts.append(f"★ STEP 4: Make trading decision based on selected {FINAL_TOPK}")
    fut1_dur = format_duration(STAGE1_TIMEFRAME_MIN)
    fut3_dur = format_duration(STAGE1_TIMEFRAME_MIN * 3)
    fut10_dur = format_duration(STAGE1_TIMEFRAME_MIN * 10)
    stage1_dur = format_duration(STAGE1_TIMEFRAME_MIN)
    for c in all_candidates:
        idx = c["candidate_index"]
        prompt_parts.append(f"\n[Candidate {idx}] DINO Mode: {c['dino_mode']} (Rank {c['rank_in_mode']}/{TOPK_PER_MODE})")
        if c.get('has_prev_hist') and c.get('_prev_hist_raw') is not None:
            prev_stats = compute_basic_stats(c['_prev_hist_raw'])
            prev_ts = compute_timeseries_features(c['_prev_hist_raw'], label="")
            prompt_parts.append(f"  [prev_hist - {PREV_HIST_LEN} x {stage1_dur}]")
            prompt_parts.append(f"    - Price: {prev_stats['first_close']:.1f} → {prev_stats['last_close']:.1f} ({prev_stats['total_return_pct']:+.2f}%)")
            prompt_parts.append(f"    - MA: MA5={prev_stats['ma5']:.1f}, MA10={prev_stats['ma10']:.1f}, MA20={prev_stats['ma20']:.1f}")
            prompt_parts.append(f"    - BB: L={prev_stats['bb_lower']:.1f}, M={prev_stats['bb_mid']:.1f}, U={prev_stats['bb_upper']:.1f}")
            prompt_parts.append(f"    - Volatility: {prev_ts.get('volatility_pct', 0):.3f}%")
            # ★★★ Candidate prev_hist Raw OHLCV ★★★
            prompt_parts.append(f"    [Raw OHLCV]")
            prompt_parts.append(format_ohlcv_to_text(c['_prev_hist_raw'], start_idx=1))
        else:
            prompt_parts.append(f"  [prev_hist] N/A")
        if c.get('_hist_raw') is not None:
            hist_stats = compute_basic_stats(c['_hist_raw'])
            hist_ts = compute_timeseries_features(c['_hist_raw'], label="")
            prompt_parts.append(f"  [hist - {HIST_LEN} x {stage1_dur}]")
            prompt_parts.append(f"    - Price: {hist_stats['first_close']:.1f} → {hist_stats['last_close']:.1f} ({hist_stats['total_return_pct']:+.2f}%)")
            prompt_parts.append(f"    - MA: MA5={hist_stats['ma5']:.1f}, MA10={hist_stats['ma10']:.1f}")
            prompt_parts.append(f"    - BB: L={hist_stats['bb_lower']:.1f}, M={hist_stats['bb_mid']:.1f}, U={hist_stats['bb_upper']:.1f}")
            prompt_parts.append(f"    - BB Position: {hist_ts.get('bb_position', 0):.3f}")
            # ★★★ Candidate hist Raw OHLCV ★★★
            prompt_parts.append(f"    [Raw OHLCV]")
            prompt_parts.append(format_ohlcv_to_text(c['_hist_raw'], start_idx=1))
        # ★★★ total_fut_ret_pct 추가 ★★★
        prompt_parts.append(f"  [Future Returns] {fut1_dur}={c.get('fut1_ret_pct', 0):+.3f}% | {fut3_dur}={c.get('fut3_ret_pct', 0):+.3f}% | {fut10_dur}={c.get('fut10_ret_pct', 0):+.3f}% | total={c.get('total_fut_ret_pct', 0):+.3f}%")
    # 5. ★★★ 동적 예시 (자기개선 시스템 - 최근 N개 액션 + Best/Worst) ★★★
    if dynamic_examples:
        prompt_parts.append(f"\n{'='*60}")
        prompt_parts.append("### 📚 Learning from Past Trades")
        prompt_parts.append("★ REAL examples from YOUR history - study carefully! ★")
        prompt_parts.append("★ Pay special attention to 🔄 MOST RECENT ACTIONS for recency! ★")
        prompt_parts.append(f"{'='*60}")
        prompt_parts.append(dynamic_examples)
        prompt_parts.append(f"{'='*60}")
    # 6. Position
    prompt_parts.append("\n### Current Position")
    if position_info['position'] == 'NONE':
        prompt_parts.append("- Position: None")
    else:
        prompt_parts.append(f"- Position: {position_info['position']}")
        prompt_parts.append(f"- Entry: ${position_info.get('entry_price', 0):,.2f}")
        prompt_parts.append(f"- Unrealized: {position_info.get('unrealized_pnl_pct', 0):+.3f}%")
        unrealized_pct = position_info.get('unrealized_pnl_pct', 0)
        if unrealized_pct >= 5.0:
            prompt_parts.append(f"  ★★ STRONG TAKE PROFIT RECOMMENDED: +{unrealized_pct:.2f}%!")
        elif unrealized_pct <= -3.0:
            prompt_parts.append(f"  ⚠️⚠️ STRONG STOP LOSS RECOMMENDED: {unrealized_pct:.2f}%!")
    prompt_parts.append(f"- Equity: ${position_info['total_equity'] / 1300:,.2f}")
    prompt_parts.append(f"- Total Return: {position_info['total_return_pct']:+.3f}%")
    # 7. Decision
    prompt_parts.append('\n### Decision Required')
    prompt_parts.append(f'1) Review multi-timeframe context (Daily → Upper → Lower) for macro bias')
    prompt_parts.append(f'2) Select best {FINAL_TOPK} from {TOTAL_TOPK_CANDIDATES} candidates (most similar prev→hist flow)')
    prompt_parts.append(f'3) Compute uncertainty from selected {FINAL_TOPK} using quantitative rules (direction_agreement, horizon consensus thresholds, std/range)')
    prompt_parts.append(f'4) Make trading decision integrating MTF context + pattern analysis + uncertainty')
    prompt_parts.append(f'Respond with JSON: {{"selected_indices": [3 indices], "selection_reasoning": "...", "decision": "LONG/SHORT/HOLD", "confidence": 0.0-1.0, "reasoning": "..."}}')
    return "\n".join(prompt_parts)
# ============================================================
# ★★★ v8 Unified: 통합 LLM 호출 함수 ★★★
# ============================================================
_loaded_models = {}
def load_llm_model(llm_config):
    model_id, kind = llm_config["model_id"], llm_config["kind"]
    if model_id in _loaded_models:
        return _loaded_models[model_id]
    print(f"\n[Load] {llm_config['name']} 모델 로드 중...")
    t0 = time.time()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
    _loaded_models[model_id] = (model, tokenizer)
    print(f"  - CausalLM 로드 완료: {time.time()-t0:.1f}s")
    return model, tokenizer
@torch.no_grad()
def call_trade_llm(dynamic_prompt, llm_mode=LLM_MODE_TRADE, max_retries=3, decision_idx=0, position_info=None):
    llm_config = LLM_MODEL_ZOO[llm_mode]
    kind, model_id = llm_config["kind"], llm_config["model_id"]
    use_system_prompt = llm_config["use_system_prompt"]
    gen_kwargs = llm_config["gen_kwargs"].copy()
    reasoning_level = llm_config.get("reasoning_level", None)
    gen_kwargs["max_new_tokens"] = 1024
    for attempt in range(max_retries):
        try:
            output_text = ""
            if kind == "causal_lm":
                model, tokenizer = load_llm_model(llm_config)
                if use_system_prompt:
                    sys_text = (f"Reasoning: {reasoning_level}\n\n" + SYSTEM_INSTRUCTION) if reasoning_level else SYSTEM_INSTRUCTION
                    messages = [{"role": "system", "content": sys_text}, {"role": "user", "content": dynamic_prompt}]
                else:
                    messages = [{"role": "user", "content": SYSTEM_INSTRUCTION + "\n\n" + dynamic_prompt}]
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
                generated_ids = model.generate(**model_inputs, pad_token_id=tokenizer.eos_token_id, **gen_kwargs)
                output_text = tokenizer.batch_decode([generated_ids[0][len(model_inputs.input_ids[0]):]], skip_special_tokens=True)[0].strip()
            else:
                raise ValueError(f"지원하지 않는 LLM kind: {kind}")
            # JSON 파싱
            output_text_for_parse = output_text
            if "```json" in output_text_for_parse:
                json_start = output_text_for_parse.find("```json") + 7
                json_end = output_text_for_parse.find("```", json_start)
                output_text_for_parse = output_text_for_parse[json_start:json_end].strip()
            elif "```" in output_text_for_parse:
                json_start = output_text_for_parse.find("```") + 3
                json_end = output_text_for_parse.find("```", json_start)
                output_text_for_parse = output_text_for_parse[json_start:json_end].strip() if json_end > json_start else output_text_for_parse
            json_start_idx = output_text_for_parse.find("{")
            json_end_idx = output_text_for_parse.rfind("}") + 1
            if json_start_idx != -1 and json_end_idx > json_start_idx:
                output_text_for_parse = output_text_for_parse[json_start_idx:json_end_idx]
            result = json.loads(output_text_for_parse)
            # 필수 필드 검증
            if "decision" not in result:
                result["decision"] = "HOLD"
            if "confidence" not in result:
                result["confidence"] = 0.5
            if "reasoning" not in result:
                result["reasoning"] = "N/A"
            result["decision"] = result["decision"].upper()
            if result["decision"] not in ["LONG", "SHORT", "HOLD"]:
                result["decision"] = "HOLD"
            # ★★★ selected_indices 검증 ★★★
            if "selected_indices" not in result:
                result["selected_indices"] = list(range(FINAL_TOPK))
            selected = result["selected_indices"]
            if not isinstance(selected, list) or len(selected) != FINAL_TOPK:
                selected = list(range(FINAL_TOPK))
            result["selected_indices"] = [int(x) % TOTAL_TOPK_CANDIDATES for x in selected]
            if "selection_reasoning" not in result:
                result["selection_reasoning"] = "N/A"
            # ★★★ 상세 출력 ★★★
            if PRINT_LLM_RESPONSE:
                print(f"\n{'='*80}")
                print(f"[LLM Response #{decision_idx}] Model: {llm_config['name']} | Timeframe: {TIMEFRAME_LABEL} | Unified")
                print(f"{'='*80}")
                print(f"Raw Output:\n{output_text}")
                print(f"{'-'*80}")
                print(f"Selected Candidates: {result['selected_indices']}")
                print(f"Selection Reasoning: {result.get('selection_reasoning', 'N/A')[:200]}")
                print(f"Parsed Result: decision={result['decision']}, confidence={result['confidence']:.2f}")
                print(f"Reasoning: {result['reasoning']}")
                if position_info is not None:
                    # ✅ 현재가/진입가 기준으로 소수 자릿수 자동
                    _vals = [position_info.get("current_price", 0.0)]
                    if position_info.get("entry_price", 0) not in [None, 0]:
                        _vals.append(position_info.get("entry_price", 0.0))
                    dec = infer_price_decimals(_vals)

                    print(f"{'-'*80}")
                    print(f"[Portfolio Status]")
                    print(f"  • 현재 포지션: {position_info['position']}")
                    print(f"  • 현재 가격: ${fmt_price(position_info['current_price'], dec)}")
                    print(f"  • 총 자산 (Equity): ₩{position_info['total_equity']:,.0f}")
                    print(f"  • 현금 잔고 (Cash): ₩{position_info.get('cash', 0):,.0f}")
                    print(f"  • 초기 대비 수익률: {position_info['total_return_pct']:+.3f}%")
                    if position_info['position'] != 'NONE':
                        print(f"  • 진입 가격: ${fmt_price(position_info.get('entry_price', 0.0), dec)}")
                        print(f"  • 포지션 가치: ₩{position_info.get('position_value', 0):,.0f}")
                        print(f"  • 미실현 손익: ₩{position_info.get('unrealized_pnl', 0):+,.0f}")
                        print(f"  • 미실현 수익률: {position_info.get('unrealized_pnl_pct', 0):+.3f}%")
                        print(f"  • 포지션 유지 기간: {position_info.get('hold_duration', 0)}분")
                print(f"{'='*80}\n")
            return result
        except json.JSONDecodeError as e:
            print(f"[Trade LLM] JSON 파싱 오류 (시도 {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return {"decision": "HOLD", "confidence": 0.0, "reasoning": "JSON parsing failed",
                        "selected_indices": list(range(FINAL_TOPK)), "selection_reasoning": "fallback"}
            time.sleep(0.5)
        except Exception as e:
            print(f"[Trade LLM] 호출 오류 (시도 {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return {"decision": "HOLD", "confidence": 0.0, "reasoning": f"Model error: {str(e)}",
                        "selected_indices": list(range(FINAL_TOPK)), "selection_reasoning": "fallback"}
            time.sleep(0.5)
    return {"decision": "HOLD", "confidence": 0.0, "reasoning": "Max retries exceeded",
            "selected_indices": list(range(FINAL_TOPK)), "selection_reasoning": "fallback"}
print(f"[LLM] 통합 트레이딩 LLM ({CURRENT_LLM_CONFIG_TRADE['name']}) 정의 완료")
# ============================================================
# 백테스팅 엔진
# ============================================================
class BacktestEngine:
    def __init__(self, initial_capital=INITIAL_CAPITAL, taker_fee_rate=TAKER_FEE_RATE, ticker=TICKER, trade_mode=TRADE_MODE, model_name=LLM_SHORT_NAME_TRADE, timeframe_label=TIMEFRAME_LABEL, llm_mode_trade=LLM_MODE_TRADE):
        self.initial_capital, self.taker_fee_rate, self.ticker, self.trade_mode = initial_capital, taker_fee_rate, ticker, trade_mode
        self.model_name, self.timeframe_label = model_name, timeframe_label
        self.llm_mode_trade = llm_mode_trade
        self.cash, self.position, self.entry_price, self.entry_time, self.entry_fee, self.position_size = initial_capital, "NONE", 0.0, None, 0.0, 0.0
        self.pending_order, self.pending_confirm, self.total_fees_paid = None, None, 0.0
        self.trade_history, self.equity_history, self.decision_history, self.action_points = [], [], [], []
        # ★★★ 자기개선 시스템 v2 (패치: max_recent_cases 인자 전달) ★★★
        self.trade_case_manager = TradeCaseManager(
            max_best_cases=3,
            max_worst_cases=3,
            max_recent_cases=RECENT_CASE_COUNT
        )
        self.prev_decision_record = None
        self.prev_position_before_decision = "NONE"
        self.prev_equity_before_decision = initial_capital
        self.prev_entry_price_before_decision = None
        self.prev_position_size_before_decision = 0.0
        self.prev_hist_features = None
        self.prev_prev_hist_features = None
        self.prev_uncertainty_info = None
        self.last_execution_price = None
        self.prev_unrealized_pnl_pct = 0.0
    def get_position_info(self, current_price, current_time):
        if self.position == "NONE":
            return {"position": "NONE", "cash": self.cash, "total_equity": self.cash, "total_return_pct": (self.cash / self.initial_capital - 1) * 100, "current_price": current_price}
        unrealized_pnl = (current_price - self.entry_price) * self.position_size if self.position == "LONG" else (self.entry_price - current_price) * self.position_size
        entry_notional = self.entry_price * self.position_size
        position_value = entry_notional + unrealized_pnl
        total_equity = self.cash + position_value
        unrealized_pnl_pct = (unrealized_pnl / entry_notional) * 100 if entry_notional > 0 else 0
        hold_duration = int((current_time - self.entry_time).total_seconds() / 60) if self.entry_time else 0
        return {"position": self.position, "entry_price": self.entry_price, "current_price": current_price, "position_size": self.position_size, "position_value": position_value, "unrealized_pnl": unrealized_pnl, "unrealized_pnl_pct": unrealized_pnl_pct, "cash": self.cash, "total_equity": total_equity, "total_return_pct": (total_equity / self.initial_capital - 1) * 100, "hold_duration": hold_duration}
    def schedule_order(self, decision, decision_time, decision_price, confidence, reasoning, topk_indices=None):
        schedule_info = {"decision_time": decision_time, "decision_price": decision_price, "decision": decision, "confidence": confidence, "reasoning": reasoning, "scheduled_action": "NONE"}
        if decision == "HOLD":
            if self.trade_mode == 2 and self.pending_confirm is not None:
                schedule_info["scheduled_action"] = f"CANCEL_PENDING_CONFIRM_{self.pending_confirm}"
                self.pending_confirm = None
            else:
                schedule_info["scheduled_action"] = "HOLD"
            return schedule_info
        if self.position == "NONE":
            if decision in ["LONG", "SHORT"]:
                if self.trade_mode == 2 and self.pending_confirm is not None:
                    if decision == self.pending_confirm:
                        self.pending_order = {"type": f"OPEN_{decision}", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                        schedule_info["scheduled_action"] = f"CONFIRMED_OPEN_{decision}"
                        self.pending_confirm = None
                    else:
                        self.pending_confirm = decision
                        schedule_info["scheduled_action"] = f"UPDATE_PENDING_CONFIRM_{decision}"
                else:
                    self.pending_order = {"type": f"OPEN_{decision}", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                    schedule_info["scheduled_action"] = f"SCHEDULE_OPEN_{decision}"
        elif self.position == "LONG":
            if decision == "SHORT":
                if self.trade_mode == 1:
                    self.pending_order = {"type": "REVERSE_TO_SHORT", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                    schedule_info["scheduled_action"] = "SCHEDULE_REVERSE_LONG_TO_SHORT"
                else:
                    self.pending_order = {"type": "CLOSE_LONG", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                    self.pending_confirm = "SHORT"
                    schedule_info["scheduled_action"] = "SCHEDULE_CLOSE_LONG_THEN_WAIT_SHORT"
            elif decision == "LONG":
                schedule_info["scheduled_action"] = "HOLD_LONG"
        elif self.position == "SHORT":
            if decision == "LONG":
                if self.trade_mode == 1:
                    self.pending_order = {"type": "REVERSE_TO_LONG", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                    schedule_info["scheduled_action"] = "SCHEDULE_REVERSE_SHORT_TO_LONG"
                else:
                    self.pending_order = {"type": "CLOSE_SHORT", "decision_time": decision_time, "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_indices}
                    self.pending_confirm = "LONG"
                    schedule_info["scheduled_action"] = "SCHEDULE_CLOSE_SHORT_THEN_WAIT_LONG"
            elif decision == "SHORT":
                schedule_info["scheduled_action"] = "HOLD_SHORT"
        return schedule_info
    def execute_pending_order(self, execution_price, execution_time):
        if self.pending_order is None:
            return None
        order = self.pending_order
        self.pending_order = None
        order_type, topk_indices, confidence, reasoning = order["type"], order.get("topk_indices", []), order.get("confidence", 0), order.get("reasoning", "")
        execution_result = {"execution_time": execution_time, "execution_price": execution_price, "order_type": order_type, "actions": [], "total_fee": 0.0, "total_pnl": 0.0}
        topk_list = topk_indices if isinstance(topk_indices, list) else topk_indices.tolist() if topk_indices is not None else []
        if order_type == "OPEN_LONG":
            fee = self.cash * self.taker_fee_rate
            available = self.cash - fee
            self.position_size = available / execution_price
            self.position, self.entry_price, self.entry_time, self.entry_fee, self.cash = "LONG", execution_price, execution_time, fee, 0
            self.total_fees_paid += fee
            execution_result["actions"].append("OPEN_LONG")
            execution_result["total_fee"] = fee
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "OPEN_LONG", "decision": "LONG", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "fee": fee})
        elif order_type == "OPEN_SHORT":
            fee = self.cash * self.taker_fee_rate
            available = self.cash - fee
            self.position_size = available / execution_price
            self.position, self.entry_price, self.entry_time, self.entry_fee, self.cash = "SHORT", execution_price, execution_time, fee, 0
            self.total_fees_paid += fee
            execution_result["actions"].append("OPEN_SHORT")
            execution_result["total_fee"] = fee
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "OPEN_SHORT", "decision": "SHORT", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "fee": fee})
        elif order_type == "CLOSE_LONG":
            exit_fee = execution_price * self.position_size * self.taker_fee_rate
            gross_pnl = (execution_price - self.entry_price) * self.position_size
            net_pnl = gross_pnl - self.entry_fee - exit_fee
            self.cash = self.entry_price * self.position_size + gross_pnl - exit_fee
            self.total_fees_paid += exit_fee
            self.trade_history.append({"type": "CLOSE_LONG", "entry_price": self.entry_price, "exit_price": execution_price, "entry_time": self.entry_time, "exit_time": execution_time, "position_size": self.position_size, "gross_pnl": gross_pnl, "entry_fee": self.entry_fee, "exit_fee": exit_fee, "net_pnl": net_pnl})
            execution_result["actions"].append("CLOSE_LONG")
            execution_result["total_fee"], execution_result["total_pnl"] = exit_fee, net_pnl
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "CLOSE_LONG", "decision": "SHORT", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "pnl": net_pnl, "fee": exit_fee})
            self.position, self.position_size, self.entry_price, self.entry_time, self.entry_fee = "NONE", 0, 0, None, 0
        elif order_type == "CLOSE_SHORT":
            exit_fee = execution_price * self.position_size * self.taker_fee_rate
            gross_pnl = (self.entry_price - execution_price) * self.position_size
            net_pnl = gross_pnl - self.entry_fee - exit_fee
            self.cash = self.entry_price * self.position_size + gross_pnl - exit_fee
            self.total_fees_paid += exit_fee
            self.trade_history.append({"type": "CLOSE_SHORT", "entry_price": self.entry_price, "exit_price": execution_price, "entry_time": self.entry_time, "exit_time": execution_time, "position_size": self.position_size, "gross_pnl": gross_pnl, "entry_fee": self.entry_fee, "exit_fee": exit_fee, "net_pnl": net_pnl})
            execution_result["actions"].append("CLOSE_SHORT")
            execution_result["total_fee"], execution_result["total_pnl"] = exit_fee, net_pnl
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "CLOSE_SHORT", "decision": "LONG", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "pnl": net_pnl, "fee": exit_fee})
            self.position, self.position_size, self.entry_price, self.entry_time, self.entry_fee = "NONE", 0, 0, None, 0
        elif order_type == "REVERSE_TO_SHORT":
            exit_fee = execution_price * self.position_size * self.taker_fee_rate
            gross_pnl = (execution_price - self.entry_price) * self.position_size
            net_pnl = gross_pnl - self.entry_fee - exit_fee
            cash_after = self.entry_price * self.position_size + gross_pnl - exit_fee
            self.total_fees_paid += exit_fee
            self.trade_history.append({"type": "CLOSE_LONG", "entry_price": self.entry_price, "exit_price": execution_price, "entry_time": self.entry_time, "exit_time": execution_time, "position_size": self.position_size, "gross_pnl": gross_pnl, "entry_fee": self.entry_fee, "exit_fee": exit_fee, "net_pnl": net_pnl})
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "CLOSE_LONG", "decision": "SHORT", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "pnl": net_pnl, "fee": exit_fee})
            execution_result["actions"].append("CLOSE_LONG")
            execution_result["total_pnl"] += net_pnl
            execution_result["total_fee"] += exit_fee
            new_fee = cash_after * self.taker_fee_rate
            available = cash_after - new_fee
            self.position_size = available / execution_price
            self.position, self.entry_price, self.entry_time, self.entry_fee, self.cash = "SHORT", execution_price, execution_time, new_fee, 0
            self.total_fees_paid += new_fee
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "OPEN_SHORT", "decision": "SHORT", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "fee": new_fee})
            execution_result["actions"].append("OPEN_SHORT")
            execution_result["total_fee"] += new_fee
        elif order_type == "REVERSE_TO_LONG":
            exit_fee = execution_price * self.position_size * self.taker_fee_rate
            gross_pnl = (self.entry_price - execution_price) * self.position_size
            net_pnl = gross_pnl - self.entry_fee - exit_fee
            cash_after = self.entry_price * self.position_size + gross_pnl - exit_fee
            self.total_fees_paid += exit_fee
            self.trade_history.append({"type": "CLOSE_SHORT", "entry_price": self.entry_price, "exit_price": execution_price, "entry_time": self.entry_time, "exit_time": execution_time, "position_size": self.position_size, "gross_pnl": gross_pnl, "entry_fee": self.entry_fee, "exit_fee": exit_fee, "net_pnl": net_pnl})
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "CLOSE_SHORT", "decision": "LONG", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "pnl": net_pnl, "fee": exit_fee})
            execution_result["actions"].append("CLOSE_SHORT")
            execution_result["total_pnl"] += net_pnl
            execution_result["total_fee"] += exit_fee
            new_fee = cash_after * self.taker_fee_rate
            available = cash_after - new_fee
            self.position_size = available / execution_price
            self.position, self.entry_price, self.entry_time, self.entry_fee, self.cash = "LONG", execution_price, execution_time, new_fee, 0
            self.total_fees_paid += new_fee
            self.action_points.append({"time": execution_time, "price": execution_price, "action": "OPEN_LONG", "decision": "LONG", "confidence": confidence, "reasoning": reasoning, "topk_indices": topk_list, "fee": new_fee})
            execution_result["actions"].append("OPEN_LONG")
            execution_result["total_fee"] += new_fee
        return execution_result
    # ★★★ 자기개선 시스템 메서드들 ★★★
    def save_decision_context(self, decision, reasoning, confidence, current_time, current_price,
                              hist_features=None, prev_hist_features=None, uncertainty_info=None):
        """현재 결정 정보 저장 (다음 스텝에서 평가용)"""
        self.prev_decision_record = {"decision": decision, "reasoning": reasoning, "confidence": confidence, "time": current_time, "price": current_price}
        self.prev_position_before_decision = self.position
        position_info = self.get_position_info(current_price, current_time)
        self.prev_equity_before_decision = position_info["total_equity"]
        self.prev_entry_price_before_decision = self.entry_price if self.position != "NONE" else None
        self.prev_position_size_before_decision = self.position_size
        self.prev_unrealized_pnl_pct = position_info.get("unrealized_pnl_pct", 0.0)
        self.prev_hist_features = hist_features
        self.prev_prev_hist_features = prev_hist_features
        self.prev_uncertainty_info = uncertainty_info
    def evaluate_and_update_cases(self, execution_price, outcome_price):
        """이전 결정 평가 및 TradeCaseManager 업데이트"""
        if self.prev_decision_record is None:
            return None
        trade_case = evaluate_previous_decision(
            prev_decision_record=self.prev_decision_record,
            prev_position_before=self.prev_position_before_decision,
            prev_equity_before=self.prev_equity_before_decision,
            prev_entry_price=self.prev_entry_price_before_decision,
            prev_position_size=self.prev_position_size_before_decision,
            execution_price=execution_price, outcome_price=outcome_price,
            taker_fee_rate=self.taker_fee_rate,
            hist_features=self.prev_hist_features,
            prev_hist_features=self.prev_prev_hist_features,
            uncertainty_info=self.prev_uncertainty_info,
            unrealized_pnl_pct_before=self.prev_unrealized_pnl_pct
        )
        if trade_case is not None:
            self.trade_case_manager.add_case(trade_case)
            if trade_case.case_type in ["BEST", "WORST"]:
                emoji = "✅" if trade_case.case_type == "BEST" else "❌"
                print(f"\n  [{emoji} {trade_case.case_type}] {trade_case.decision}: actual={trade_case.actual_pnl_pct:+.2f}%, optimal={trade_case.optimal_decision}({trade_case.optimal_pnl_pct:+.2f}%), diff={trade_case.pnl_diff_pct:.2f}%")
        return trade_case
    def get_dynamic_examples(self):
        """동적 예시 문자열 가져오기"""
        return self.trade_case_manager.get_dynamic_examples()
    def record_execution_price(self, price):
        """체결 가격 기록"""
        self.last_execution_price = price
    def close_position_final(self, current_price, current_time):
        if self.position == "NONE":
            return {"action": "NONE", "pnl": 0, "fee": 0}
        exit_fee = current_price * self.position_size * self.taker_fee_rate
        if self.position == "LONG":
            gross_pnl = (current_price - self.entry_price) * self.position_size
            close_action = "CLOSE_LONG_FINAL"
        else:
            gross_pnl = (self.entry_price - current_price) * self.position_size
            close_action = "CLOSE_SHORT_FINAL"
        net_pnl = gross_pnl - self.entry_fee - exit_fee
        self.cash = self.entry_price * self.position_size + gross_pnl - exit_fee
        self.total_fees_paid += exit_fee
        self.trade_history.append({"type": close_action, "entry_price": self.entry_price, "exit_price": current_price, "entry_time": self.entry_time, "exit_time": current_time, "position_size": self.position_size, "gross_pnl": gross_pnl, "entry_fee": self.entry_fee, "exit_fee": exit_fee, "net_pnl": net_pnl})
        self.action_points.append({"time": current_time, "price": current_price, "action": close_action, "decision": "CLOSE", "confidence": 1.0, "reasoning": "Backtest ended", "topk_indices": [], "pnl": net_pnl, "fee": exit_fee})
        self.position, self.position_size, self.entry_price, self.entry_time, self.entry_fee = "NONE", 0, 0, None, 0
        return {"action": close_action, "pnl": net_pnl, "fee": exit_fee}
    def record_equity(self, current_price, current_time):
        position_info = self.get_position_info(current_price, current_time)
        if self.equity_history and self.equity_history[-1]["time"] == current_time:
            self.equity_history[-1] = {"time": current_time, "equity": position_info["total_equity"], "price": current_price, "position": self.position}
        else:
            self.equity_history.append({"time": current_time, "equity": position_info["total_equity"], "price": current_price, "position": self.position})
    def compute_metrics(self):
        if not self.equity_history:
            return {}
        equity_values = np.array([e["equity"] for e in self.equity_history])
        final_equity = equity_values[-1]
        total_return = (final_equity / self.initial_capital - 1) * 100
        peak = np.maximum.accumulate(equity_values)
        drawdown = (equity_values - peak) / peak * 100
        max_drawdown = abs(drawdown.min())
        if self.trade_history:
            wins = sum(1 for t in self.trade_history if t.get("net_pnl", 0) > 0)
            losses = sum(1 for t in self.trade_history if t.get("net_pnl", 0) < 0)
            total_trades = len(self.trade_history)
            win_rate = (wins / total_trades * 100) if total_trades > 0 else 0
            profit_trades = [t.get("net_pnl", 0) for t in self.trade_history if t.get("net_pnl", 0) > 0]
            loss_trades = [t.get("net_pnl", 0) for t in self.trade_history if t.get("net_pnl", 0) < 0]
            avg_profit = np.mean(profit_trades) if profit_trades else 0
            avg_loss = abs(np.mean(loss_trades)) if loss_trades else 0
            total_profit = sum(profit_trades) if profit_trades else 0
            total_loss = abs(sum(loss_trades)) if loss_trades else 1
            profit_factor = total_profit / total_loss if total_loss > 0 else 0
        else:
            wins, losses, total_trades, win_rate, avg_profit, avg_loss, profit_factor = 0, 0, 0, 0, 0, 0, 0
        if len(equity_values) > 1:
            returns = np.diff(equity_values) / equity_values[:-1]
            sharpe = np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252 * 24 * 4)
        else:
            sharpe = 0
        return {"ticker": self.ticker, "model_name": self.model_name, "trade_mode": self.trade_mode, "timeframe_label": self.timeframe_label, "llm_mode_trade": self.llm_mode_trade, "initial_capital": self.initial_capital, "final_equity": final_equity, "total_return_pct": total_return, "max_drawdown_pct": max_drawdown, "total_trades": total_trades, "wins": wins, "losses": losses, "win_rate_pct": win_rate, "avg_profit": avg_profit, "avg_loss": avg_loss, "profit_factor": profit_factor, "sharpe_ratio": sharpe, "total_fees": self.total_fees_paid}
print("[Engine] 백테스팅 엔진 정의 완료")
# ============================================================
# 메인 백테스팅 실행
# ============================================================
print(f"\n[Stage2] v8 Unified 백테스팅 실행")
print(f"  - 티커: {TICKER}")
print(f"  - 타임프레임: {TIMEFRAME_LABEL} ({TIMEFRAME_MIN}분)")
print(f"  - Decompose 간격: {DECOMPOSE_INTERVAL_MIN}분")
print(f"  - ★★★ 통합 LLM: {CURRENT_LLM_CONFIG_TRADE['name']} ★★★")
print(f"  - TopK 설정: TOPK_PER_MODE={TOPK_PER_MODE}, TOTAL={TOTAL_TOPK_CANDIDATES}, FINAL={FINAL_TOPK}")
print(f"  - MTF: {', '.join([f'{k}={get_timeframe_label(v)}' for k,v in MTF_SET.items()])}")
print(f"  - RECENT_CASE_COUNT: {RECENT_CASE_COUNT}")
MIN_REQUIRED_BARS = PREV_HIST_LEN + HIST_LEN
backtest_start_idx = MIN_REQUIRED_BARS
backtest_end_idx = len(df_tf) - 1
if backtest_end_idx <= backtest_start_idx:
    raise RuntimeError(f"백테스팅 데이터 부족: 필요 {MIN_REQUIRED_BARS}봉, 실제 {len(df_tf)}봉")
backtest_start_time = df_tf.index[backtest_start_idx]
backtest_end_time = df_tf.index[backtest_end_idx]
cols = ["open", "high", "low", "close", "volume", "bb_mid", "bb_upper", "bb_lower"]
df_tf_values = df_tf[cols].values.astype(np.float32)
df_tf_index = df_tf.index
df_decompose_indexed = df_decompose.copy()
bh_start_price = float(df_tf_values[backtest_start_idx, 0])
bh_end_price = float(df_tf_values[backtest_end_idx, 3])
bh_return = (bh_end_price / bh_start_price - 1) * 100
engine = BacktestEngine(
    initial_capital=INITIAL_CAPITAL,
    taker_fee_rate=TAKER_FEE_RATE,
    ticker=TICKER,
    trade_mode=TRADE_MODE,
    model_name=LLM_SHORT_NAME_TRADE,
    timeframe_label=TIMEFRAME_LABEL,
    llm_mode_trade=LLM_MODE_TRADE
)
DECISION_INTERVAL = 1
t0_backtest = time.time()
step_count, decision_count = 0, 0
first_decision_made = False
pbar = tqdm(range(backtest_start_idx, backtest_end_idx + 1), desc=f"[{TICKER} {TIMEFRAME_LABEL} Unified:{LLM_SHORT_NAME_TRADE}]", dynamic_ncols=True)
for t_idx in pbar:
    current_time = df_tf_index[t_idx]
    current_open = float(df_tf_values[t_idx, 0])
    current_close = float(df_tf_values[t_idx, 3])
    # 대기 중인 주문 실행
    if engine.pending_order is not None:
        exec_result = engine.execute_pending_order(execution_price=current_open, execution_time=current_time)
        if exec_result:
            engine.record_equity(current_open, current_time)
            engine.record_execution_price(current_open)
    engine.record_equity(current_close, current_time)
    if t_idx == backtest_end_idx:
        break
    if step_count % DECISION_INTERVAL == 0:
        try:
            # ★★★ Step 0: 이전 결정 평가 (자기개선) ★★★
            # ✅ 수정사항1: 직전 결정의 "평가 구간 기준가"는 항상 이번 봉 시가(current_open)
            # - HOLD여도 last_execution_price(엔트리)가 남아 누적평가되는 버그 방지
            if first_decision_made and engine.prev_decision_record is not None:
                prev_exec_price = current_open
                engine.evaluate_and_update_cases(execution_price=prev_exec_price, outcome_price=current_close)
            # Step 1: 데이터 추출
            hist_start, hist_end = t_idx - HIST_LEN + 1, t_idx + 1
            hist_raw = df_tf_values[hist_start:hist_end]
            prev_start, prev_end = t_idx - PREV_HIST_LEN - HIST_LEN + 1, t_idx - HIST_LEN + 1
            prev_hist_raw = df_tf_values[prev_start:prev_end]
            hist_end_time = df_tf_index[t_idx]
            tail_start = hist_end_time
            tail_end = hist_end_time + pd.Timedelta(minutes=TIMEFRAME_MIN) - pd.Timedelta(milliseconds=1)
            tail_df = df_decompose_indexed.loc[tail_start:tail_end]
            if len(tail_df) >= TAIL_DECOMPOSE_LEN:
                tail_decompose_raw = tail_df[cols].iloc[-TAIL_DECOMPOSE_LEN:].values.astype(np.float32)
            elif len(tail_df) > 0:
                pad_n = TAIL_DECOMPOSE_LEN - len(tail_df)
                tail_vals = tail_df[cols].values.astype(np.float32)
                pad_vals = np.tile(tail_vals[-1:], (pad_n, 1))
                tail_decompose_raw = np.vstack([tail_vals, pad_vals])
            else:
                tail_decompose_raw = np.tile(hist_raw[-1:], (TAIL_DECOMPOSE_LEN, 1))
            # ★★★ Step 1.5: 멀티타임프레임 컨텍스트 추출 (v8 MTF Bugfix) ★★★
            # ✅ 수정사항2: 이 봉을 다 보고(종가까지) 결정하는 시각 = 봉 시작 + TIMEFRAME_MIN
            decision_ts = current_time + pd.Timedelta(minutes=TIMEFRAME_MIN)

            # ✅ 수정사항2+3: decision_ts 기준으로 MTF 추출 (닫힌 봉 + 부분봉 생성)
            mtf_context = extract_mtf_context(mtf_dataframes, decision_ts, df_1m, n_candles=MTF_CANDLE_COUNT)

            # Step 2: 3개 DINO 모드 TopK 추출 (각 3개 = 총 9개)
            all_candidates = get_all_topk_candidates_with_prev_hist(
                hist_raw, tail_decompose_raw,
                img_encoder, dino_backbone, img_tf, faiss_index,
                topk_per_mode=TOPK_PER_MODE
            )
            # Step 3: 피처 계산
            hist_features = compute_hist_features(hist_raw)
            prev_hist_features = compute_prev_hist_features(prev_hist_raw)
            position_info = engine.get_position_info(current_close, current_time)
            # Step 4: 동적 예시 생성 (자기개선 - 최근 N개 액션 + Best/Worst)
            dynamic_examples = engine.get_dynamic_examples()
            # Step 5: ★★★ 통합 프롬프트 생성 (MTF + 9개 후보 + 트레이딩 컨텍스트 + Raw OHLCV) ★★★
            dynamic_prompt = build_unified_prompt(
                hist_features=hist_features,
                prev_hist_features=prev_hist_features,
                all_candidates=all_candidates,
                position_info=position_info,
                ticker=TICKER,
                timeframe_label=TIMEFRAME_LABEL,
                timeframe_min=TIMEFRAME_MIN,
                dynamic_examples=dynamic_examples,
                query_hist_raw=hist_raw,
                query_prev_hist_raw=prev_hist_raw,
                mtf_context=mtf_context
            )
            # Step 6: ★★★ 통합 LLM 호출 (리랭킹 + 트레이딩 한번에) ★★★
            llm_result = call_trade_llm(
                dynamic_prompt=dynamic_prompt,
                llm_mode=LLM_MODE_TRADE,
                decision_idx=decision_count,
                position_info=position_info
            )
            # Step 7: ★★★ LLM이 선정한 후보 추출 + 불확실성 사후 계산 ★★★
            selected_indices = llm_result.get("selected_indices", list(range(FINAL_TOPK)))
            selection_reasoning = llm_result.get("selection_reasoning", "")
            filtered_candidates = [all_candidates[idx] for idx in selected_indices if idx < len(all_candidates)]
            while len(filtered_candidates) < FINAL_TOPK:
                if all_candidates:
                    filtered_candidates.append(all_candidates[0])
                else:
                    break
            # 불확실성 사후 계산 (로깅/자기개선용)
            uncertainty_info = compute_filtered_uncertainty_info(filtered_candidates)
            # Step 8: 주문 스케줄링
            filtered_stage1_indices = [c.get('stage1_index', 0) for c in filtered_candidates]
            schedule_result = engine.schedule_order(
                decision=llm_result["decision"],
                decision_time=current_time,
                decision_price=current_close,
                confidence=llm_result["confidence"],
                reasoning=llm_result["reasoning"],
                topk_indices=filtered_stage1_indices
            )
            # Step 9: 현재 결정 컨텍스트 저장 (자기개선)
            engine.save_decision_context(
                decision=llm_result["decision"],
                reasoning=llm_result["reasoning"],
                confidence=llm_result["confidence"],
                current_time=current_time,
                current_price=current_close,
                hist_features=hist_features,
                prev_hist_features=prev_hist_features,
                uncertainty_info=uncertainty_info
            )
            first_decision_made = True
            engine.decision_history.append({
                "time": current_time,
                "price": current_close,
                "decision": llm_result["decision"],
                "confidence": llm_result["confidence"],
                "reasoning": llm_result["reasoning"],
                "scheduled_action": schedule_result["scheduled_action"],
                "topk_indices": filtered_stage1_indices,
                "all_candidates_count": len(all_candidates),
                "selected_indices": selected_indices,
                "selection_reasoning": selection_reasoning[:200] if selection_reasoning else "",
                "llm_mode_trade": LLM_MODE_TRADE,
                # 불확실성 사후 계산 결과
                "uncertainty_direction_agreement": uncertainty_info.get("direction_agreement", 0),
                "uncertainty_mean_fut_ret": uncertainty_info.get("mean_fut_ret_pct", 0),
                "uncertainty_short_consensus": uncertainty_info.get("short_term_consensus", ""),
                "uncertainty_long_consensus": uncertainty_info.get("long_term_consensus", ""),
                # 자기개선 시스템 상태
                "best_cases_count": len(engine.trade_case_manager.best_cases),
                "worst_cases_count": len(engine.trade_case_manager.worst_cases),
                # ★★★ MTF 컨텍스트 가용 여부 (v8 MTF 추가) ★★★
                "mtf_available": list(mtf_context.keys()) if mtf_context else [],
            })
            decision_count += 1
            def make_pbar_postfix(current_close: float, pos: str, decision: str) -> Dict[str, str]:
                dec = infer_price_decimals([current_close])
                return {
                    "price": f"${fmt_price(current_close, dec)}",
                    "pos": pos,
                    "dec": decision
                }

            # 사용:
            pbar.set_postfix(make_pbar_postfix(current_close, engine.position, llm_result["decision"]))

            #pbar.set_postfix({
            #    "price": f"${current_close:,.0f}",
            #    "pos": engine.position,
            #    "dec": llm_result["decision"]
            #})
        except Exception as e:
            print(f"\n[ERR] Step {t_idx}: {e}")
            import traceback
            traceback.print_exc()
            engine.decision_history.append({
                "time": current_time,
                "price": current_close,
                "decision": "HOLD",
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}",
                "scheduled_action": "ERROR",
                "topk_indices": [],
                "llm_mode_trade": LLM_MODE_TRADE
            })
    step_count += 1
# 최종 포지션 청산
final_price = float(df_tf_values[backtest_end_idx, 3])
final_time = df_tf_index[backtest_end_idx]
engine.close_position_final(final_price, final_time)
engine.record_equity(final_price, final_time)
print(f"\n[Done] 백테스팅 완료 - 소요 시간: {(time.time() - t0_backtest)/60:.1f}분")
# ============================================================
# 결과 출력 및 저장
# ============================================================
metrics = engine.compute_metrics()
print(f"\n### v8 Unified {TICKER} {TIMEFRAME_LABEL} 트레이딩 성과")
print(f"  통합 LLM: {CURRENT_LLM_CONFIG_TRADE['name']}")
print(f"  최종 자산: ₩{metrics['final_equity']:,.0f}")
print(f"  수익률: {metrics['total_return_pct']:+.3f}%")
print(f"  MDD: {metrics['max_drawdown_pct']:.3f}%")
print(f"  거래 수: {metrics['total_trades']}")
print(f"  승률: {metrics['win_rate_pct']:.2f}%")
print(f"  B&H 수익률: {bh_return:+.3f}%")
print(f"  초과 수익률: {metrics['total_return_pct'] - bh_return:+.3f}%")
# 파일 저장
file_suffix = f"{TICKER}_unified{LLM_SHORT_NAME_TRADE}_{TIMEFRAME_LABEL}_mode{TRADE_MODE}_v8u"
pd.DataFrame(engine.decision_history).to_csv(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_decision_history.csv"), index=False)
pd.DataFrame(engine.equity_history).to_csv(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_equity_history.csv"), index=False)
if engine.trade_history:
    pd.DataFrame(engine.trade_history).to_csv(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_trade_history.csv"), index=False)
if engine.action_points:
    pd.DataFrame(engine.action_points).to_csv(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_action_points.csv"), index=False)
with open(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_action_points_detail.json"), "w") as f:
    json.dump(engine.action_points, f, indent=2, default=str)
summary = {
    "ticker": TICKER,
    "trade_model_name": CURRENT_LLM_CONFIG_TRADE["name"],
    "trade_model_id": CURRENT_LLM_CONFIG_TRADE["model_id"],
    "trade_mode": TRADE_MODE,
    "timeframe_min": TIMEFRAME_MIN,
    "timeframe_label": TIMEFRAME_LABEL,
    "decompose_interval_min": DECOMPOSE_INTERVAL_MIN,
    "topk_config": {
        "topk_per_mode": TOPK_PER_MODE,
        "total_candidates": TOTAL_TOPK_CANDIDATES,
        "final_topk": FINAL_TOPK
    },
    "llm_mode_trade": LLM_MODE_TRADE,
    # ★★★ MTF 설정 저장 (v8 MTF 추가) ★★★
    "mtf_config": {k: {"tf_min": v, "tf_label": get_timeframe_label(v)} for k, v in MTF_SET.items()},
    "mtf_candle_count": MTF_CANDLE_COUNT,
    "recent_case_count": RECENT_CASE_COUNT,
    "metrics": metrics,
    "bh_return": bh_return
}
with open(os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(f"\n결과 저장 완료: {BACKTEST_RESULT_DIR}")
# ============================================================
# 시각화
# ============================================================
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
print("\n[Plot] 차트 생성 중...")
# B&H MDD 계산
bh_equity = [INITIAL_CAPITAL]
for i in range(backtest_start_idx + 1, backtest_end_idx + 1):
    price = float(df_tf_values[i, 3])
    bh_equity.append(INITIAL_CAPITAL * (price / bh_start_price))
bh_equity_arr = np.array(bh_equity)
bh_peak = np.maximum.accumulate(bh_equity_arr)
bh_drawdown = (bh_equity_arr - bh_peak) / bh_peak * 100
bh_max_drawdown = abs(bh_drawdown.min())
# 메인 차트 (3개 서브플롯)
fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=True)
# 1. 가격 + 포지션 + 액션 포인트
ax1 = axes[0]
equity_times = [e["time"] for e in engine.equity_history]
equity_prices = [e["price"] for e in engine.equity_history]
positions = [e["position"] for e in engine.equity_history]
ax1.plot(equity_times, equity_prices, 'k-', alpha=0.7, linewidth=0.8, label=f'{TICKER} Price')
for i in range(len(positions) - 1):
    if positions[i] == "LONG":
        ax1.axvspan(equity_times[i], equity_times[i+1], alpha=0.15, color='green')
    elif positions[i] == "SHORT":
        ax1.axvspan(equity_times[i], equity_times[i+1], alpha=0.15, color='red')
long_entry_times = [ap["time"] for ap in engine.action_points if ap["action"] == "OPEN_LONG"]
long_entry_prices = [ap["price"] for ap in engine.action_points if ap["action"] == "OPEN_LONG"]
short_entry_times = [ap["time"] for ap in engine.action_points if ap["action"] == "OPEN_SHORT"]
short_entry_prices = [ap["price"] for ap in engine.action_points if ap["action"] == "OPEN_SHORT"]
long_close_times = [ap["time"] for ap in engine.action_points if "CLOSE_LONG" in ap["action"]]
long_close_prices = [ap["price"] for ap in engine.action_points if "CLOSE_LONG" in ap["action"]]
short_close_times = [ap["time"] for ap in engine.action_points if "CLOSE_SHORT" in ap["action"]]
short_close_prices = [ap["price"] for ap in engine.action_points if "CLOSE_SHORT" in ap["action"]]
if long_entry_times:
    ax1.scatter(long_entry_times, long_entry_prices, marker='^', color='green', s=150, zorder=5, label=f'LONG Entry ({len(long_entry_times)})', edgecolors='darkgreen', linewidths=1)
if short_entry_times:
    ax1.scatter(short_entry_times, short_entry_prices, marker='v', color='red', s=150, zorder=5, label=f'SHORT Entry ({len(short_entry_times)})', edgecolors='darkred', linewidths=1)
if long_close_times:
    ax1.scatter(long_close_times, long_close_prices, marker='x', color='darkgreen', s=100, zorder=5, label=f'LONG Close ({len(long_close_times)})', linewidths=2)
if short_close_times:
    ax1.scatter(short_close_times, short_close_prices, marker='x', color='darkred', s=100, zorder=5, label=f'SHORT Close ({len(short_close_times)})', linewidths=2)
ax1.set_ylabel(f'{TICKER} Price ($)', fontsize=11)
ax1.set_title(f'{TICKER} Price with Trading Actions - v8 Unified | LLM: {LLM_SHORT_NAME_TRADE} | {TIMEFRAME_LABEL}', fontsize=12)
ax1.legend(loc='upper left', fontsize=9)
ax1.grid(True, alpha=0.3)
# 2. 자산 비교
ax2 = axes[1]
equity_values = [e["equity"] for e in engine.equity_history]
ax2.plot(equity_times, equity_values, 'b-', linewidth=1.5, label=f'v8 Strategy')
ax2.plot(equity_times, bh_equity[:len(equity_times)], 'orange', linewidth=1.5, linestyle='--', label='Buy & Hold')
ax2.axhline(y=INITIAL_CAPITAL, color='gray', linestyle=':', alpha=0.5)
ax2.set_ylabel('Equity (KRW)', fontsize=11)
ax2.set_title(f'{TICKER} {TIMEFRAME_LABEL} Equity Curve: v8={metrics["total_return_pct"]:+.2f}% vs B&H={bh_return:+.2f}%', fontsize=12)
ax2.legend(loc='upper left', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M'))
# 3. Drawdown
ax3 = axes[2]
strategy_equity_arr = np.array(equity_values)
strategy_peak = np.maximum.accumulate(strategy_equity_arr)
strategy_dd = (strategy_equity_arr - strategy_peak) / strategy_peak * 100
bh_dd_plot = bh_drawdown[:len(equity_times)]
ax3.fill_between(equity_times, strategy_dd, 0, alpha=0.4, color='blue', label=f'v8 Strategy Drawdown')
ax3.fill_between(equity_times, bh_dd_plot, 0, alpha=0.4, color='orange', label='B&H Drawdown')
ax3.axhline(y=-metrics['max_drawdown_pct'], color='blue', linestyle='--', alpha=0.7)
ax3.axhline(y=-bh_max_drawdown, color='orange', linestyle='--', alpha=0.7)
ax3.set_ylabel('Drawdown (%)', fontsize=11)
ax3.set_xlabel('Time', fontsize=11)
ax3.set_title(f'{TICKER} {TIMEFRAME_LABEL} Drawdown: v8 MDD={metrics["max_drawdown_pct"]:.2f}% vs B&H MDD={bh_max_drawdown:.2f}%', fontsize=12)
ax3.legend(loc='lower left', fontsize=10)
ax3.grid(True, alpha=0.3)
plt.tight_layout()
chart_path = os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_chart_main.png")
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
print(f"  - 메인 차트 저장: {chart_path}")
plt.show()
# 액션 포인트 상세 차트
if engine.action_points:
    fig2, axes2 = plt.subplots(2, 1, figsize=(16, 10))
    ax_action = axes2[0]
    ax_action.plot(equity_times, equity_prices, 'k-', alpha=0.5, linewidth=0.8, label=f'{TICKER} Price')
    for idx, ap in enumerate(engine.action_points):
        color = 'green' if 'LONG' in ap['action'] and 'CLOSE' not in ap['action'] else 'red' if 'SHORT' in ap['action'] and 'CLOSE' not in ap['action'] else 'darkgreen' if 'CLOSE_LONG' in ap['action'] else 'darkred'
        marker = '^' if 'OPEN_LONG' in ap['action'] else 'v' if 'OPEN_SHORT' in ap['action'] else 'x'
        ax_action.scatter(ap['time'], ap['price'], marker=marker, color=color, s=200, zorder=5, edgecolors='black', linewidths=0.5)
        offset = 500 if 'OPEN' in ap['action'] else -500
        ax_action.annotate(f"#{idx+1}", (ap['time'], ap['price']), textcoords="offset points", xytext=(0, 15 if offset > 0 else -15), ha='center', fontsize=8, fontweight='bold', bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))
    ax_action.set_ylabel(f'{TICKER} Price ($)', fontsize=11)
    ax_action.set_title(f'{TICKER} {TIMEFRAME_LABEL} Action Points Detail - v8 Unified (Total: {len(engine.action_points)} actions)', fontsize=12)
    ax_action.legend(loc='upper left')
    ax_action.grid(True, alpha=0.3)
    ax_pnl = axes2[1]
    pnl_actions = [ap for ap in engine.action_points if 'pnl' in ap and ap.get('pnl', 0) != 0]
    if pnl_actions:
        pnl_times = [ap['time'] for ap in pnl_actions]
        pnl_values = [ap['pnl'] for ap in pnl_actions]
        pnl_colors = ['green' if pnl > 0 else 'red' for pnl in pnl_values]
        ax_pnl.bar(range(len(pnl_values)), pnl_values, color=pnl_colors, alpha=0.7, edgecolor='black')
        ax_pnl.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax_pnl.set_xticks(range(len(pnl_values)))
        ax_pnl.set_xticklabels([f"Trade {i+1}\n{str(t)[:10]}" for i, t in enumerate(pnl_times)], rotation=45, ha='right', fontsize=8)
        ax_pnl.set_ylabel('Net PnL (KRW)', fontsize=11)
        ax_pnl.set_title(f'{TICKER} {TIMEFRAME_LABEL} Trade Net PnL (Wins: {sum(1 for p in pnl_values if p > 0)}, Losses: {sum(1 for p in pnl_values if p < 0)})', fontsize=12)
        ax_pnl.grid(True, alpha=0.3, axis='y')
        ax_pnl.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.2f}M' if abs(x) >= 1e6 else f'{x/1e3:.0f}K'))
    else:
        ax_pnl.text(0.5, 0.5, 'No completed trades with PnL', ha='center', va='center', fontsize=14)
        ax_pnl.set_title(f'{TICKER} {TIMEFRAME_LABEL} Trade Net PnL by Action', fontsize=12)
    plt.tight_layout()
    action_chart_path = os.path.join(BACKTEST_RESULT_DIR, f"{file_suffix}_chart_actions.png")
    plt.savefig(action_chart_path, dpi=150, bbox_inches='tight')
    print(f"  - 액션 차트 저장: {action_chart_path}")
    plt.show()
# ============================================================
# 액션 포인트 테이블 출력
# ============================================================
print("\n" + "="*60)
print(f"[Action Points] {TICKER} {TIMEFRAME_LABEL} v8 Unified 액션 포인트 상세 목록")
print("="*60)
if engine.action_points:
    print(f"\n총 액션 포인트: {len(engine.action_points)}개\n")
    print("-"*160)
    print(f"{'#':>3} | {'Time':^19} | {'Action':^18} | {'Price':>12} | {'Conf':>5} | {'Fee':>12} | {'Net PnL':>15} | {'TopK Indices':^20}")
    print("-"*160)
    for idx, ap in enumerate(engine.action_points):
        time_str = str(ap['time'])[:19]
        action = ap['action']
        price = ap['price']
        conf = ap.get('confidence', 0)
        fee = ap.get('fee', 0)
        topk_idx = ap.get('topk_indices', [])
        topk_str = str(topk_idx)[:20] if topk_idx else "N/A"
        pnl = ap.get('pnl', 0)
        pnl_str = f"₩{pnl:+,.0f}" if pnl != 0 else "-"
        fee_str = f"₩{fee:,.0f}" if fee > 0 else "-"
        print(f"{idx+1:>3} | {time_str:^19} | {action:^18} | ${price:>10,.2f} | {conf:>5.2f} | {fee_str:>12} | {pnl_str:>15} | {topk_str:^20}")
    print("-"*160)
# ============================================================
# 거래 히스토리 상세 출력
# ============================================================
print("\n" + "="*60)
print(f"[Trade History] {TICKER} {TIMEFRAME_LABEL} v8 Unified 거래 히스토리 상세")
print("="*60)
if engine.trade_history:
    print(f"\n총 거래 수: {len(engine.trade_history)}개\n")
    print("-"*180)
    print(f"{'#':>3} | {'Type':^18} | {'Entry Price':>12} | {'Exit Price':>12} | {'Entry Fee':>12} | {'Exit Fee':>12} | {'Gross PnL':>15} | {'Net PnL':>15}")
    print("-"*180)
    for idx, trade in enumerate(engine.trade_history):
        t_type = trade['type']
        entry_price = trade['entry_price']
        exit_price = trade['exit_price']
        entry_fee = trade.get('entry_fee', 0)
        exit_fee = trade.get('exit_fee', 0)
        gross_pnl = trade.get('gross_pnl', trade.get('pnl', 0))
        net_pnl = trade.get('net_pnl', trade.get('pnl', 0))
        print(f"{idx+1:>3} | {t_type:^18} | ${entry_price:>10,.2f} | ${exit_price:>10,.2f} | ₩{entry_fee:>10,.0f} | ₩{exit_fee:>10,.0f} | ₩{gross_pnl:>13,.0f} | ₩{net_pnl:>13,.0f}")
    print("-"*180)
    total_gross = sum(t.get('gross_pnl', t.get('pnl', 0)) for t in engine.trade_history)
    total_net = sum(t.get('net_pnl', t.get('pnl', 0)) for t in engine.trade_history)
    print(f"{'Total':>3} | {'-':^18} | {'-':>12} | {'-':>12} | {'-':>12} | {'-':>12} | ₩{total_gross:>13,.0f} | ₩{total_net:>13,.0f}")
# ============================================================
# 최종 요약 출력
# ============================================================
# ★★★ 자기개선 시스템 통계 출력 ★★★
print(f"\n[Self-Improvement] Statistics:")
stats = engine.trade_case_manager.get_statistics()
print(f"  Total evaluated: {stats.get('total', 0)}")
print(f"  Best cases: {stats.get('best_cases', 0)} (captured: {stats.get('total_captured', 0):.2f}%)")
print(f"  Worst cases: {stats.get('worst_cases', 0)} (missed: {stats.get('total_missed', 0):.2f}%)")
if engine.trade_case_manager.best_cases:
    print(f"\n  Top3 BEST:")
    for i, c in enumerate(engine.trade_case_manager.best_cases[:3], 1):
        print(f"    #{i}: {c.decision} @ {c.timestamp[:16]} → +{c.actual_pnl_pct:.2f}%")
if engine.trade_case_manager.worst_cases:
    print(f"\n  Top3 WORST:")
    for i, c in enumerate(engine.trade_case_manager.worst_cases[:3], 1):
        print(f"    #{i}: {c.decision} @ {c.timestamp[:16]} → missed {c.pnl_diff_pct:.2f}%")
# ★★★ 최신 액션 피드백 출력 (패치: N개) ★★★
if engine.trade_case_manager.latest_case:
    lc = engine.trade_case_manager.latest_case
    print(f"\n  Latest Action:")
    emoji = "✅" if lc.decision == lc.optimal_decision else "❌"
    print(f"    {emoji} {lc.decision} @ {lc.timestamp[:16]} → actual={lc.actual_pnl_pct:+.2f}%, optimal={lc.optimal_decision}({lc.optimal_pnl_pct:+.2f}%)")
if len(engine.trade_case_manager.recent_cases) > 1:
    print(f"\n  Recent {len(engine.trade_case_manager.recent_cases)} Actions:")
    for k, rc in enumerate(list(engine.trade_case_manager.recent_cases)[::-1], 1):
        emoji = "✅" if rc.decision == rc.optimal_decision else "❌"
        print(f"    [{k}] {emoji} {rc.decision} @ {rc.timestamp[:16]} → actual={rc.actual_pnl_pct:+.2f}%, optimal={rc.optimal_decision}({rc.optimal_pnl_pct:+.2f}%)")
mode_desc = "즉시 반전" if TRADE_MODE == 1 else "청산 후 확인 진입"
# MTF 설정 문자열 생성
mtf_config_str = "\n".join([f"│     • {k}: {get_timeframe_label(v)} ({v}분)" for k, v in MTF_SET.items()])
print(f"""
┌──────────────────────────────────────────────────────────────────────────┐
│  {TICKER} {TIMEFRAME_LABEL} 백테스팅 결과 요약 (v8 Unified - 단일 LLM 파이프라인)     │
├──────────────────────────────────────────────────────────────────────────┤
│ 티커: {TICKER}
│ 타임프레임: {TIMEFRAME_LABEL} ({TIMEFRAME_MIN}분)
│ Decompose 간격: {DECOMPOSE_INTERVAL_MIN}분
│ 트레이드 모드: {TRADE_MODE} ({mode_desc})
│
│ ★★★ 단일 통합 LLM 파이프라인 ★★★
│   [Unified LLM] 리랭킹 + 트레이딩 통합
│     • 모드: {LLM_MODE_TRADE} ({CURRENT_LLM_CONFIG_TRADE['name']})
│     • Kind: {CURRENT_LLM_CONFIG_TRADE['kind']}
│     • 역할: {TOTAL_TOPK_CANDIDATES}개 후보 중 {FINAL_TOPK}개 선정 + 트레이딩 결정
│
│ ★★★ 멀티타임프레임 설정 (v8 MTF) ★★★
│   • 캔들 수: {MTF_CANDLE_COUNT}개/타임프레임
{mtf_config_str}
│
│ ★★★ TopK 설정 ★★★
│   • TOPK_PER_MODE: {TOPK_PER_MODE} (각 DINO 모드당)
│   • TOTAL_CANDIDATES: {TOTAL_TOPK_CANDIDATES} (3모드 x {TOPK_PER_MODE})
│   • FINAL_TOPK: {FINAL_TOPK} (LLM이 선정)
│
│ ★★★ 최근 액션 피드백 ★★★
│   • RECENT_CASE_COUNT: {RECENT_CASE_COUNT}
│
│ 기간: {str(backtest_start_time)[:19]} ~ {str(backtest_end_time)[:19]}
│ ★ 체결 방식: t결정 → t+1 시가 체결
│ ★ Deterministic 모드: 활성화 (SEED={SEED})
│
│ [v8 전략 성과]
│   • 최종 자산: ₩{metrics['final_equity']:>12,.0f}
│   • 수익률:    {metrics['total_return_pct']:>+12.3f}%
│   • MDD:       {metrics['max_drawdown_pct']:>12.3f}%
│   • 거래 횟수: {metrics['total_trades']:>12}
│   • 승률:      {metrics['win_rate_pct']:>12.2f}%
│   • Sharpe:    {metrics['sharpe_ratio']:>12.3f}
│
│ [Buy & Hold]
│   • 최종 자산: ₩{INITIAL_CAPITAL * (1 + bh_return/100):>12,.0f}
│   • 수익률:    {bh_return:>+12.3f}%
│   • MDD:       {bh_max_drawdown:>12.3f}%
│
│ [비교]
│   • 초과 수익률: {metrics['total_return_pct'] - bh_return:>+12.3f}%
│   • MDD 개선:    {bh_max_drawdown - metrics['max_drawdown_pct']:>+12.3f}%
│
│ [수수료 정보]
│   • 총 수수료:   ₩{engine.total_fees_paid:>12,.0f}
│   • 수수료율:    {TAKER_FEE_RATE*100:>12.2f}%
│
│ [액션 포인트]
│   • 총 액션 수:  {len(engine.action_points):>12}
│   • 롱 진입:     {sum(1 for ap in engine.action_points if ap['action'] == 'OPEN_LONG'):>12}
│   • 숏 진입:     {sum(1 for ap in engine.action_points if ap['action'] == 'OPEN_SHORT'):>12}
│   • 롱 청산:     {sum(1 for ap in engine.action_points if 'CLOSE_LONG' in ap['action']):>12}
│   • 숏 청산:     {sum(1 for ap in engine.action_points if 'CLOSE_SHORT' in ap['action']):>12}
└──────────────────────────────────────────────────────────────────────────┘
""")
print(f"\n[Stage2 완료] v8 Unified {TICKER} {TIMEFRAME_LABEL} LLM 트레이딩 백테스팅이 성공적으로 완료되었습니다.")
print(f"결과 파일 위치: {BACKTEST_RESULT_DIR}")
print(f"\n저장된 파일 목록:")
print(f"  - {file_suffix}_decision_history.csv")
print(f"  - {file_suffix}_equity_history.csv")
print(f"  - {file_suffix}_trade_history.csv")
print(f"  - {file_suffix}_action_points.csv")
print(f"  - {file_suffix}_action_points_detail.json")
print(f"  - {file_suffix}_summary.json")
print(f"  - {file_suffix}_chart_main.png")
print(f"  - {file_suffix}_chart_actions.png")