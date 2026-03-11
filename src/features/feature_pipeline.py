"""
Feature Pipeline — kết hợp tất cả features thành 1 array ready cho RL.

Output shape: (N, ~116) features
- Multi-TF (M15/H1/H4/D1): 64
- Wave features: ~20
- SMC features: ~28
- Microstructure: 12
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path

from .wave_features import compute_all_wave_features
from .smc_features import compute_all_smc_features
from .multi_tf_features import compute_all_mtf_features
from .microstructure import compute_all_microstructure

logger = logging.getLogger(__name__)


def build_features(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tính toàn bộ features từ OHLCV data BTC M15.

    Args:
        df: DataFrame với columns [open, high, low, close, volume] và DatetimeIndex
        verbose: log chi tiết hay không

    Returns:
        (features_df, raw_df):
        - features_df: normalized features đã sẵn cho training
        - raw_df: OHLCV gốc aligned (để env tính PnL)
    """
    if verbose:
        logger.info(f"🔧 Building features for {len(df):,} bars...")

    # Đảm bảo index là DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df.index phải là DatetimeIndex (pd.to_datetime)")

    # Sort và dropna
    df = df.sort_index()
    df = df.dropna()

    # === STEP 1: Multi-TF features (64) ===
    if verbose:
        logger.info("  📊 Step 1/4: Multi-timeframe features (M15/H1/H4/D1)...")
    mtf = compute_all_mtf_features(df)

    # === STEP 2: Wave features (~20) ===
    if verbose:
        logger.info("  🌊 Step 2/4: Wave features (candle strength, swing, Elder Ray, momentum)...")
    wave = compute_all_wave_features(df)

    # === STEP 3: SMC features (~28) ===
    if verbose:
        logger.info("  🏛️  Step 3/4: SMC features (OB, FVG, BOS/CHOCH, Premium/Discount)...")
    smc = compute_all_smc_features(df)

    # === STEP 4: Microstructure (12) ===
    if verbose:
        logger.info("  ⏰ Step 4/4: Microstructure (session, time, volume)...")
    micro = compute_all_microstructure(df)

    # === COMBINE ===
    all_features = pd.concat([mtf, wave, smc, micro], axis=1)

    # Align về index của df (bỏ rows đầu bị NaN do rolling)
    all_features = all_features.reindex(df.index)
    raw_aligned = df.reindex(all_features.index)

    # === CLEAN ===
    nan_before = all_features.isna().sum().sum()
    all_features = all_features.fillna(0.0).replace([np.inf, -np.inf], 0.0)

    # Drop đầu file bị NaN nhiều (do EMA200 cần ít nhất 200 bars)
    warmup = 300
    all_features = all_features.iloc[warmup:]
    raw_aligned = raw_aligned.iloc[warmup:]

    all_features = all_features.astype(np.float32)

    if verbose:
        logger.info(f"\n✅ Feature pipeline complete!")
        logger.info(f"   Total features: {all_features.shape[1]}")
        logger.info(f"   Samples: {len(all_features):,}")
        logger.info(f"   NaN filled: {nan_before:,}")
        logger.info(f"   Feature groups:")
        logger.info(f"     - Multi-TF: {mtf.shape[1]}")
        logger.info(f"     - Wave:     {wave.shape[1]}")
        logger.info(f"     - SMC:      {smc.shape[1]}")
        logger.info(f"     - Micro:    {micro.shape[1]}")
        logger.info(f"   Date range: {all_features.index[0]} → {all_features.index[-1]}")

    return all_features, raw_aligned


def load_btc_csv(filepath: str, datetime_col: str = "time") -> pd.DataFrame:
    """
    Load CSV export từ MT5 (BTCUSD M15).
    MT5 format: time,open,high,low,close,tick_volume,spread,real_volume
    """
    df = pd.read_csv(filepath)

    # Tìm datetime column
    if datetime_col in df.columns:
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        df = df.set_index(datetime_col)
    elif "Date" in df.columns and "Time" in df.columns:
        df.index = pd.to_datetime(df["Date"] + " " + df["Time"])
        df = df.drop(columns=["Date", "Time"])
    else:
        raise ValueError(f"Không tìm thấy datetime column. Columns: {df.columns.tolist()}")

    # Rename columns nếu cần
    col_map = {
        "tick_volume": "volume",
        "real_volume": "volume",
        "<OPEN>": "open", "<HIGH>": "high", "<LOW>": "low", "<CLOSE>": "close",
        "<VOL>": "volume",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Chỉ giữ OHLCV
    keep = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df = df[keep].sort_index()

    # Convert to float
    df = df.astype(np.float64)

    return df
