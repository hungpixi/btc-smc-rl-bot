"""
Market Microstructure Features — port và điều chỉnh từ MoonDev.

Features:
- Session effects (4): Asian, London, NY, overlap — BTC 24/7 nhưng có pattern theo giờ
- Time effects (4): hour, day of week, week of month, month of year
- Volume analysis (3): volume profile, imbalance, delta proxy
- Spread/Liquidity (1): High-Low spread proxy

Tổng: 12 features (giống MoonDev)
"""

import numpy as np
import pandas as pd


def compute_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    BTC 24/7 nhưng MM hoạt động mạnh nhất giờ London/NY.
    - Asian (00-08 UTC): volume thấp, thường range-bound — ít tin cậy
    - London (08-16 UTC): impulse thường bắt đầu
    - NY (13-21 UTC): volume cao nhất, breakout lớn
    - Overlap London-NY (13-16 UTC): cơ hội cao nhất
    """
    result = pd.DataFrame(index=df.index)
    hours = df.index.hour

    result["session_asian"] = ((hours >= 0) & (hours < 8)).astype(np.float32)
    result["session_london"] = ((hours >= 8) & (hours < 16)).astype(np.float32)
    result["session_ny"] = ((hours >= 13) & (hours < 21)).astype(np.float32)
    result["session_overlap"] = ((hours >= 13) & (hours < 16)).astype(np.float32)

    return result


def compute_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cyclic time encoding để AI học pattern thời gian.
    Dùng sin/cos để tránh discontinuity (giờ 23 → 0).
    """
    result = pd.DataFrame(index=df.index)
    hours = df.index.hour
    dow = df.index.dayofweek  # 0 = Monday

    # Sin/cos encoding cho cyclic features
    result["hour_sin"] = np.sin(2 * np.pi * hours / 24).astype(np.float32)
    result["hour_cos"] = np.cos(2 * np.pi * hours / 24).astype(np.float32)
    result["dow_sin"] = np.sin(2 * np.pi * dow / 7).astype(np.float32)
    result["dow_cos"] = np.cos(2 * np.pi * dow / 7).astype(np.float32)

    return result


def compute_volume_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Volume analysis: phát hiện khi volume bất thường (MM đang hoạt động).
    """
    result = pd.DataFrame(index=df.index)
    volume = df.get("volume", pd.Series(1.0, index=df.index))
    close = df["close"]

    # Volume percentile rank (rolling 100 bars)
    vol_sma100 = volume.rolling(100).mean().replace(0, 1e-8)
    result["vol_percentile"] = (volume / vol_sma100).clip(0, 5).fillna(1).astype(np.float32)

    # Volume imbalance: net buying/selling pressure proxy
    # Nến tăng = buying volume, nến giảm = selling volume
    price_change = close.diff()
    vol_signed = volume * np.sign(price_change).fillna(0)
    vol_net = vol_signed.rolling(20).sum()
    vol_total = volume.rolling(20).sum().replace(0, 1e-8)
    result["vol_imbalance"] = (vol_net / vol_total).clip(-1, 1).fillna(0).astype(np.float32)

    # Volume spike: volume > 2× average là bất thường
    result["vol_spike"] = (volume > 2 * vol_sma100).astype(np.float32)

    return result


def compute_liquidity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Spread proxy và liquidity regime.
    """
    result = pd.DataFrame(index=df.index)
    high_low_range = (df["high"] - df["low"]) / (df["close"] + 1e-8)
    avg_range = high_low_range.rolling(100).mean()

    # Relative spread: so với average
    result["spread_proxy"] = (high_low_range / (avg_range + 1e-8)).clip(0, 5).fillna(1).astype(np.float32)

    return result


def compute_all_microstructure(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tổng hợp 12 microstructure features (port từ MoonDev, điều chỉnh cho BTC).
    """
    parts = [
        compute_session_features(df),
        compute_time_features(df),
        compute_volume_microstructure(df),
        compute_liquidity_features(df),
    ]
    result = pd.concat(parts, axis=1)
    result = result.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return result.astype(np.float32)
