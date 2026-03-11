"""
Wave Features Module — Đo lực sóng đẩy và sóng hồi cho BTC.

Tập trung vào:
- Phân biệt sóng impulse (đẩy mạnh có lực) vs corrective (hồi yếu)
- Đo exhaustion: khi phe mua/bán đang cạn sức
- RSI divergence: giá tăng nhưng momentum giảm → cảnh báo đảo chiều
- Elder Ray: đo lực Bull/Bear theo Dr. Elder
"""

import numpy as np
import pandas as pd
from typing import Optional


def compute_candle_strength(df: pd.DataFrame) -> pd.DataFrame:
    """
    Phân tích nội lực nến: thân nến, bóng trên/dưới.
    Nến mạnh = thân lớn + bóng nhỏ ở chiều ngược lại.
    """
    result = pd.DataFrame(index=df.index)
    high, low, open_, close = df["high"], df["low"], df["open"], df["close"]

    candle_range = (high - low).replace(0, 1e-8)
    body = (close - open_).abs()
    upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
    lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low

    # Ratio: 1 = toàn thân, 0 = toàn bóng
    result["candle_body_ratio"] = body / candle_range
    result["upper_wick_ratio"] = upper_wick / candle_range
    result["lower_wick_ratio"] = lower_wick / candle_range
    # Hướng: 1 = tăng, -1 = giảm
    result["candle_direction"] = np.sign(close - open_).astype(np.float32)
    # Nến mạnh theo hướng: body_ratio × direction
    result["candle_strength"] = result["candle_body_ratio"] * result["candle_direction"]

    return result.astype(np.float32)


def compute_swing_structure(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """
    Phát hiện Swing High/Low và xác định cấu trúc thị trường:
    HH (Higher High), HL (Higher Low) → uptrend
    LH (Lower High), LL (Lower Low) → downtrend
    """
    result = pd.DataFrame(index=df.index)
    high, low, close = df["high"].values, df["low"].values, df["close"].values
    n = len(close)

    swing_high = np.zeros(n, dtype=np.float32)
    swing_low = np.zeros(n, dtype=np.float32)

    for i in range(lookback, n - lookback):
        # Swing High: đỉnh cao nhất trong cửa sổ
        if high[i] == high[i - lookback: i + lookback + 1].max():
            swing_high[i] = high[i]
        # Swing Low: đáy thấp nhất trong cửa sổ
        if low[i] == low[i - lookback: i + lookback + 1].min():
            swing_low[i] = low[i]

    # Forward-fill swing values để AI biết swing hiện tại
    sh_series = pd.Series(swing_high, index=df.index).replace(0, np.nan).ffill(limit=20).fillna(0)
    sl_series = pd.Series(swing_low, index=df.index).replace(0, np.nan).ffill(limit=20).fillna(0)

    result["swing_high"] = (sh_series / close).astype(np.float32)  # normalize by price
    result["swing_low"] = (sl_series / close).astype(np.float32)
    result["is_swing_high"] = (swing_high > 0).astype(np.float32)
    result["is_swing_low"] = (swing_low > 0).astype(np.float32)

    # Khoảng cách tới swing gần nhất (normalized)
    result["dist_to_swing_high"] = ((sh_series - close) / close).astype(np.float32)
    result["dist_to_swing_low"] = ((close - sl_series) / close).astype(np.float32)

    return result


def compute_elder_ray(df: pd.DataFrame, ema_period: int = 13) -> pd.DataFrame:
    """
    Elder Ray Index (Dr. Alexander Elder):
    - Bull Power = High - EMA(Close, 13)  → lực của phe mua
    - Bear Power = Low - EMA(Close, 13)   → lực của phe bán
    Khi Bull Power giảm dần trong uptrend → cảnh báo đỉnh.
    Khi Bear Power tăng dần trong downtrend → cảnh báo đáy.
    """
    result = pd.DataFrame(index=df.index)
    ema = df["close"].ewm(span=ema_period, adjust=False).mean()

    bull_power = df["high"] - ema
    bear_power = df["low"] - ema

    # Normalize by price
    result["bull_power"] = (bull_power / df["close"]).astype(np.float32)
    result["bear_power"] = (bear_power / df["close"]).astype(np.float32)

    # Momentum của Elder Ray (đang tăng hay giảm)
    result["bull_power_mom"] = bull_power.diff(3).fillna(0).astype(np.float32) / df["close"]
    result["bear_power_mom"] = bear_power.diff(3).fillna(0).astype(np.float32) / df["close"]

    return result


def compute_wave_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """
    CCI, Williams %R, Stochastic — bắt overbought/oversold tốt cho crypto.
    Kết hợp 3 oscillator tăng độ tin cậy của tín hiệu đảo chiều.
    """
    result = pd.DataFrame(index=df.index)
    high, low, close = df["high"], df["low"], df["close"]

    # RSI
    def _rsi(series, period):
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    result["rsi_14"] = (_rsi(close, 14) / 100 - 0.5).astype(np.float32)  # center at 0
    result["rsi_7"] = (_rsi(close, 7) / 100 - 0.5).astype(np.float32)
    result["rsi_divergence"] = (result["rsi_14"] - result["rsi_7"]).astype(np.float32)

    # CCI (Commodity Channel Index)
    typical_price = (high + low + close) / 3
    sma_tp = typical_price.rolling(20).mean()
    mad = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (typical_price - sma_tp) / (0.015 * mad + 1e-8)
    result["cci_20"] = (cci / 200).clip(-1, 1).astype(np.float32)  # normalize to [-1,1]

    # Williams %R
    period = 14
    highest_high = high.rolling(period).max()
    lowest_low = low.rolling(period).min()
    williams_r = (highest_high - close) / (highest_high - lowest_low + 1e-8) * -100
    result["williams_r"] = (williams_r / 100 + 0.5).astype(np.float32)  # to [-0.5, 0.5]

    # Wave velocity: tốc độ di chuyển giá (momentum)
    result["price_velocity_5"] = close.pct_change(5).fillna(0).clip(-0.1, 0.1).astype(np.float32)
    result["price_velocity_10"] = close.pct_change(10).fillna(0).clip(-0.15, 0.15).astype(np.float32)

    return result


def compute_all_wave_features(df: pd.DataFrame, swing_lookback: int = 5) -> pd.DataFrame:
    """
    Kết hợp tất cả wave features. Output: ~20 features.
    """
    parts = [
        compute_candle_strength(df),
        compute_swing_structure(df, lookback=swing_lookback),
        compute_elder_ray(df),
        compute_wave_momentum(df),
    ]
    result = pd.concat(parts, axis=1)
    result = result.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return result.astype(np.float32)
