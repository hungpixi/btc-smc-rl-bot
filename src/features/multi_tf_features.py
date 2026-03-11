"""
Multi-Timeframe Features — BTC M15 base, resample lên H1/H4/D1.

Mỗi timeframe tính 16 features:
  price (4) + trend/EMA (3) + momentum (4) + volume (2) + structure (3)

Ý tưởng lấy từ MoonDev (6 TF × 16) nhưng giảm xuống 4 TF đủ dùng cho BTC M15.
"""

import numpy as np
import pandas as pd
from typing import Dict


def _compute_tf_features(df: pd.DataFrame, suffix: str) -> pd.DataFrame:
    """
    Tính 16 features cho 1 timeframe.
    df: OHLCV với DatetimeIndex.
    suffix: '_m15', '_h1', '_h4', '_d1'
    """
    result = pd.DataFrame(index=df.index)
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df.get("volume", pd.Series(1, index=df.index))

    # === PRICE (4 features) ===
    # Normalize theo rolling 20-period std để scale tương đối
    c_pct = close.pct_change().fillna(0)
    result[f"return_1{suffix}"] = c_pct.clip(-0.05, 0.05).astype(np.float32)
    result[f"return_5{suffix}"] = close.pct_change(5).fillna(0).clip(-0.1, 0.1).astype(np.float32)

    # High-Low range (volatility proxy)
    hl_range = (high - low) / (close + 1e-8)
    result[f"hl_range{suffix}"] = hl_range.clip(0, 0.05).astype(np.float32)

    # Close position trong bar (0 = close ở đáy bar, 1 = close ở đỉnh bar)
    hl_span = (high - low).replace(0, 1e-8)
    result[f"close_pos_in_bar{suffix}"] = ((close - low) / hl_span).clip(0, 1).astype(np.float32)

    # === TREND / EMA (3 features) ===
    ema34 = close.ewm(span=34, adjust=False).mean()
    ema89 = close.ewm(span=89, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    result[f"ema34_dist{suffix}"] = ((close - ema34) / (close + 1e-8)).clip(-0.1, 0.1).astype(np.float32)
    result[f"ema89_dist{suffix}"] = ((close - ema89) / (close + 1e-8)).clip(-0.1, 0.1).astype(np.float32)
    result[f"ema34_89_cross{suffix}"] = ((ema34 - ema89) / (close + 1e-8)).clip(-0.05, 0.05).astype(np.float32)

    # === MOMENTUM (4 features) ===
    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    result[f"rsi14{suffix}"] = (rsi / 100 - 0.5).fillna(0).astype(np.float32)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    result[f"macd_hist{suffix}"] = ((macd - macd_signal) / (close + 1e-8)).clip(-0.02, 0.02).fillna(0).astype(np.float32)

    # CCI simplified
    tp = (high + low + close) / 3
    sma_tp = tp.rolling(20).mean()
    mad = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    cci = (tp - sma_tp) / (0.015 * mad + 1e-8)
    result[f"cci{suffix}"] = (cci / 200).clip(-1, 1).fillna(0).astype(np.float32)

    # Stoch K
    period = 14
    lowest = low.rolling(period).min()
    highest = high.rolling(period).max()
    stoch_k = (close - lowest) / (highest - lowest + 1e-8) * 100
    result[f"stoch_k{suffix}"] = (stoch_k / 100 - 0.5).fillna(0).astype(np.float32)

    # === VOLUME (2 features) ===
    vol_sma = volume.rolling(20).mean().replace(0, 1e-8)
    result[f"vol_ratio{suffix}"] = (volume / vol_sma).clip(0, 5).fillna(1).astype(np.float32)

    # OBV momentum
    obv = (np.sign(close.diff()) * volume).cumsum()
    obv_sma = obv.rolling(20).mean()
    result[f"obv_mom{suffix}"] = ((obv - obv_sma) / (vol_sma * 20 + 1e-8)).clip(-2, 2).fillna(0).astype(np.float32)

    # === STRUCTURE (3 features) ===
    # ADX simplified
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    result[f"atr_pct{suffix}"] = (atr14 / (close + 1e-8)).clip(0, 0.05).fillna(0).astype(np.float32)

    # Bollinger band position
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    result[f"bb_position{suffix}"] = ((close - bb_mid) / (2 * bb_std + 1e-8)).clip(-2, 2).fillna(0).astype(np.float32)

    # Price above/below key SMAs
    result[f"above_ema200{suffix}"] = (close > ema200).astype(np.float32)

    return result


def load_and_resample(df_m15: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Resample M15 base data lên H1, H4, D1.
    """
    agg_rules = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    # Chỉ resample cột OHLCV
    cols = ["open", "high", "low", "close", "volume"]
    available = [c for c in cols if c in df_m15.columns]
    df_base = df_m15[available].copy()

    timeframes = {
        "m15": df_base,
        "h1": df_base.resample("1h").agg({c: agg_rules[c] for c in available}).dropna(),
        "h4": df_base.resample("4h").agg({c: agg_rules[c] for c in available}).dropna(),
        "d1": df_base.resample("1D").agg({c: agg_rules[c] for c in available}).dropna(),
    }
    return timeframes


def compute_all_mtf_features(df_m15: pd.DataFrame) -> pd.DataFrame:
    """
    Main: tính features cho 4 TF và align về index M15.
    Output: 4 × 16 = 64 features.
    """
    timeframes = load_and_resample(df_m15)
    base_index = df_m15.index

    all_dfs = []
    for tf_name, df_tf in timeframes.items():
        tf_features = _compute_tf_features(df_tf, suffix=f"_{tf_name}")
        # Align về M15 (forward fill từ TF cao hơn)
        tf_aligned = tf_features.reindex(base_index, method="ffill")
        all_dfs.append(tf_aligned)

    result = pd.concat(all_dfs, axis=1)
    result = result.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return result.astype(np.float32)
