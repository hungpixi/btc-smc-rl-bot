"""
SMC (Smart Money Concepts) Features Module — BTC

Phát hiện dấu vết của tổ chức (Smart Money / Market Maker) trên chart BTC:
- Order Block: vùng giá MM đã đặt lệnh lớn
- Fair Value Gap (FVG/Imbalance): vùng giá tạo ra khi giá di chuyển quá nhanh
- BOS/CHOCH: cấu trúc thị trường thay đổi
- Premium/Discount zones: vùng giá hấp dẫn để mua/bán
- Liquidity pools: nơi SL của retail tập trung (target của MM)
"""

import numpy as np
import pandas as pd


def detect_order_blocks(df: pd.DataFrame, ob_lookback: int = 20) -> pd.DataFrame:
    """
    Order Block Detection:
    - Bullish OB: nến giảm cuối cùng trước khi giá bứt phá tăng mạnh
    - Bearish OB: nến tăng cuối cùng trước khi giá dump mạnh

    Bullish OB = nơi MM đã mua → giá thường về test lại rồi tiếp tục tăng.
    """
    result = pd.DataFrame(index=df.index)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    open_ = df["open"].values
    n = len(close)

    bullish_ob_high = np.zeros(n, dtype=np.float32)
    bullish_ob_low = np.zeros(n, dtype=np.float32)
    bearish_ob_high = np.zeros(n, dtype=np.float32)
    bearish_ob_low = np.zeros(n, dtype=np.float32)

    impulse_threshold = 0.005  # 0.5% move để xác nhận là impulse

    for i in range(3, n):
        # Bullish OB: nến i-2 giảm, nến i-1 và i tăng mạnh
        if (open_[i - 2] > close[i - 2]) and (close[i] > open_[i - 2]):
            pct_move = (close[i] - close[i - 2]) / (close[i - 2] + 1e-8)
            if pct_move > impulse_threshold:
                bullish_ob_high[i - 2] = high[i - 2]
                bullish_ob_low[i - 2] = low[i - 2]

        # Bearish OB: nến i-2 tăng, nến i-1 và i giảm mạnh
        if (close[i - 2] > open_[i - 2]) and (close[i] < open_[i - 2]):
            pct_move = (close[i - 2] - close[i]) / (close[i - 2] + 1e-8)
            if pct_move > impulse_threshold:
                bearish_ob_high[i - 2] = high[i - 2]
                bearish_ob_low[i - 2] = low[i - 2]

    # Forward fill trong window để AI biết OB hiện tại còn valid không
    def _ffill_limited(arr, limit=ob_lookback):
        s = pd.Series(arr).replace(0, np.nan)
        return s.ffill(limit=limit).fillna(0).values

    boh = _ffill_limited(bullish_ob_high)
    bol = _ffill_limited(bullish_ob_low)
    beh = _ffill_limited(bearish_ob_high)
    bel = _ffill_limited(bearish_ob_low)

    # Normalize by current price
    c = close + 1e-8
    result["bull_ob_high"] = (boh / c).astype(np.float32)
    result["bull_ob_low"] = (bol / c).astype(np.float32)
    result["bear_ob_high"] = (beh / c).astype(np.float32)
    result["bear_ob_low"] = (bel / c).astype(np.float32)

    # Binary: giá đang trong vùng OB không?
    result["in_bull_ob"] = ((close >= bol) & (close <= boh) & (boh > 0)).astype(np.float32)
    result["in_bear_ob"] = ((close >= bel) & (close <= beh) & (beh > 0)).astype(np.float32)

    return result


def detect_fvg(df: pd.DataFrame, fvg_lookback: int = 30) -> pd.DataFrame:
    """
    Fair Value Gap (FVG / Imbalance):
    - Bullish FVG: candle[i-2].high < candle[i].low → gap chưa được fill
    - Bearish FVG: candle[i-2].low > candle[i].high → gap chưa được fill

    Giá thường về fill FVG trước khi tiếp tục. FVG là vùng entry tốt.
    """
    result = pd.DataFrame(index=df.index)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(close)

    bull_fvg_top = np.zeros(n, dtype=np.float32)
    bull_fvg_bot = np.zeros(n, dtype=np.float32)
    bear_fvg_top = np.zeros(n, dtype=np.float32)
    bear_fvg_bot = np.zeros(n, dtype=np.float32)

    for i in range(2, n):
        # Bullish FVG: gap tăng
        if high[i - 2] < low[i]:
            bull_fvg_top[i] = low[i]
            bull_fvg_bot[i] = high[i - 2]

        # Bearish FVG: gap giảm
        if low[i - 2] > high[i]:
            bear_fvg_top[i] = low[i - 2]
            bear_fvg_bot[i] = high[i]

    def _ffill_limited(arr, limit=fvg_lookback):
        s = pd.Series(arr).replace(0, np.nan)
        return s.ffill(limit=limit).fillna(0).values

    bft = _ffill_limited(bull_fvg_top)
    bfb = _ffill_limited(bull_fvg_bot)
    baft = _ffill_limited(bear_fvg_top)
    bafb = _ffill_limited(bear_fvg_bot)

    c = close + 1e-8
    result["bull_fvg_top"] = (bft / c).astype(np.float32)
    result["bull_fvg_bot"] = (bfb / c).astype(np.float32)
    result["bear_fvg_top"] = (baft / c).astype(np.float32)
    result["bear_fvg_bot"] = (bafb / c).astype(np.float32)

    # Giá đang trong FVG không?
    result["in_bull_fvg"] = ((close >= bfb) & (close <= bft) & (bft > 0)).astype(np.float32)
    result["in_bear_fvg"] = ((close >= bafb) & (close <= baft) & (baft > 0)).astype(np.float32)

    # Size của FVG (lớn = imbalance mạnh)
    result["bull_fvg_size"] = ((bft - bfb) / c).astype(np.float32)
    result["bear_fvg_size"] = ((baft - bafb) / c).astype(np.float32)

    return result


def detect_bos_choch(df: pd.DataFrame, swing_lookback: int = 10) -> pd.DataFrame:
    """
    Break of Structure (BOS) và Change of Character (CHOCH):
    - BOS: giá phá qua swing high/low gần nhất cùng hướng trend → trend tiếp tục
    - CHOCH: giá phá qua swing ngược hướng trend → cảnh báo đảo chiều sớm

    BOS = thuận trend, CHOCH = đảo chiều.
    """
    result = pd.DataFrame(index=df.index)
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values
    n = len(close)

    bos_bull = np.zeros(n, dtype=np.float32)   # Bullish BOS (phá lên)
    bos_bear = np.zeros(n, dtype=np.float32)   # Bearish BOS (phá xuống)
    choch = np.zeros(n, dtype=np.float32)       # Change of character

    prev_sh = 0.0  # Previous swing high
    prev_sl = close[0]  # Previous swing low
    current_bias = 0  # 1 = bullish, -1 = bearish

    for i in range(swing_lookback, n):
        window_high = high[i - swing_lookback: i]
        window_low = low[i - swing_lookback: i]
        local_sh = window_high.max()
        local_sl = window_low.min()

        if close[i] > local_sh:
            if current_bias == -1:
                choch[i] = 1.0  # Bearish → Bullish change
            else:
                bos_bull[i] = 1.0
            current_bias = 1
            prev_sh = close[i]

        elif close[i] < local_sl:
            if current_bias == 1:
                choch[i] = -1.0  # Bullish → Bearish change
            else:
                bos_bear[i] = 1.0
            current_bias = -1
            prev_sl = close[i]

    result["bos_bullish"] = pd.Series(bos_bull, index=df.index).rolling(5).max().fillna(0).astype(np.float32)
    result["bos_bearish"] = pd.Series(bos_bear, index=df.index).rolling(5).max().fillna(0).astype(np.float32)
    result["choch_signal"] = pd.Series(choch, index=df.index).rolling(5).sum().clip(-1, 1).fillna(0).astype(np.float32)
    result["market_bias"] = pd.Series([current_bias] * n, index=df.index, dtype=np.float32)

    return result


def compute_premium_discount(df: pd.DataFrame, lookback: int = 50) -> pd.DataFrame:
    """
    Premium/Discount Zones (Fibonacci 50% level):
    - Discount zone (< 50% của swing range): vùng mua hợp lý
    - Premium zone (> 50% của swing range): vùng bán hợp lý

    Kết hợp với SMC: mua ở Discount + Bullish OB/FVG, bán ở Premium + Bearish OB/FVG.
    """
    result = pd.DataFrame(index=df.index)
    high = df["high"]
    low = df["low"]
    close = df["close"]

    swing_high = high.rolling(lookback).max()
    swing_low = low.rolling(lookback).min()
    swing_range = (swing_high - swing_low).replace(0, 1e-8)
    midpoint = (swing_high + swing_low) / 2

    # Position trong swing range: 0 = đáy, 1 = đỉnh
    position_in_range = (close - swing_low) / swing_range
    result["prem_disc_ratio"] = (position_in_range - 0.5).astype(np.float32)  # negative = discount

    # Khoảng cách tới equilibrium (50%)
    result["dist_to_eq"] = ((close - midpoint) / (swing_range + 1e-8)).astype(np.float32)

    # Fibonacci levels
    result["fib_618"] = ((swing_high - swing_range * 0.382 - close) / close).astype(np.float32)
    result["fib_382"] = ((swing_low + swing_range * 0.382 - close) / close).astype(np.float32)

    return result.fillna(0)


def compute_all_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kết hợp tất cả SMC features. Output: ~28 features.
    """
    parts = [
        detect_order_blocks(df),
        detect_fvg(df),
        detect_bos_choch(df),
        compute_premium_discount(df),
    ]
    result = pd.concat(parts, axis=1)
    result = result.fillna(0.0).replace([np.inf, -np.inf], 0.0)
    return result.astype(np.float32)
