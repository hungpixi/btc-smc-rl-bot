"""
BTCTradingEnv — Gymnasium Environment cho BTC Trading.

Thiết kế:
- 6 discrete actions: Hold, Buy+SL_small, Buy+SL_medium, Buy+SL_large,
                      Sell+SL_small, Sell+SL_medium, Sell+SL_large
  → PPO tự học khi nào entry VÀ SL phù hợp
- TP luôn = SL × 3 (3R cố định)
- Không trailing stop (tránh lỗi slippage live)
- Observation: window 64 bars (theo MoonDev) → shape (64 × n_features,)
- Spread: $18 USDT (Exness BTCUSD actual)
- Lot: 0.001 BTC, PnL = (exit - entry) * lot

SL buckets (USDT):
  SL_small:  $50  → TP $150
  SL_medium: $100 → TP $300
  SL_large:  $200 → TP $600

Reward function:
- Sharpe-based (20-bar rolling)
- Bonus +2.0 khi TP hit
- Penalty -0.67 khi SL hit (1:3R)
- Penalty nếu trade giờ Asian thấp liquidity
- Penalty nhỏ nếu overtrading (cooldown)
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Optional, Tuple

import logging

logger = logging.getLogger(__name__)

# === BTC Contract Spec (Exness BTCUSD) ===
# 1 lot = 1 BTC, PnL per $1 move = $1/lot
# Cần verify trong MT5: Specification → Contract Size, Tick Value
BTC_SPREAD_USD = 18.0      # $18 spread, tính 1 lần khi mở lệnh
BTC_LOT = 0.001            # 0.001 BTC = contract nhỏ nhất
BTC_CONTRACT_SIZE = 1.0    # 1 lot = 1 BTC
BTC_TICK_VALUE = 1.0       # $1/point với lot 1.0 → $0.001/point với lot 0.001

# SL buckets (USDT) → TP = SL × 3
SL_BUCKETS = [50.0, 100.0, 200.0]  # small, medium, large
TP_RATIO = 3.0

# Action mapping:
# 0 = Hold
# 1,2,3 = Buy + SL[0,1,2]
# 4,5,6 = Sell + SL[0,1,2]
N_ACTIONS = 7

# Session: ưu tiên London/NY (08-21 UTC)
PREFERRED_HOURS_UTC = set(range(8, 21))


class BTCTradingEnv(gym.Env):
    """
    BTC Trading Environment với PPO-optimized SL placement.

    Innovation so với XAUUSD bot:
    - SL là một phần của action (PPO học cả entry VÀ SL size)
    - Window observation 64 bars (không chỉ 1 bar)
    - Session-aware reward (penalty nhẹ giờ Asian)
    - Không trailing (tránh lỗi live trading)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        features: np.ndarray,          # (N, n_features) - pre-computed
        raw_df: pd.DataFrame,          # OHLCV aligned với features
        initial_balance: float = 5000.0,
        window_size: int = 64,
        reward_mode: str = "sharpe",
        random_start: bool = True,
        max_steps: Optional[int] = None,
        trade_cooldown: int = 4,        # Chờ 4 bars M15 = 1 giờ trước khi trade tiếp
        session_penalty: float = 0.3,   # Penalty khi trade giờ Asian
        **kwargs,
    ):
        super().__init__()

        assert len(features) == len(raw_df), "features và raw_df phải cùng độ dài"

        self.features = features.astype(np.float32)
        self.n_features = features.shape[1]
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.reward_mode = reward_mode
        self.random_start = random_start
        self.trade_cooldown = trade_cooldown
        self.session_penalty = session_penalty

        # Pre-cache price arrays
        self._close = raw_df["close"].values.astype(np.float64)
        self._high = raw_df["high"].values.astype(np.float64)
        self._low = raw_df["low"].values.astype(np.float64)
        self._timestamps = raw_df.index
        self._data_len = len(features)

        # Observation: flatten (64 bars × n_features) + state (5)
        # state: [position, sl, tp, unrealized_pnl_norm, bars_since_trade_norm]
        obs_size = window_size * self.n_features + 5
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )

        # Action space: 7 actions
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.max_steps = max_steps or (self._data_len - window_size - 1)
        self._returns_buf = np.zeros(20, dtype=np.float64)
        self._obs_buffer = np.zeros(obs_size, dtype=np.float32)

        self.reset()

    # ─────────────────────────────────────────
    #  RESET
    # ─────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        max_start = self._data_len - self.max_steps - self.window_size
        if self.random_start and max_start > 0:
            self.start_idx = self.np_random.integers(0, max(1, max_start))
        else:
            self.start_idx = self.window_size  # Đủ warmup

        self.current_step = 0
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.position = 0       # 1=long, -1=short, 0=flat
        self.entry_price = 0.0
        self.current_sl = 0.0
        self.current_tp = 0.0
        self.total_trades = 0
        self.winning_trades = 0
        self.total_pnl = 0.0
        self.max_equity = self.initial_balance
        self.max_drawdown = 0.0
        self._prev_equity = self.initial_balance
        self._bars_since_trade = 99
        self.equity_history = [self.initial_balance]
        self.trade_log = []
        self._returns_buf[:] = 0
        self._returns_idx = 0
        self._returns_count = 0

        return self._get_obs(), {}

    # ─────────────────────────────────────────
    #  OBSERVATION
    # ─────────────────────────────────────────
    def _idx(self) -> int:
        return self.start_idx + self.current_step

    def _get_obs(self) -> np.ndarray:
        idx = self._idx()

        # Window: 64 bars × n_features
        window_start = idx - self.window_size + 1
        window_start = max(0, window_start)
        window_data = self.features[window_start: idx + 1]

        # Pad nếu thiếu bars đầu
        if len(window_data) < self.window_size:
            pad = np.zeros((self.window_size - len(window_data), self.n_features), dtype=np.float32)
            window_data = np.vstack([pad, window_data])

        flat_window = window_data.flatten()

        # State vector (5)
        price = self._close[idx]
        unrealized = 0.0
        if self.position != 0:
            unrealized = (price - self.entry_price) * self.position * BTC_LOT * BTC_CONTRACT_SIZE
        sl_norm = self.current_sl / (price + 1e-8) if self.current_sl > 0 else 0.0
        tp_norm = self.current_tp / (price + 1e-8) if self.current_tp > 0 else 0.0

        state = np.array([
            float(self.position),
            unrealized / (self.initial_balance + 1e-8),
            sl_norm,
            tp_norm,
            min(self._bars_since_trade / 20.0, 1.0),
        ], dtype=np.float32)

        obs = np.concatenate([flat_window, state])
        return obs

    # ─────────────────────────────────────────
    #  STEP
    # ─────────────────────────────────────────
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        idx = self._idx()
        price = self._close[idx]
        high = self._high[idx]
        low = self._low[idx]
        realized_pnl = 0.0
        self._bars_since_trade += 1

        # === Check SL/TP hit FIRST ===
        if self.position != 0:
            sl_tp_pnl = self._check_sl_tp(high, low, price)
            if sl_tp_pnl != 0:
                realized_pnl = sl_tp_pnl

        # === Execute action (chỉ khi flat và đủ cooldown) ===
        is_session_ok = self._timestamps[idx].hour in PREFERRED_HOURS_UTC
        session_pen = 0.0

        if self.position == 0 and self._bars_since_trade >= self.trade_cooldown:
            if action in (1, 2, 3):  # BUY + SL bucket
                sl_idx = action - 1  # 0, 1, 2
                self._open_position(1, price, SL_BUCKETS[sl_idx])
                if not is_session_ok:
                    session_pen = self.session_penalty

            elif action in (4, 5, 6):  # SELL + SL bucket
                sl_idx = action - 4  # 0, 1, 2
                self._open_position(-1, price, SL_BUCKETS[sl_idx])
                if not is_session_ok:
                    session_pen = self.session_penalty

        # action == 0 (Hold) hoặc đang có vị thế → không làm gì

        # === Update equity ===
        unrealized = 0.0
        if self.position != 0:
            unrealized = (price - self.entry_price) * self.position * BTC_LOT * BTC_CONTRACT_SIZE
        self.equity = self.balance + unrealized

        # Returns ring buffer (cho Sharpe)
        ret = (self.equity - self._prev_equity) / (abs(self._prev_equity) + 1e-10)
        self._returns_buf[self._returns_idx % 20] = ret
        self._returns_idx += 1
        self._returns_count = min(self._returns_count + 1, 20)
        self._prev_equity = self.equity

        # Drawdown
        if self.equity > self.max_equity:
            self.max_equity = self.equity
        dd = (self.max_equity - self.equity) / (self.max_equity + 1e-10)
        if dd > self.max_drawdown:
            self.max_drawdown = dd

        # === Reward ===
        reward = self._calc_reward(realized_pnl, dd) - session_pen

        self.equity_history.append(self.equity)
        self.current_step += 1

        terminated = self.equity <= self.initial_balance * 0.5
        truncated = (self._idx() >= self._data_len - 1) or (self.current_step >= self.max_steps)

        if terminated or truncated:
            if self.position != 0:
                self._close_position(price, reason="end")
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
        else:
            obs = self._get_obs()

        return obs, float(reward), terminated, truncated, self._get_info()

    # ─────────────────────────────────────────
    #  POSITION MANAGEMENT
    # ─────────────────────────────────────────
    def _open_position(self, direction: int, price: float, sl_dist: float):
        """Mở vị thế. Trừ spread ngay khi vào lệnh."""
        spread_cost = BTC_SPREAD_USD * BTC_LOT  # Chi phí spread

        if direction == 1:  # Long: mua ask
            self.entry_price = price + BTC_SPREAD_USD * 0.5
            self.current_sl = self.entry_price - sl_dist
            self.current_tp = self.entry_price + sl_dist * TP_RATIO
        else:  # Short: bán bid
            self.entry_price = price - BTC_SPREAD_USD * 0.5
            self.current_sl = self.entry_price + sl_dist
            self.current_tp = self.entry_price - sl_dist * TP_RATIO

        self.position = direction
        self.total_trades += 1
        self._bars_since_trade = 0

        # Trừ spread ngay khi mở
        self.balance -= spread_cost

    def _close_position(self, exit_price: float, reason: str = "manual") -> float:
        """Đóng vị thế, tính PnL."""
        if self.position == 0:
            return 0.0

        # PnL: (exit - entry) × direction × lot × contract_size
        pnl = (exit_price - self.entry_price) * self.position * BTC_LOT * BTC_CONTRACT_SIZE

        self.balance += pnl
        self.total_pnl += pnl
        if pnl > 0:
            self.winning_trades += 1

        self.trade_log.append({
            "step": self.current_step,
            "type": "LONG" if self.position == 1 else "SHORT",
            "entry": self.entry_price,
            "exit": exit_price,
            "sl": self.current_sl,
            "tp": self.current_tp,
            "pnl": pnl,
            "balance": self.balance,
            "reason": reason,
        })

        self.position = 0
        self.entry_price = 0.0
        self.current_sl = 0.0
        self.current_tp = 0.0
        self._bars_since_trade = 0

        return pnl

    def _check_sl_tp(self, high: float, low: float, close: float) -> float:
        """Check SL/TP dùng high/low của bar (giống EA MT5, không trailing)."""
        if self.position == 1:  # LONG
            if low <= self.current_sl:
                return self._close_position(self.current_sl, reason="SL")
            if high >= self.current_tp:
                return self._close_position(self.current_tp, reason="TP")
        elif self.position == -1:  # SHORT
            if high >= self.current_sl:
                return self._close_position(self.current_sl, reason="SL")
            if low <= self.current_tp:
                return self._close_position(self.current_tp, reason="TP")
        return 0.0

    # ─────────────────────────────────────────
    #  REWARD
    # ─────────────────────────────────────────
    def _calc_reward(self, realized_pnl: float, dd: float) -> float:
        """
        Reward design:
        - Base: Sharpe ratio 20-bar rolling
        - TP hit: +2.0 (khuyến khích để bot chạy tới TP)
        - SL hit: -0.67 (tỷ lệ 1:3R → loss nhỏ hơn win)
        - Drawdown penalty nếu vượt 10%
        - Blowup penalty nếu equity < 50%
        """
        # Base reward: rolling Sharpe
        if self.reward_mode == "sharpe" and self._returns_count >= 5:
            m = self._returns_buf.mean()
            s = self._returns_buf.std() + 1e-10
            reward = m / s * 0.1  # scale nhỏ, không dominate
        else:
            reward = realized_pnl / (self.initial_balance + 1e-10) * 10

        # 3R enforcement
        last_trade = self.trade_log[-1] if self.trade_log else None
        if last_trade is not None and last_trade["step"] == self.current_step - 1:
            if last_trade["reason"] == "TP":
                reward += 2.0   # Bonus lớn khi đạt TP (3R)
            elif last_trade["reason"] == "SL":
                reward -= 0.67  # Penalty nhỏ hơn bonus TP theo tỷ lệ 1:3R

        # Drawdown penalty
        if dd > 0.10:
            reward -= (dd - 0.10) * 20

        # Blowup penalty
        if self.equity <= self.initial_balance * 0.5:
            reward -= 100.0

        return float(np.clip(reward, -10.0, 10.0))

    # ─────────────────────────────────────────
    #  INFO
    # ─────────────────────────────────────────
    def _get_info(self) -> dict:
        wr = self.winning_trades / max(1, self.total_trades) * 100
        ret = (self.equity - self.initial_balance) / self.initial_balance * 100
        return {
            "balance": self.balance,
            "equity": self.equity,
            "position": self.position,
            "total_trades": self.total_trades,
            "win_rate": wr,
            "total_pnl": self.total_pnl,
            "total_return": ret,
            "max_drawdown": self.max_drawdown * 100,
        }

    def get_trade_log(self) -> pd.DataFrame:
        return pd.DataFrame(self.trade_log) if self.trade_log else pd.DataFrame()

    def get_performance_summary(self) -> dict:
        info = self._get_info()
        eq = np.array(self.equity_history)
        if len(eq) > 1:
            rets = np.diff(eq) / (np.abs(eq[:-1]) + 1e-10)
            sharpe = rets.mean() / (rets.std() + 1e-10) * np.sqrt(252 * 24 * 4)  # M15 annualize
        else:
            sharpe = 0.0

        tl = self.get_trade_log()
        pf, avg_win, avg_loss = 0, 0, 0
        if len(tl) > 0:
            pnls = tl["pnl"].values
            gp = pnls[pnls > 0].sum()
            gl = abs(pnls[pnls < 0].sum())
            pf = gp / (gl + 1e-10)
            avg_win = pnls[pnls > 0].mean() if (pnls > 0).any() else 0
            avg_loss = pnls[pnls < 0].mean() if (pnls < 0).any() else 0

        return {
            **info,
            "sharpe_ratio": sharpe,
            "profit_factor": pf,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
        }
