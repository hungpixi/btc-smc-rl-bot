# 🤖 BTC SMC RL Trading Bot

> Ứng dụng Reinforcement Learning (PPO) + **Smart Money Concepts** để trade BTC trên MetaTrader 5. Xuất file `.mq5` chạy được ngay.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Made with AI](https://img.shields.io/badge/AI%20Assisted-Antigravity-purple)](https://comarai.com)

---

## 🎯 Điểm Khác Biệt So Với [XAUUSD Ichimoku Bot](https://github.com/hungpixi/xauusd-ichimoku-rl-bot)

| Điểm | XAUUSD Ichimoku Bot | BTC SMC RL Bot (bot này) |
|------|---------------------|--------------------------|
| **Indicators** | Ichimoku Cloud (4TF) | SMC: Order Block, FVG, BOS/CHOCH |
| **SL placement** | Fixed $5 | PPO tự học (3 buckets: $50/$100/$200) |
| **TP** | Fixed $3 | SL × 3R cố định (≥ 3R) |
| **Trailing stop** | ✅ Có | ❌ Không (tránh lỗi slippage live) |
| **Observation** | 1 bar | 64 bars window (MoonDev-style) |
| **Session filter** | Không | London/NY (08-21 UTC) |
| **Wave analysis** | Không | Elder Ray, CCI, Williams %R |
| **Target asset** | XAUUSD | BTCUSD |

---

## 🧠 Tư Duy Thiết Kế

### Tại sao bỏ Ichimoku cho BTC?
BTC có đặc thù khác vàng: momentum mạnh hơn, sóng Elliott rõ hơn, ít ranging. Ichimoku hoạt động tốt cho trending market dài hạn nhưng signal lag với BTC biến động nhanh.

### Tại sao để PPO tự chọn SL?
SL quá nhỏ → bị hit liên tục bởi noise. SL quá lớn → risk/reward kém. PPO học được từng điểm vào lệnh nên cần SL phù hợp với volatility thực tế lúc đó. 3 buckets ($50/$100/$200) cho bot đủ linh hoạt mà vẫn kiểm soát được risk.

### Tại sao không trailing stop?
Trailing stop trong backtest tốt nhưng live trading bị lỗi do: xử lý tín hiệu có độ trễ, slippage broker, lệnh thị trường giờ biến động cao. Với 3R cố định, không cần trailing để đạt risk/reward tốt.

---

## ⚡ Bắt Đầu

### Cài đặt
```bash
pip install btc-smc-rl
```

### Chuẩn bị data
Export CSV từ MT5: `BTCUSD M15` → đặt vào `data/btcusd_m15.csv`

```
📂 btc-smc-rl-bot/
├── data/
│   └── btcusd_m15.csv   ← M15 OHLCV từ MT5
```

### Chạy

```bash
# Train PPO (2M steps ~ 30-60 phút tùy GPU)
python main.py --mode train --data data/btcusd_m15.csv --timesteps 2000000

# Backtest
python main.py --mode backtest --data data/btcusd_m15_test.csv --model models/best_model.zip

# Xuất MQL5 EA
python main.py --mode gen-mql5
```

---

## 🏗️ Kiến Trúc

```
BTCUSD M15 CSV
      ↓
Feature Engineering (~116 features)
  ├── Multi-TF (M15/H1/H4/D1): 64 features × 16 mỗi TF
  ├── Wave: candle strength, swing H/L, Elder Ray, CCI, Williams %R
  ├── SMC: Order Block, Fair Value Gap, BOS/CHOCH, Premium/Discount
  └── Microstructure: session, time encoding, volume imbalance
      ↓
BTCTradingEnv (Gymnasium)
  ├── Observation: window 64 bars × 116 features (flattened)
  ├── Actions: 7 (Hold | Buy×3SL | Sell×3SL)
  ├── TP = SL × 3R (cố định)
  └── Reward: Sharpe + 3R enforcement + session penalty
      ↓
PPO Training (Stable-Baselines3)
  └── Policy: MLP [512, 256, 256]
      ↓
BTC_SMC_RL.mq5 → MT5 BTCUSD M15
```

---

## 📂 Feature Groups

### Wave Features (~20)
Đo lực sóng đẩy và sóng hồi:
- **Candle strength**: body ratio, wick analysis
- **Swing structure**: Higher High/Low detection
- **Elder Ray**: Bull Power / Bear Power (Dr. Alexander Elder)
- **Momentum**: RSI divergence, CCI, Williams %R, price velocity

### SMC Features (~28)
Phát hiện dấu vết Smart Money:
- **Order Block**: vùng MM đặt lệnh lớn (Bullish/Bearish OB)
- **Fair Value Gap (FVG)**: vùng imbalance giá chưa fill
- **BOS/CHOCH**: cấu trúc thị trường thay đổi
- **Premium/Discount**: Fibonacci 50%, vùng mua/bán hợp lý

### Multi-TF Features (64)
4 khung thời gian × 16 features/TF:
- M15 (signal) / H1 (mid-term) / H4 (major trend) / D1 (bias)
- EMA, RSI, MACD, CCI, Stoch, volume, ATR, Bollinger

---

## ⚙️ Config

| Param | Default | Mô tả |
|-------|---------|-------|
| `--timesteps` | 2,000,000 | Số bước train PPO |
| SL Small | $50 → TP $150 | Thị trường hẹp (ATR < 0.3%) |
| SL Medium | $100 → TP $300 | Trung bình |
| SL Large | $200 → TP $600 | Thị trường rộng (ATR > 0.6%) |
| Spread | $18 | Exness BTCUSD (cần verify) |
| Lot | 0.001 BTC | Min lot |
| Session | 08-21 UTC | London + NY |
| Cooldown | 4 bars M15 | Chờ 1 giờ sau trade |

---

## 📚 Tham Khảo

- [xauusd-ichimoku-rl-bot](https://github.com/hungpixi/xauusd-ichimoku-rl-bot) — Base architecture
- [MoonDev DRL Bot](https://github.com/forbbiden403/tradingbot) — Window observation, 150+ features idea
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) — PPO implementation
- Smart Money Concepts (ICT) — Trading methodology

---

## 🤝 Bạn Muốn Bot BTC Tương Tự?

| Bạn cần | Chúng tôi đã làm ✅ |
|---------|---------------------|
| Bot BTC tự động cho MT5 | RL Bot BTC + SMC indicators |
| SL/TP tối ưu | PPO học 3 SL buckets, TP cố định 3R |
| Backtest nhanh | Pipeline đầy đủ train → backtest → MQL5 |

<table>
<tr>
<td align="center"><a href="https://comarai.com"><b>🌐 Demo</b></a></td>
<td align="center"><a href="https://zalo.me/0834422439"><b>💬 Zalo</b></a></td>
<td align="center"><a href="mailto:hungphamphunguyen@gmail.com"><b>📧 Email</b></a></td>
</tr>
</table>

**[Comarai](https://comarai.com)** — AI Automation Agency | 4 nhân viên AI chạy 24/7: Em Trade 🤖 · Em Content 📝 · Em Marketing 📢 · Em Sale 💼

> *"Thời gian là tài sản quý nhất. Để AI làm những việc lặp lại, bạn tập trung vào chiến lược."*  
> — Phạm Phú Nguyễn Hưng, Founder

---

*Built with ❤️ by [hungpixi](https://github.com/hungpixi) × AI (Antigravity)*
