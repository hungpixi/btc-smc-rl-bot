"""
Lot Size Optimizer — Grid search sau khi train PPO.

Chạy backtest với model đã train trên nhiều lot sizes,
chọn lot tốt nhất theo Sharpe + DD constraint.

Usage:
  python run_lot_optimizer.py --model models/best_model.zip --data data/btcusd_m15_val.csv

Output:
  - Bảng kết quả
  - best_lot.txt: lot tối ưu → dùng trong MQL5 EA
"""

import argparse
import numpy as np
import pandas as pd
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

LOT_GRID = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10]   # Range [0.01, 0.1] per yêu cầu


def backtest_with_lot(model, features_arr, raw_df, lot_size, initial_balance=5000.0):
    """Chạy 1 episode với lot_size cố định, trả về metrics."""
    from src.env.btc_trading_env import BTCTradingEnv, BTC_SPREAD_USD, BTC_CONTRACT_SIZE

    # Override lot_size trong env thông qua monkey-patch tạm
    env = BTCTradingEnv(features_arr, raw_df, initial_balance=initial_balance, random_start=False)
    # Override lot constant cho episode này
    import src.env.btc_trading_env as env_module
    original_lot = env_module.BTC_LOT
    env_module.BTC_LOT = lot_size

    obs, _ = env.reset()
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

    # Restore
    env_module.BTC_LOT = original_lot

    summary = env.get_performance_summary()
    tl = env.get_trade_log()

    trades_per_month = len(tl) / max(1, len(raw_df) / (4 * 24 * 30))  # M15: 4bars/h
    return {
        "lot": lot_size,
        "total_return_pct": summary["total_return"],
        "sharpe": summary["sharpe_ratio"],
        "max_dd_pct": summary["max_drawdown"],
        "total_trades": summary["total_trades"],
        "win_rate": summary["win_rate"],
        "profit_factor": summary["profit_factor"],
        "avg_win": summary["avg_win"],
        "avg_loss": summary["avg_loss"],
        "trades_per_month_est": trades_per_month,
    }


def optimize_lot(model_path: str, data_path: str, initial_balance: float = 5000.0, max_dd_limit: float = 10.0):
    """
    Grid search lot sizes, chọn tốt nhất theo:
    1. DD <= max_dd_limit (10%)
    2. Maximize Sharpe ratio
    3. Bonus nếu win rate > 60%
    """
    from stable_baselines3 import PPO
    from src.features.feature_pipeline import build_features, load_btc_csv

    logger.info(f"📂 Loading model: {model_path}")
    model = PPO.load(model_path)

    logger.info(f"📂 Loading data: {data_path}")
    df = load_btc_csv(data_path)
    features, raw = build_features(df, verbose=False)
    feat_arr = features.values

    logger.info(f"\n🔍 Running lot grid search: {LOT_GRID}")
    logger.info(f"   Constraint: MaxDD <= {max_dd_limit}%")
    logger.info(f"   Metric: Sharpe ratio (maximize)")
    logger.info("-" * 75)

    results = []
    for lot in LOT_GRID:
        try:
            r = backtest_with_lot(model, feat_arr, raw, lot, initial_balance)
            results.append(r)
            status = "✅" if r["max_dd_pct"] <= max_dd_limit else "❌ DD exceeded"
            logger.info(
                f"  lot={lot:.3f} | Return={r['total_return_pct']:+.1f}% | "
                f"Sharpe={r['sharpe']:.2f} | DD={r['max_dd_pct']:.1f}% | "
                f"WR={r['win_rate']:.1f}% | PF={r['profit_factor']:.2f} | {status}"
            )
        except Exception as e:
            logger.warning(f"  lot={lot:.3f} FAILED: {e}")

    if not results:
        logger.error("❌ Không có kết quả nào!")
        return None

    # Filter: chỉ giữ những lot không vi phạm DD
    valid = [r for r in results if r["max_dd_pct"] <= max_dd_limit]
    if not valid:
        logger.warning("⚠️ Không có lot nào trong DD limit, lấy lot nhỏ nhất an toàn.")
        valid = sorted(results, key=lambda x: x["max_dd_pct"])[:2]

    # Score: Sharpe + bonus win_rate
    def score(r):
        win_bonus = 0.5 if r["win_rate"] >= 60 else 0
        return r["sharpe"] + win_bonus

    best = max(valid, key=score)

    logger.info(f"\n{'='*75}")
    logger.info(f"🏆 BEST LOT: {best['lot']:.3f}")
    logger.info(f"   Return:    {best['total_return_pct']:+.1f}%")
    logger.info(f"   Sharpe:    {best['sharpe']:.2f}")
    logger.info(f"   Max DD:    {best['max_dd_pct']:.1f}%")
    logger.info(f"   Win Rate:  {best['win_rate']:.1f}%")
    logger.info(f"   PF:        {best['profit_factor']:.2f}")
    logger.info(f"{'='*75}")

    # Save result
    best_lot_path = "models/best_lot.txt"
    with open(best_lot_path, "w") as f:
        f.write(f"best_lot={best['lot']}\n")
        for k, v in best.items():
            f.write(f"{k}={v}\n")
    logger.info(f"\n💾 Saved: {best_lot_path}")
    logger.info(f"   → Cập nhật InpFixedLot={best['lot']} trong MQL5 EA")

    # Full results table
    df_res = pd.DataFrame(results)
    df_res.to_csv("models/lot_optimization_results.csv", index=False)
    logger.info(f"   → Full table: models/lot_optimization_results.csv")

    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/best_model.zip")
    parser.add_argument("--data",  default="data/btcusd_m15_val.csv")
    parser.add_argument("--balance", type=float, default=5000.0)
    parser.add_argument("--max-dd", type=float, default=10.0, help="Max DD% constraint")
    args = parser.parse_args()

    best = optimize_lot(args.model, args.data, args.balance, args.max_dd)
    if best:
        print(f"\n✅ Best lot: {best['lot']}")
        print(f"   Expected return: {best['total_return_pct']:+.1f}% | Sharpe: {best['sharpe']:.2f}")


if __name__ == "__main__":
    main()
