"""
Main CLI — BTC SMC RL Bot.

Commands:
  python main.py --mode train --data data/btcusd_m15.csv --timesteps 2000000
  python main.py --mode backtest --data data/btcusd_m15_test.csv --model models/best_model.zip
  python main.py --mode gen-mql5 --model models/best_model.zip
"""

import argparse
import logging
import sys
import numpy as np
import pandas as pd
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def cmd_train(args):
    from src.features.feature_pipeline import build_features, load_btc_csv
    from src.models.train_ppo import train_ppo

    logger.info(f"📂 Loading data: {args.data}")
    df = load_btc_csv(args.data)
    logger.info(f"   Loaded {len(df):,} bars | {df.index[0]} → {df.index[-1]}")

    # Build features
    features, raw = build_features(df, verbose=True)
    feat_arr = features.values

    # Train/Val split (80/20 theo thời gian)
    split = int(len(feat_arr) * 0.8)
    features_train = feat_arr[:split]
    raw_train = raw.iloc[:split]
    features_val = feat_arr[split:]
    raw_val = raw.iloc[split:]

    logger.info(f"\n📊 Split: train={len(features_train):,} | val={len(features_val):,}")

    model = train_ppo(
        features_train=features_train,
        raw_train=raw_train,
        features_val=features_val,
        raw_val=raw_val,
        output_dir=args.output,
        timesteps=args.timesteps,
        device=args.device,
    )
    logger.info("✅ Training done!")


def cmd_backtest(args):
    from src.features.feature_pipeline import build_features, load_btc_csv
    from src.env.btc_trading_env import BTCTradingEnv
    from stable_baselines3 import PPO

    logger.info(f"📂 Loading test data: {args.data}")
    df = load_btc_csv(args.data)
    features, raw = build_features(df, verbose=False)
    feat_arr = features.values

    logger.info(f"🤖 Loading model: {args.model}")
    model = PPO.load(args.model)

    env = BTCTradingEnv(feat_arr, raw, random_start=False)
    obs, _ = env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

    summary = env.get_performance_summary()
    trades = env.get_trade_log()

    print("\n" + "=" * 60)
    print("  📊 BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Total Return:   {summary['total_return']:.2f}%")
    print(f"  Total Trades:   {summary['total_trades']}")
    print(f"  Win Rate:       {summary['win_rate']:.1f}%")
    print(f"  Profit Factor:  {summary['profit_factor']:.2f}")
    print(f"  Sharpe Ratio:   {summary['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown:   {summary['max_drawdown']:.2f}%")
    print(f"  Avg Win:        ${summary['avg_win']:.2f}")
    print(f"  Avg Loss:       ${summary['avg_loss']:.2f}")
    print("=" * 60)

    if len(trades) > 0 and args.save_trades:
        trades.to_csv("backtest_trades.csv", index=False)
        logger.info("💾 Trades saved: backtest_trades.csv")


def cmd_gen_mql5(args):
    logger.info("🔧 Generating MQL5 EA...")
    from generate_mql5 import generate_btc_ea
    generate_btc_ea(model_path=args.model, output_path=args.output)
    logger.info(f"✅ MQL5 generated: {args.output}")


def main():
    parser = argparse.ArgumentParser(
        description="BTC SMC RL Bot — PPO + Smart Money Concepts",
    )
    parser.add_argument("--mode", choices=["train", "backtest", "gen-mql5"], required=True)
    parser.add_argument("--data", default="data/btcusd_m15.csv", help="Path to M15 CSV")
    parser.add_argument("--model", default="models/best_model.zip", help="Path to saved model")
    parser.add_argument("--output", default="models", help="Output directory for train / path for mql5")
    parser.add_argument("--timesteps", type=int, default=2_000_000)
    parser.add_argument("--device", default="auto", help="cpu / cuda / auto")
    parser.add_argument("--save-trades", action="store_true")

    args = parser.parse_args()

    if args.mode == "train":
        cmd_train(args)
    elif args.mode == "backtest":
        cmd_backtest(args)
    elif args.mode == "gen-mql5":
        cmd_gen_mql5(args)


if __name__ == "__main__":
    main()
