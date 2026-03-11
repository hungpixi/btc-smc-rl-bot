"""
PPO Training cho BTC SMC RL Bot.

Config tối ưu cho BTC M15:
- Timesteps: 2,000,000 (gấp đôi XAUUSD vì M15 ít bars hơn M1)
- Policy network lớn hơn (window obs = 64 × 116 dim)
- Checkpoint mỗi 100k steps
- Evaluate trên validation set sau mỗi checkpoint
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, BaseCallback
)
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import logging

logger = logging.getLogger(__name__)


class ProgressCallback(BaseCallback):
    """Log progress + metrics mỗi 50k steps."""

    def __init__(self, log_interval: int = 50_000, verbose: int = 0):
        super().__init__(verbose)
        self.log_interval = log_interval

    def _on_step(self) -> bool:
        if self.n_calls % self.log_interval == 0:
            logger.info(f"  Step {self.n_calls:,} | Timesteps: {self.num_timesteps:,}")
        return True


def make_env(features: np.ndarray, raw_df: pd.DataFrame, **env_kwargs):
    """Factory function cho DummyVecEnv."""
    from src.env.btc_trading_env import BTCTradingEnv

    def _make():
        return BTCTradingEnv(features, raw_df, **env_kwargs)

    return _make


def train_ppo(
    features_train: np.ndarray,
    raw_train: pd.DataFrame,
    features_val: np.ndarray,
    raw_val: pd.DataFrame,
    output_dir: str = "models",
    timesteps: int = 2_000_000,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 256,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
    seed: int = 42,
    device: str = "auto",
    verbose: int = 1,
):
    """
    Train PPO agent.

    Key hyperparams so với XAUUSD bot:
    - batch_size 256 (lớn hơn) vì obs space lớn hơn nhiều
    - ent_coef 0.01 khuyến khích explore nhiều SL buckets
    - policy "MlpPolicy" với net_arch [512, 256, 256] deeper hơn
    """
    os.makedirs(output_dir, exist_ok=True)

    logger.info("🚀 Setting up training environment...")
    env = DummyVecEnv([make_env(features_train, raw_train, random_start=True)])
    env = VecNormalize(env, norm_obs=False, norm_reward=True, clip_reward=10.0)

    eval_env = DummyVecEnv([make_env(features_val, raw_val, random_start=False)])
    eval_env = VecNormalize(eval_env, norm_obs=False, norm_reward=False, training=False)

    # Callbacks
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000,
        save_path=output_dir,
        name_prefix="btc_ppo",
    )

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=output_dir,
        log_path=output_dir,
        eval_freq=100_000,
        n_eval_episodes=3,
        deterministic=True,
        verbose=0,
    )

    progress_cb = ProgressCallback(log_interval=50_000)

    # PPO config
    policy_kwargs = dict(
        net_arch=[512, 256, 256],  # Deeper vì obs space lớn (64 × 116 + 5)
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=policy_kwargs,
        seed=seed,
        device=device,
        verbose=verbose,
    )

    logger.info(f"📊 Training config:")
    logger.info(f"   Timesteps:    {timesteps:,}")
    logger.info(f"   Policy arch:  {policy_kwargs['net_arch']}")
    logger.info(f"   Batch size:   {batch_size}")
    logger.info(f"   Obs space:    {env.observation_space.shape}")
    logger.info(f"   Action space: {env.action_space.n} actions")
    logger.info(f"   Device:       {device}")

    model.learn(
        total_timesteps=timesteps,
        callback=[checkpoint_cb, eval_cb, progress_cb],
        progress_bar=True,
    )

    # Save final model
    final_path = os.path.join(output_dir, "btc_ppo_final.zip")
    vec_norm_path = os.path.join(output_dir, "vec_normalize.pkl")
    model.save(final_path)
    env.save(vec_norm_path)

    logger.info(f"\n✅ Training complete!")
    logger.info(f"   Model saved: {final_path}")
    logger.info(f"   VecNorm: {vec_norm_path}")

    return model


def load_model(model_path: str, env_path: str = None):
    """Load trained model."""
    from src.env.btc_trading_env import BTCTradingEnv
    model = PPO.load(model_path)
    logger.info(f"✅ Loaded model: {model_path}")
    return model
