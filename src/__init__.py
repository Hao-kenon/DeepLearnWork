"""包初始化：暴露主要组件，便于 `from src import ...` 使用。"""
from .config import Config, CFG
from .data import build_dataset, CATEGORY_NAMES, SEASON_NAMES, ITEM_NAMES
from .env import TravelRecEnv, make_eval_sequence
from .reward import REWARD_SPECS, DEFAULT_REWARD, compute_reward, reward_breakdown
from .dqn import DQNAgent, EXPLORE_CONFIGS, DEFAULT_EXPLORE
from .ppo import PPOAgent, ENTROPY_CONFIGS, DEFAULT_ENTROPY
from .baselines import build_baselines
from .evaluate import evaluate_agent, make_eval_fn

__all__ = [
    "Config", "CFG", "build_dataset", "CATEGORY_NAMES", "SEASON_NAMES",
    "ITEM_NAMES", "TravelRecEnv", "make_eval_sequence", "REWARD_SPECS",
    "DEFAULT_REWARD", "compute_reward", "reward_breakdown", "DQNAgent",
    "EXPLORE_CONFIGS", "DEFAULT_EXPLORE", "PPOAgent", "ENTROPY_CONFIGS",
    "DEFAULT_ENTROPY", "build_baselines", "evaluate_agent", "make_eval_fn",
]
