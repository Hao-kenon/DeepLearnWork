"""全局配置：环境、网络与训练超参数。

所有实验共用同一份配置，保证 DQN / PPO / 基线在相同环境下比较。
"""
from dataclasses import dataclass, field


@dataclass
class Config:
    # ---------- 随机性与数据 ----------
    seed: int = 42
    n_users: int = 200
    n_items: int = 24
    n_categories: int = 6
    n_seasons: int = 4
    observe_ratio: float = 0.40          # 协同过滤评分矩阵的可观测比例

    # ---------- 会话（MDP） ----------
    episode_len: int = 30
    gamma: float = 0.95
    max_nonclick_streak: int = 5         # 连续未点击导致用户流失
    initial_budget: float = 1.0

    # ---------- 状态维度 ----------
    # pref(6) + price_sens(1) + novelty(1) + season_onehot(4) + budget(1)
    # + step_ratio(1) + fatigue(6) + avg_sat(1) + nonclick_streak(1)
    # + last_click(1) + last_cat_onehot(6) = 29
    state_dim: int = 53
    item_feature_dim: int = 14
    user_profile_dim: int = 9

    # ---------- 网络 ----------
    hidden: tuple = (64, 64)

    # ---------- DQN ----------
    dqn_lr: float = 5e-4
    dqn_batch: int = 128
    dqn_buffer: int = 30000
    dqn_warmup: int = 500                # 开始学习前收集的环境步数
    dqn_train_freq: int = 2
    dqn_target_sync: int = 200
    dqn_grad_clip: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05                # 与 dqn.EXPLORE_CONFIGS["eps_linear"] 保持一致
    eps_decay_frac: float = 0.6         # 在前 60% 训练回合内线性衰减

    # ---------- PPO ----------
    ppo_lr_actor: float = 5e-4
    ppo_lr_critic: float = 1e-3
    ppo_episodes_per_update: int = 16
    ppo_epochs: int = 10
    ppo_minibatch: int = 64
    ppo_clip: float = 0.2
    ppo_entropy: float = 0.05
    ppo_gae_lambda: float = 0.95
    ppo_value_coef: float = 0.5
    ppo_grad_clip: float = 0.5

    # ---------- 训练与评估 ----------
    train_episodes: int = 3000
    eval_every: int = 250
    eval_episodes: int = 16
    seeds: tuple = (42, 7, 2024)

    # ---------- 输出 ----------
    results_dir: str = "results"

    def __post_init__(self):
        assert self.n_items % self.n_categories == 0


CFG = Config()
