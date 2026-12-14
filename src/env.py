"""基于 Gymnasium 接口的文旅推荐模拟环境（自定义 MDP）。
1
MDP 定义
--------
状态 s_t : 29 维连续向量（用户画像 / 上下文 / 会话内历史统计）
动作 a_t : Discrete(N_ITEMS)，每步推荐 1 个旅游产品
转移 P   : 由隐藏的用户响应模型给出点击与满意度，并更新疲劳、预算、
           满意度均值；连续未点击 / 预算耗尽 / 达到会话上限则终止
奖励 r_t : 由 reward.py 的 RewardSpec 给出（可切换变体）
折扣 γ   : 默认 0.95

环境完全兼容 gymnasium.Env 的 reset/step 五元组 API；
若运行环境未安装 gymnasium，则自动使用内置的最小等价实现。
"""
import numpy as np

try:  # 优先使用真正的 Gymnasium
    import gymnasium as gym
    from gymnasium.spaces import Box, Discrete
    _HAS_GYMNASIUM = True
except ImportError:  # pragma: no cover - 无依赖时回退
    class Box:
        def __init__(self, low, high, shape, dtype=np.float32):
            self.low, self.high, self.shape, self.dtype = low, high, shape, dtype

        def sample(self):
            return np.random.uniform(self.low, self.high, self.shape).astype(self.dtype)

    class Discrete:
        def __init__(self, n):
            self.n = n

        def sample(self):
            return np.random.randint(self.n)

    class _Env:
        pass

    class _Spaces:
        Box = Box
        Discrete = Discrete

    class _Gym:
        Env = _Env
        spaces = _Spaces

    gym = _Gym()
    _HAS_GYMNASIUM = False

from .config import CFG
from .data import (click_probability, sample_satisfaction, true_utility,
                   onehot, build_dataset, FATIGUE_SCALE)
from .reward import REWARD_SPECS, DEFAULT_REWARD, compute_reward


class TravelRecEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=CFG, dataset=None, reward_name=DEFAULT_REWARD,
                 gamma=None, seed=None):
        super().__init__()
        self.cfg = cfg
        self.dataset = dataset if dataset is not None else build_dataset(cfg)
        self.items = self.dataset["items"]
        self.users = self.dataset["users"]
        self.reward_name = reward_name
        self.spec_reward = REWARD_SPECS[reward_name]
        self.gamma = cfg.gamma if gamma is None else gamma
        self.observation_space = Box(low=0.0, high=1.0, shape=(cfg.state_dim,),
                                     dtype=np.float32)
        self.action_space = Discrete(cfg.n_items)
        self.rng = np.random.default_rng(cfg.seed if seed is None else seed)

        self.t = 0
        self.current_user_id = 0
        self.current_season = 0
        self.fatigue = np.zeros(cfg.n_categories)
        self.budget = cfg.initial_budget
        self.avg_sat = 0.0
        self.n_sat = 0
        self.nonclick_streak = 0
        self.last_click = 0.0
        self.last_cat = -1
        self.seen_items = set()
        self.seen_cats = set()
        self.exposure = np.zeros(cfg.n_items)
        self.ep_cum_reward = 0.0
        self.ep_cum_utility = 0.0

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        uid = int(options.get("user_id", self.rng.integers(0, self.cfg.n_users)))
        season = int(options.get("season", self.rng.integers(0, self.cfg.n_seasons)))
        self.current_user_id = uid
        self.current_season = season
        self.t = 0
        self.fatigue = np.zeros(self.cfg.n_categories)
        self.budget = self.cfg.initial_budget
        self.avg_sat = 0.0
        self.n_sat = 0
        self.nonclick_streak = 0
        self.last_click = 0.0
        self.last_cat = -1
        self.seen_items = set()
        self.seen_cats = set()
        self.exposure = np.zeros(self.cfg.n_items)
        self.ep_cum_reward = 0.0
        self.ep_cum_utility = 0.0
        return self._get_obs().astype(np.float32), {"user_id": uid, "season": season}

    # ------------------------------------------------------------------
    def _get_obs(self):
        c = self.cfg
        u = self.users[self.current_user_id]
        fatigue_norm = np.clip(self.fatigue / FATIGUE_SCALE, 0.0, 1.0)
        last_cat_oh = (onehot(self.last_cat, c.n_categories)
                       if self.last_cat >= 0 else np.zeros(c.n_categories))
        obs = np.concatenate([
            u["pref"],
            [u["price_sens"]],
            [u["novelty"]],
            onehot(self.current_season, c.n_seasons),
            [np.clip(self.budget / c.initial_budget, 0.0, 1.0)],
            [self.t / c.episode_len],
            fatigue_norm,
            [self.avg_sat],
            [min(self.nonclick_streak / 5.0, 1.0)],
            [self.last_click],
            last_cat_oh,
            self.exposure,
        ]).astype(np.float64)
        assert obs.shape[0] == c.state_dim, obs.shape
        return obs

    # ------------------------------------------------------------------
    def step(self, action):
        c = self.cfg
        a = int(action)
        item = self.items[a]
        cat = item["cat"]
        u = self.users[self.current_user_id]

        p_click = click_probability(u, item, self.fatigue[cat],
                                    self.current_season, c)
        click = 1.0 if self.rng.random() < p_click else 0.0
        sat = (sample_satisfaction(u, item, self.current_season,
                                   self.fatigue[cat], self.rng)
               if click > 0 else 0.0)
        repeat = 1.0 if a in self.seen_items else 0.0
        novel_cat = 1.0 if cat not in self.seen_cats else 0.0
        fatigue_prev = float(np.clip(self.fatigue[cat] / FATIGUE_SCALE, 0.0, 1.0))
        match = float(u["pref"][cat])
        seasonal = float(item["season_aff"][self.current_season])

        ctx = dict(click=click, sat=sat, match=match, seasonal=seasonal,
                   novel_cat=novel_cat, repeat=repeat, price=item["price"],
                   fatigue_prev=fatigue_prev)
        reward = compute_reward(self.spec_reward, ctx)
        utility = true_utility(u, item, click, sat, self.current_season, repeat,
                               fatigue_prev)

        # ---- 状态转移 ----
        self.fatigue[cat] += 1.0
        self.budget = max(0.0, self.budget - 0.15 * item["price"])
        if click > 0:
            self.n_sat += 1
            self.avg_sat += (sat - self.avg_sat) / self.n_sat
        self.nonclick_streak = 0 if click > 0 else self.nonclick_streak + 1
        self.last_click = click
        self.last_cat = cat
        self.seen_items.add(a)
        self.seen_cats.add(cat)
        self.exposure[a] = 1.0
        self.t += 1
        self.ep_cum_reward += reward
        self.ep_cum_utility += utility

        terminated = bool(
            self.t >= c.episode_len
            or self.nonclick_streak >= c.max_nonclick_streak
            or self.budget <= 1e-6
        )
        info = dict(
            user_id=self.current_user_id, season=self.current_season,
            item_id=a, item_name=item["name"], category=item["category"],
            cat=cat, click=click, sat=sat, p_click=p_click, match=match,
            seasonal=seasonal, repeat=repeat, novel_cat=novel_cat,
            price=item["price"], utility=utility, reward=reward,
            fatigue_prev=fatigue_prev, t=self.t,
        )
        return self._get_obs().astype(np.float32), reward, terminated, False, info

    # ------------------------------------------------------------------
    def render(self):
        u = self.users[self.current_user_id]
        return (f"user={self.current_user_id}, season={self.current_season}, "
                f"t={self.t}, main_cat={u['main_cat']}, "
                f"budget={self.budget:.2f}, avg_sat={self.avg_sat:.2f}")


def make_eval_sequence(cfg=CFG, n=24, seed=12345):
    """固定的评测会话序列，保证所有方法面对完全相同的用户与季节。"""
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(0, cfg.n_users)), int(rng.integers(0, cfg.n_seasons)))
            for _ in range(n)]
