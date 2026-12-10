"""非强化学习基线：随机推荐、基于内容推荐、协同过滤、热度推荐。

四种基线均只在"可观测信息"范围内决策（用户画像、产品目录、
历史交互矩阵），与 DRL 智能体面对相同的推荐动作空间。
"""
import numpy as np

from .config import CFG


def _available(env):
    n = env.cfg.n_items
    cand = [i for i in range(n) if i not in env.seen_items]
    return cand if cand else list(range(n))


class RandomAgent:
    name = "随机推荐"

    def __init__(self, cfg=CFG, seed=0):
        self.rng = np.random.default_rng(seed + 3000)
        self.cfg = cfg

    def act(self, obs=None, env=None):
        return int(self.rng.integers(0, self.cfg.n_items))


class ContentBasedAgent:
    """基于内容的推荐：用户画像与产品内容特征的加权打分，贪心选择。"""
    name = "基于内容推荐"

    def __init__(self, cfg=CFG, dataset=None, seed=0):
        self.cfg = cfg
        self.items = dataset["items"]
        self.rng = np.random.default_rng(seed + 4000)

    def act(self, obs=None, env=None):
        u = env.users[env.current_user_id]
        season = env.current_season
        scores = []
        for i, it in enumerate(self.items):
            s = (2.2 * u["pref"][it["cat"]]
                 + 0.9 * it["season_aff"][season]
                 + 0.8 * it["quality"] * (0.4 + u["quality_weight"])
                 - 1.2 * u["price_sens"] * it["price"]
                 + 0.3 * (1.0 - it["crowd"])
                 - 0.25 * it["distance"])
            scores.append(s)
        scores = np.array(scores) + self.rng.normal(0, 0.02, size=len(scores))
        cand = _available(env)
        return int(cand[int(np.argmax(scores[cand]))])


class CollaborativeFilteringAgent:
    """Item-based KNN 协同过滤（均值中心化 + 余弦相似度）。"""
    name = "协同过滤"

    def __init__(self, cfg=CFG, dataset=None, seed=0):
        self.cfg = cfg
        R = dataset["ratings"]
        self.R = R
        obs_mask = R > 0
        self.item_mean = np.array([
            R[obs_mask[:, j], j].mean() if obs_mask[:, j].any() else 3.0
            for j in range(R.shape[1])
        ])
        centered = np.where(obs_mask, R - self.item_mean[None, :], 0.0)
        norm = np.linalg.norm(centered, axis=0)
        norm[norm == 0] = 1.0
        sim = (centered.T @ centered) / (norm[:, None] * norm[None, :])
        np.fill_diagonal(sim, 0.0)
        self.sim = sim
        self.centered = centered
        self.obs_mask = obs_mask
        self.users = dataset["users"]
        self.item_cat = np.array([it["cat"] for it in dataset["items"]])

    def _predict(self, u):
        num = self.centered[u] @ self.sim
        den = np.abs(self.sim).sum(axis=0)
        den[den == 0] = 1.0
        return self.item_mean + num / den

    def act(self, obs=None, env=None):
        u = env.current_user_id
        score = self._predict(u)
        cand = _available(env)
        # 冷启动兜底：若该用户偏好某类目，则对同类目加一点先验
        pref = self.users[u]["pref"]
        score = score + 0.3 * pref[self.item_cat]
        return int(cand[int(np.argmax(score[cand]))])


class PopularityAgent:
    """热度推荐：按产品口碑与拥挤度的静态热度排序。"""
    name = "热度推荐"

    def __init__(self, cfg=CFG, dataset=None, seed=0):
        self.cfg = cfg
        self.items = dataset["items"]
        self.score = np.array([
            it["quality"] * 1.0 + 0.4 * (1.0 - it["price"]) + 0.2 * (1.0 - it["crowd"])
            for it in self.items
        ])

    def act(self, obs=None, env=None):
        cand = _available(env)
        return int(cand[int(np.argmax(self.score[cand]))])


def build_baselines(cfg=CFG, dataset=None):
    return [
        RandomAgent(cfg, seed=cfg.seed),
        PopularityAgent(cfg, dataset=dataset),
        ContentBasedAgent(cfg, dataset=dataset),
        CollaborativeFilteringAgent(cfg, dataset=dataset),
    ]
