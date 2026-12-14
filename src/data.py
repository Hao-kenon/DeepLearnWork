"""文旅推荐模拟数据：用户画像、旅游产品目录、隐藏的用户响应模型、历史交互矩阵。

数据完全由可复现的随机过程生成（题目"旅游用户行为模拟数据"方案），
避免依赖外部数据集下载，便于在服务器 / 本机任一环境复现。

设计要点
--------
* 产品目录：24 个文旅产品，6 大品类各 4 个，具备价格、距离、口碑、
  季节适配度、拥挤度等属性；同时给出 14 维"越大越好"的内容特征向量。
* 用户画像：稀疏的品类偏好（Dirichlet）、价格敏感度、新奇偏好、
  耐心、口碑权重。该画像对智能体可见，隐藏参数（耐心）仅用于环境动力学。
* 隐藏响应模型：点击概率 / 满意度 / 真实效用由画像与上下文决定，
  智能体与基线都不能直接读取，只能通过交互观测。
* 评分矩阵：由隐藏响应模型生成并稀疏化，供协同过滤基线训练。
"""
import numpy as np

CATEGORY_NAMES = ["自然风光", "历史文化", "主题乐园", "休闲度假", "美食体验", "户外探险"]
SEASON_NAMES = ["春", "夏", "秋", "冬"]
FATIGUE_SCALE = 3.0  # 同一类目曝光 3 次即达到最大疲劳,即惩罚系数

ITEM_NAMES = [
    "黄山云海观日两日游", "九寨沟深度摄影游", "张家界玻璃栈道", "青海湖环线自驾",
    "西安兵马俑研学", "故宫深度文化导览", "敦煌莫高窟专线", "平遥古城民宿体验",
    "迪士尼乐园一日通票", "环球影城夜场票", "方特欢乐世界亲子游", "长隆海洋王国",
    "三亚海棠湾度假", "洱海民宿慢游", "莫干山温泉疗养", "千岛湖游艇度假",
    "成都美食寻味之旅", "顺德美食探店", "长沙夜市打卡", "潮汕牛肉火锅专线",
    "川西高原徒步穿越", "腾格里沙漠露营观星", "东南亚潜水考证", "崇礼滑雪冬令营",
]


def onehot(idx: int, size: int) -> np.ndarray:
    v = np.zeros(size, dtype=np.float64)
    v[idx] = 1.0
    return v


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def build_dataset(cfg, seed=None):
    """返回包含 items / users / item_features / user_profiles / ratings 的字典。"""
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    per_cat = cfg.n_items // cfg.n_categories

    items = []
    for i, name in enumerate(ITEM_NAMES[: cfg.n_items]):
        cat = i // per_cat
        price = float(rng.uniform(0.10, 0.95))
        distance = float(rng.uniform(0.05, 0.95))
        quality = float(rng.beta(5.0, 2.0))
        fav_season = int(rng.integers(0, cfg.n_seasons))
        season_aff = rng.uniform(0.10, 0.45, size=cfg.n_seasons)
        season_aff[fav_season] = float(rng.uniform(0.80, 1.0))
        crowd = float(rng.uniform(0.05, 0.95))
        vec = np.concatenate([
            onehot(cat, cfg.n_categories),
            [1.0 - price], [1.0 - distance], [quality],
            season_aff, [1.0 - crowd],
        ]).astype(np.float64)
        items.append(dict(
            id=i, name=name, cat=cat, category=CATEGORY_NAMES[cat],
            price=price, distance=distance, quality=quality,
            season_aff=season_aff, fav_season=fav_season, crowd=crowd, vec=vec,
        ))
    item_features = np.stack([it["vec"] for it in items])

    users = []
    for u in range(cfg.n_users):
        pref = rng.dirichlet(np.full(cfg.n_categories, 0.35))
        # 随机挑选一个主兴趣类，制造更明显的偏好差异
        main_cat = int(rng.integers(0, cfg.n_categories))
        pref = 0.75 * pref + 0.25 * onehot(main_cat, cfg.n_categories)
        pref = pref / pref.sum()
        price_sens = float(rng.uniform(0.20, 1.00))
        novelty = float(rng.uniform(0.00, 1.00))
        patience = float(rng.uniform(0.40, 0.90))
        quality_weight = float(rng.uniform(0.30, 1.00))
        profile = np.concatenate([
            pref, [1.0 - price_sens], [novelty], [quality_weight],
        ]).astype(np.float64)
        users.append(dict(
            id=u, pref=pref, main_cat=main_cat, price_sens=price_sens,
            novelty=novelty, patience=patience, quality_weight=quality_weight,
            profile=profile,
        ))
    user_profiles = np.stack([u["profile"] for u in users])

    # 历史交互评分矩阵（协同过滤用），由隐藏响应模型生成并按 observe_ratio 稀疏化
    ratings = np.zeros((cfg.n_users, cfg.n_items), dtype=np.float64)
    observed = rng.random((cfg.n_users, cfg.n_items)) < cfg.observe_ratio
    for u in range(cfg.n_users):
        for i in range(cfg.n_items):
            if not observed[u, i]:
                continue
            season = u % cfg.n_seasons
            p = click_probability(users[u], items[i], 0.0, season, cfg)
            s = expected_satisfaction(users[u], items[i], season, 0.0)
            val = 5.0 * (0.45 * p + 0.35 * s + 0.20 * users[u]["pref"][items[i]["cat"]])
            ratings[u, i] = float(np.clip(val + rng.normal(0.0, 0.25), 1.0, 5.0))

    return dict(
        items=items, users=users, item_features=item_features,
        user_profiles=user_profiles, ratings=ratings, observed=observed,
    )


# ---------------------------------------------------------------------------
# 隐藏的用户响应模型
# ---------------------------------------------------------------------------
def click_probability(user, item, fatigue_cat, season, cfg):
    """给定状态下用户对某产品的真实点击概率（智能体不可见）。"""
    match = user["pref"][item["cat"]]
    afford = 1.0 - user["price_sens"] * item["price"]
    seasonal = item["season_aff"][season]
    novelty = user["novelty"] * (1.0 - min(fatigue_cat / FATIGUE_SCALE, 1.0))
    quality = user["quality_weight"] * item["quality"]
    fatigue = min(fatigue_cat / FATIGUE_SCALE, 1.0)
    logit = (
        -3.30
        + 3.00 * match
        + 1.30 * afford
        + 0.90 * quality
        + 0.80 * seasonal
        + 0.50 * novelty
        - 1.80 * fatigue
        - 0.30 * item["crowd"]
    )
    return float(sigmoid(logit))


def expected_satisfaction(user, item, season, fatigue_cat):
    """点击后的期望满意度（无噪声版本，用于生成评分矩阵）。"""
    match = user["pref"][item["cat"]]
    afford = 1.0 - user["price_sens"] * item["price"]
    seasonal = item["season_aff"][season]
    fatigue = min(fatigue_cat / FATIGUE_SCALE, 1.0)
    val = (0.45 * match + 0.25 * item["quality"] + 0.18 * seasonal
           + 0.12 * afford - 0.25 * fatigue)
    return float(np.clip(val, 0.02, 1.0))


def sample_satisfaction(user, item, season, fatigue_cat, rng):
    val = expected_satisfaction(user, item, season, fatigue_cat) + rng.normal(0.0, 0.04)
    return float(np.clip(val, 0.02, 1.0))


def true_utility(user, item, click, sat, season, repeat, fatigue_prev=0.0):
    """评估用的"真实业务效用"，与训练奖励刻意不同，用于检测奖励误导。

    相比训练奖励，真实效用额外惩罚会话内的类目疲劳，强调长期体验，
    因此短视的贪心基线会在此指标上吃亏。
    """
    match = user["pref"][item["cat"]]
    return float(click * (1.00 * sat + 0.60 * match)
                 - 0.05 * item["price"] - 0.10 * repeat
                 - 0.10 * fatigue_prev)
