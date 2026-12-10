"""实验标签：把内部配置名映射为图表中的中文可读名称。"""

REWARD_LABELS = {
    "R1_click": "R1 纯点击",
    "R2_click_sat": "R2 点击+满意度",
    "R3_balanced": "R3 综合塑形",
    "R4_diversity_heavy": "R4 过度多样性",
}

EXPLORE_LABELS = {
    "eps_linear": "ε 线性衰减 1.0→0.05",
    "eps_fast_decay": "ε 快速衰减 1.0→0.02",
    "eps_fixed_0.10": "固定 ε=0.10",
    "eps_fixed_0.30": "固定 ε=0.30",
    "boltzmann": "玻尔兹曼探索",
}

ENTROPY_LABELS = {
    "entropy_0.00": "β=0.00 无熵正则",
    "entropy_0.01": "β=0.01",
    "entropy_0.05": "β=0.05",
    "entropy_0.10": "β=0.10",
}
