# 作业六：基于深度强化学习的智能推荐与决策优化

文旅推荐智能体的强化学习实现：自定义文旅推荐模拟环境（Gymnasium 接口），
从零实现 **DQN** 与 **PPO** 两种深度强化学习算法，设计并对比多种奖励函数与
探索策略，并与随机推荐、热度推荐、基于内容推荐、协同过滤四种基线做统一评测。

## 1. 环境与依赖

```bash
pip install -r requirements.txt
# Python >= 3.9，依赖仅 numpy / matplotlib / gymnasium
```

> 神经网络部分（前向、反向、Adam）用纯 NumPy 实现，无需 PyTorch，
> 便于在任何服务器上一键复现；环境接口完全兼容 `gymnasium.Env`。

## 2. 目录结构

```
.
├── src/
│   ├── config.py       # 全局配置与超参数
│   ├── data.py         # 文旅数据生成 + 隐藏用户响应模型
│   ├── env.py          # 自定义推荐环境（MDP / Gymnasium 接口）
│   ├── reward.py       # 奖励函数设计与 4 种变体
│   ├── nets.py         # NumPy MLP + Adam + 梯度裁剪（含梯度校验）
│   ├── dqn.py          # DQN：经验回放 / 目标网络 / ε-greedy / 玻尔兹曼
│   ├── ppo.py          # PPO：Actor-Critic / GAE / 裁剪目标 / 熵正则
│   ├── baselines.py    # 随机 / 热度 / 内容 / 协同过滤基线
│   ├── evaluate.py     # 统一评测
│   ├── labels.py       # 图表中文标签
│   └── plots.py        # 中文图表
├── experiments/
│   ├── run_all.py          # 一键运行全部实验
│   ├── replot.py           # 从已保存结果重绘全部图表
│   ├── gen_md_tables.py    # 导出报告用 Markdown 表格
│   ├── make_state_fig.py   # 单独生成会话状态演化图
│   └── _diag.py            # 训练趋势诊断脚本
├── tests/
│   └── run_checks.py   # 梯度校验 / 接口检查 / 短训练自检
├── tools/
│   └── md2html.py      # 把 Markdown 报告转成带公式的 HTML
├── results/
│   ├── figures/        # 训练曲线、对比图、案例图
│   ├── tables/         # CSV 表格与 Markdown 表
│   └── logs/           # JSON 训练记录与汇总
└── docs/
    ├── 奖励函数设计文档.md
    └── 分析报告.md
```

## 3. 快速开始

```bash
python main.py  
```
```uv
uv run main.py
```

## 4. 环境（MDP）概要

| 要素 | 说明 |
| --- | --- |
| 状态 | 53 维：用户偏好(6)、价格敏感度、新奇偏好、季节 one-hot(4)、剩余预算、会话进度、类目疲劳(6)、历史平均满意度、连续未点击数、上一步是否点击、上一个推荐类目 one-hot(6)、已曝光物品掩码(24) |
| 动作 | 24 个文旅产品（Discrete(24)），每步推荐 1 个 |
| 转移 | 隐藏响应模型给出点击与满意度；疲劳累积、预算消耗、连续未点击导致流失 |
| 奖励 | 主方案 R3：点击 + 满意度 + 偏好匹配 + 季节性 + 多样性 − 重复 − 价格 − 疲劳 |
| 终止 | 达到 30 步 / 连续 5 次未点击 / 预算耗尽 |

## 5. 实验内容

1. **主实验**：DQN 与 PPO 在相同环境训练，多种子取均值 ± 标准差。
2. **奖励消融**：4 种奖励函数（R1 纯点击 / R2 点击+满意度 / R3 综合 / R4 过度多样性）。
3. **探索策略**：DQN 的 ε-greedy 线性衰减、快速衰减、固定 ε=0.1 / 0.3、玻尔兹曼探索；PPO 的熵正则系数 0 / 0.01 / 0.05 / 0.10。
4. **折扣因子**：γ ∈ {0.5, 0.9, 0.95, 0.99}。
5. **基线对比**：随机、热度、内容、协同过滤，统一评测。
6. **推荐案例**：单会话逐步推荐记录、状态演化。

## 6. 主要结果文件

- `results/figures/`：`fig0_reward_design.png`、`fig1_learning_return.png`、
  `fig2_learning_ctr.png`、`fig3_baseline_compare.png`、`fig4_reward_ablation_*.png`、
  `fig5_explore_dqn.png`、`fig6_explore_ppo.png`、`fig7_gamma.png`、`fig8_case_*.png`
- `results/tables/`：`main_comparison.csv`、`reward_ablation.csv`、
  `explore_dqn.csv`、`explore_ppo.csv`、`gamma_dqn.csv`
- `results/logs/`：`main_histories.json`、`cases.json`、`summary.json`
