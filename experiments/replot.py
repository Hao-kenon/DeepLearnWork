"""从已保存的结果重新生成全部图表（无需重新训练）。

用法：python experiments/replot.py
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Config
from src.data import build_dataset
from src.env import TravelRecEnv, make_eval_sequence
from src.baselines import build_baselines
from src.evaluate import evaluate_agent
from src.labels import EXPLORE_LABELS, ENTROPY_LABELS, REWARD_LABELS
from src import plots

FIG = os.path.join(ROOT, "results", "figures")
LOG = os.path.join(ROOT, "results", "logs")
TAB = os.path.join(ROOT, "results", "tables")


def load_json(name):
    with open(os.path.join(LOG, name), "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(name):
    with open(os.path.join(TAB, name), "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    H = load_json("all_histories.json")

    # --- 主实验曲线 ---
    plots.plot_learning_curves(H["main"], os.path.join(FIG, "fig1_learning_return.png"),
                               metric="ret", title="DQN 与 PPO 的训练收敛曲线（累计奖励）",
                               ylabel="评测累计奖励（R3）")
    plots.plot_learning_curves(H["main"], os.path.join(FIG, "fig2_learning_ctr.png"),
                               metric="ctr", title="DQN 与 PPO 的点击率收敛曲线",
                               ylabel="评测点击率 CTR")
    plots.plot_learning_curves(H["main"], os.path.join(FIG, "fig2b_learning_utility.png"),
                               metric="utility", title="DQN 与 PPO 的真实效用曲线",
                               ylabel="评测真实效用")

    # --- 基线对比 ---
    rows = load_csv("main_comparison.csv")
    methods = [r["method"] for r in rows]
    f = lambda key: [float(r[key]) for r in rows]
    plots.plot_grouped_bars(
        methods, {"累计奖励（R3）": f("ret"), "真实效用": f("utility")},
        os.path.join(FIG, "fig3_baseline_compare.png"),
        title="各推荐策略的收益对比（统一评测）", ylabel="数值", figsize=(9.4, 4.2))
    plots.plot_grouped_bars(
        methods, {"CTR": f("ctr"), "平均满意度": f("sat")},
        os.path.join(FIG, "fig3c_click_quality.png"),
        title="各推荐策略的点击率与满意度", ylabel="比率", figsize=(9.4, 4.2))
    plots.plot_grouped_bars(
        methods, {"平均满意度": f("sat"), "类目多样性": f("diversity"),
                  "重复率": f("repeat_rate")},
        os.path.join(FIG, "fig3b_quality_compare.png"),
        title="推荐质量维度对比（满意度 / 多样性 / 重复率）", ylabel="指标值",
        figsize=(9.6, 4.4))

    # --- 奖励消融 ---
    rr = load_csv("reward_ablation.csv")
    order = list(REWARD_LABELS.keys())

    def series(algo, key):
        out = []
        for rname in order:
            v = [float(r[key]) for r in rr if r["reward"] == rname and r["algo"] == algo]
            out.append(v[0] if v else 0.0)
        return out
    cats = [REWARD_LABELS[r] for r in order]
    plots.plot_grouped_bars(cats, {f"CTR·{a}": series(a, "ctr") for a in ("DQN", "PPO")},
                            os.path.join(FIG, "fig4_reward_ablation_ctr.png"),
                            title="奖励函数设计对点击率的影响", ylabel="CTR",
                            figsize=(9.0, 4.2))
    plots.plot_grouped_bars(cats, {f"效用·{a}": series(a, "utility") for a in ("DQN", "PPO")},
                            os.path.join(FIG, "fig4b_reward_ablation_utility.png"),
                            title="奖励函数设计对真实效用的影响", ylabel="真实效用",
                            figsize=(9.0, 4.2))
    plots.plot_grouped_bars(cats, {f"多样性·{a}": series(a, "diversity") for a in ("DQN", "PPO")},
                            os.path.join(FIG, "fig4c_reward_ablation_div.png"),
                            title="奖励函数设计对推荐多样性的影响", ylabel="类目多样性",
                            figsize=(9.0, 4.2))

    # --- 探索策略 ---
    plots.plot_learning_curves(
        {EXPLORE_LABELS.get(k, k): v for k, v in H["explore_dqn"].items()},
        os.path.join(FIG, "fig5_explore_dqn.png"), metric="ret",
        title="DQN 探索策略对比（ε-greedy / 玻尔兹曼）", ylabel="评测累计奖励（R3）")
    ex = load_csv("explore_dqn.csv")
    plots.plot_multi_metric_bars(
        [EXPLORE_LABELS.get(r["name"], r["name"]) for r in ex],
        {"最终性能": [float(r["final_ret"]) for r in ex],
         "收敛 Episode": [float(r["conv_episode"]) for r in ex]},
        os.path.join(FIG, "fig5b_explore_summary.png"),
        title="DQN 探索策略：最终性能与收敛速度")

    plots.plot_learning_curves(
        {ENTROPY_LABELS.get(k, k): v for k, v in H["explore_ppo"].items()},
        os.path.join(FIG, "fig6_explore_ppo.png"), metric="ret",
        title="PPO 熵正则系数对比（探索强度）", ylabel="评测累计奖励（R3）")

    # --- 折扣因子 ---
    plots.plot_learning_curves(H["gamma"], os.path.join(FIG, "fig7_gamma.png"),
                               metric="ret", title="折扣因子 γ 对 DQN 收敛的影响",
                               ylabel="评测累计奖励（R3）")

    # --- 案例（重新生成随机基线 trace 以对比） ---
    cfg = Config()
    ds = build_dataset(cfg)
    seq = make_eval_sequence(cfg, n=3, seed=54321)
    env = TravelRecEnv(cfg, ds, seed=999)
    for b in build_baselines(cfg, ds):
        if b.name == "随机推荐":
            _, tr = evaluate_agent(b, env, seq, "R3_balanced", seed=777, collect_trace=True)
            plots.plot_case_timeline(tr, os.path.join(FIG, "fig8b_case_random.png"),
                                     n_cases=2)

    cases = load_json("cases.json")
    plots.plot_case_timeline(cases, os.path.join(FIG, "fig8_case_dqn.png"), n_cases=2)

    # --- 设计图 ---
    plots.plot_reward_design(os.path.join(FIG, "fig0_reward_design.png"))
    print("replot 完成")


if __name__ == "__main__":
    main()
