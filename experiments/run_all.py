"""一键运行全部实验：主实验、奖励消融、探索策略消融、折扣因子消融、
基线对比、推荐案例，并输出图表、CSV 表格与 JSON 结果。

用法：
    python experiments/run_all.py            # 完整实验
    python experiments/run_all.py --quick    # 快速冒烟测试
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.config import Config
from src.data import build_dataset
from src.env import TravelRecEnv, make_eval_sequence
from src.dqn import DQNAgent, EXPLORE_CONFIGS, DEFAULT_EXPLORE
from src.ppo import PPOAgent, ENTROPY_CONFIGS, DEFAULT_ENTROPY
from src.baselines import build_baselines
from src.evaluate import evaluate_agent, make_eval_fn
from src.reward import REWARD_SPECS
from src import plots

FIG_DIR = os.path.join(ROOT, "results", "figures")
TAB_DIR = os.path.join(ROOT, "results", "tables")
LOG_DIR = os.path.join(ROOT, "results", "logs")


# ----------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (np.isnan(v) or np.isinf(v)) else v
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=2)


def _write_csv(path, rows, header):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def _fmt(x, nd=4):
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def episodes_to_converge(values, frac=0.9):
    v = np.asarray(values, dtype=float)
    best = np.max(v)
    thr = frac * best if best > 0 else frac * np.max(np.abs(v))
    for i, x in enumerate(v):
        if x >= thr:
            return i + 1
    return len(v)


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=None)
    args = ap.parse_args()

    cfg = Config()
    quick = args.quick
    if quick:
        cfg.train_episodes = 60
        cfg.eval_every = 10
        cfg.eval_episodes = 8
        cfg.seeds = (42,)
        cfg.dqn_warmup = 60
    if args.episodes:
        cfg.train_episodes = args.episodes

    t0 = time.time()
    dataset = build_dataset(cfg)
    seq_train = make_eval_sequence(cfg, n=cfg.eval_episodes, seed=12345)
    seq_final = make_eval_sequence(cfg, n=32 if not quick else 10, seed=54321)

    def make_env(reward="R3_balanced", gamma=None, seed=None):
        return TravelRecEnv(cfg, dataset, reward_name=reward, gamma=gamma, seed=seed)

    def eval_fn_for(seed, reward="R3_balanced"):
        return make_eval_fn(lambda: make_env(reward, seed=seed + 5000),
                            seq_train, eval_reward=reward, seed=777)

    summary = {"config": dict(train_episodes=cfg.train_episodes,
                              seeds=list(cfg.seeds),
                              eval_episodes=len(seq_final))}

    # ==================================================================
    # 1) 主实验：DQN 与 PPO，多种子
    # ==================================================================
    print("[1/6] 主实验：训练 DQN 与 PPO ...")
    main_hist = {"DQN": [], "PPO": []}
    main_agents = {"DQN": [], "PPO": []}
    for seed in cfg.seeds:
        env = make_env(seed=seed)
        agent = DQNAgent(cfg, seed=seed)
        main_hist["DQN"].append(agent.train(env, eval_fn=eval_fn_for(seed)))
        main_agents["DQN"].append(agent)

        env = make_env(seed=seed)
        agent = PPOAgent(cfg, seed=seed)
        main_hist["PPO"].append(agent.train(env, eval_fn=eval_fn_for(seed)))
        main_agents["PPO"].append(agent)
        print(f"    seed={seed} 完成")

    _write_json(os.path.join(LOG_DIR, "main_histories.json"), main_hist)

    plots.plot_learning_curves(main_hist, os.path.join(FIG_DIR, "fig1_learning_return.png"),
                               metric="ret", title="DQN 与 PPO 的训练收敛曲线（累计奖励）",
                               ylabel="评测累计奖励（R3）")
    plots.plot_learning_curves(main_hist, os.path.join(FIG_DIR, "fig2_learning_ctr.png"),
                               metric="ctr", title="DQN 与 PPO 的点击率收敛曲线",
                               ylabel="评测点击率 CTR")
    plots.plot_learning_curves(main_hist, os.path.join(FIG_DIR, "fig2b_learning_utility.png"),
                               metric="utility", title="DQN 与 PPO 的真实效用曲线",
                               ylabel="评测真实效用")

    # ==================================================================
    # 2) 最终评估：主实验 + 基线
    # ==================================================================
    print("[2/6] 最终评估：DRL 智能体与基线 ...")
    eval_env = make_env(seed=999)
    rows = []
    final_metrics = {}
    for algo, agents in main_agents.items():
        ms = []
        for agent in agents:
            m, _ = evaluate_agent(agent, eval_env, seq_final, "R3_balanced", seed=777)
            ms.append(m)
        agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        std = {k: float(np.std([m[k] for m in ms])) for k in ms[0]}
        final_metrics[algo] = dict(mean=agg, std=std)
        rows.append(dict(method=algo, **agg))

    for b in build_baselines(cfg, dataset):
        m, _ = evaluate_agent(b, eval_env, seq_final, "R3_balanced", seed=777)
        final_metrics[b.name] = dict(mean=m, std={k: 0.0 for k in m})
        rows.append(dict(method=b.name, **m))

    header = ["method", "ret", "ctr", "sat", "utility", "diversity",
              "repeat_rate", "ep_len", "clicks_per_ep"]
    _write_csv(os.path.join(TAB_DIR, "main_comparison.csv"), rows, header)
    summary["final"] = {r["method"]: {k: r[k] for k in header[1:]} for r in rows}

    methods = [r["method"] for r in rows]
    plots.plot_grouped_bars(
        methods,
        {"累计奖励（R3）": [r["ret"] for r in rows],
         "真实效用": [r["utility"] for r in rows]},
        os.path.join(FIG_DIR, "fig3_baseline_compare.png"),
        title="各推荐策略的收益对比（统一评测）", ylabel="数值",
        figsize=(9.4, 4.2),
    )
    plots.plot_grouped_bars(
        methods,
        {"CTR": [r["ctr"] for r in rows],
         "平均满意度": [r["sat"] for r in rows]},
        os.path.join(FIG_DIR, "fig3c_click_quality.png"),
        title="各推荐策略的点击率与满意度", ylabel="比率",
        figsize=(9.4, 4.2),
    )
    plots.plot_grouped_bars(
        methods,
        {"平均满意度": [r["sat"] for r in rows],
         "类目多样性": [r["diversity"] for r in rows],
         "重复率": [r["repeat_rate"] for r in rows]},
        os.path.join(FIG_DIR, "fig3b_quality_compare.png"),
        title="推荐质量维度对比（满意度 / 多样性 / 重复率）", ylabel="指标值",
        figsize=(9.6, 4.4),
    )

    # ==================================================================
    # 3) 奖励设计消融
    # ==================================================================
    print("[3/6] 奖励设计消融 ...")
    reward_hist = {}
    reward_rows = []
    reward_agents = {}
    for rname in REWARD_SPECS:
        reward_hist[rname] = {"DQN": [], "PPO": []}
        for algo in ("DQN", "PPO"):
            ms = []
            for seed in cfg.seeds[:1]:
                env = make_env(reward=rname, seed=seed)
                if algo == "DQN":
                    agent = DQNAgent(cfg, seed=seed)
                else:
                    agent = PPOAgent(cfg, seed=seed)
                h = agent.train(env, eval_fn=eval_fn_for(seed, reward=rname))
                reward_hist[rname][algo].append(h)
                m, _ = evaluate_agent(agent, eval_env, seq_final, "R3_balanced", seed=777)
                ms.append(m)
                reward_agents[(rname, algo)] = agent
            agg = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
            reward_rows.append(dict(reward=rname, algo=algo, **agg))

    _write_csv(os.path.join(TAB_DIR, "reward_ablation.csv"), reward_rows,
               ["reward", "algo", "ret", "ctr", "sat", "utility",
                "diversity", "repeat_rate", "ep_len"])
    summary["reward_ablation"] = reward_rows

    plots.plot_grouped_bars(
        list(REWARD_SPECS.keys()),
        {f"CTR·{a}": [r["ctr"] for r in reward_rows if r["algo"] == a]
         for a in ("DQN", "PPO")},
        os.path.join(FIG_DIR, "fig4_reward_ablation_ctr.png"),
        title="奖励函数设计对点击率的影响", ylabel="CTR", figsize=(8.6, 4.2))
    plots.plot_grouped_bars(
        list(REWARD_SPECS.keys()),
        {f"效用·{a}": [r["utility"] for r in reward_rows if r["algo"] == a]
         for a in ("DQN", "PPO")},
        os.path.join(FIG_DIR, "fig4b_reward_ablation_utility.png"),
        title="奖励函数设计对真实效用的影响", ylabel="真实效用", figsize=(8.6, 4.2))
    plots.plot_grouped_bars(
        list(REWARD_SPECS.keys()),
        {f"多样性·{a}": [r["diversity"] for r in reward_rows if r["algo"] == a]
         for a in ("DQN", "PPO")},
        os.path.join(FIG_DIR, "fig4c_reward_ablation_div.png"),
        title="奖励函数设计对推荐多样性的影响", ylabel="类目多样性", figsize=(8.6, 4.2))

    # ==================================================================
    # 4) 探索策略消融
    # ==================================================================
    print("[4/6] 探索策略消融 ...")
    explore_hist = {}
    explore_rows = []
    for ename in EXPLORE_CONFIGS:
        runs = []
        for seed in cfg.seeds[:1]:
            env = make_env(seed=seed)
            agent = DQNAgent(cfg, seed=seed, explore=ename)
            runs.append(agent.train(env, eval_fn=eval_fn_for(seed)))
        explore_hist[ename] = runs
        vals = np.mean([[h["ret"] for h in run] for run in runs], axis=0)
        explore_rows.append(dict(name=ename,
                                 final_ret=float(vals[-1]),
                                 conv_episode=episodes_to_converge(vals) * cfg.eval_every))
    _write_csv(os.path.join(TAB_DIR, "explore_dqn.csv"), explore_rows,
               ["name", "final_ret", "conv_episode"])
    plots.plot_learning_curves(
        {f"ε-{k}": v for k, v in explore_hist.items()},
        os.path.join(FIG_DIR, "fig5_explore_dqn.png"),
        metric="ret", title="DQN 探索策略对比（ε-greedy / 玻尔兹曼）",
        ylabel="评测累计奖励（R3）")
    plots.plot_multi_metric_bars(
        [r["name"] for r in explore_rows],
        {"最终性能": [r["final_ret"] for r in explore_rows],
         "收敛 Episode": [r["conv_episode"] for r in explore_rows]},
        os.path.join(FIG_DIR, "fig5b_explore_summary.png"),
        title="DQN 探索策略：最终性能与收敛速度")

    ppo_explore_hist = {}
    ppo_explore_rows = []
    for ename, coef in ENTROPY_CONFIGS.items():
        runs = []
        for seed in cfg.seeds[:1]:
            env = make_env(seed=seed)
            agent = PPOAgent(cfg, seed=seed, entropy_coef=coef)
            runs.append(agent.train(env, eval_fn=eval_fn_for(seed)))
        ppo_explore_hist[ename] = runs
        vals = np.mean([[h["ret"] for h in run] for run in runs], axis=0)
        ppo_explore_rows.append(dict(name=ename, coef=coef,
                                     final_ret=float(vals[-1]),
                                     conv_episode=episodes_to_converge(vals) * cfg.eval_every))
    _write_csv(os.path.join(TAB_DIR, "explore_ppo.csv"), ppo_explore_rows,
               ["name", "coef", "final_ret", "conv_episode"])
    plots.plot_learning_curves(
        {f"β-{k}": v for k, v in ppo_explore_hist.items()},
        os.path.join(FIG_DIR, "fig6_explore_ppo.png"),
        metric="ret", title="PPO 熵正则系数对比（探索强度）",
        ylabel="评测累计奖励（R3）")

    # ==================================================================
    # 5) 折扣因子消融
    # ==================================================================
    print("[5/6] 折扣因子消融 ...")
    gamma_hist = {}
    gamma_rows = []
    for g in (0.50, 0.90, 0.95, 0.99):
        runs = []
        for seed in cfg.seeds[:1]:
            env = make_env(gamma=g, seed=seed)
            agent = DQNAgent(cfg, seed=seed, gamma=g)
            runs.append(agent.train(env, eval_fn=eval_fn_for(seed)))
        gamma_hist[f"γ={g}"] = runs
        vals = np.mean([[h["ret"] for h in run] for run in runs], axis=0)
        gamma_rows.append(dict(gamma=g, final_ret=float(vals[-1]),
                               conv_episode=episodes_to_converge(vals) * cfg.eval_every))
    _write_csv(os.path.join(TAB_DIR, "gamma_dqn.csv"), gamma_rows,
               ["gamma", "final_ret", "conv_episode"])
    plots.plot_learning_curves(gamma_hist, os.path.join(FIG_DIR, "fig7_gamma.png"),
                               metric="ret", title="折扣因子 γ 对 DQN 收敛的影响",
                               ylabel="评测累计奖励（R3）")

    # ==================================================================
    # 6) 推荐案例与设计图
    # ==================================================================
    print("[6/6] 生成推荐案例与设计图 ...")
    best_dqn = main_agents["DQN"][0]
    _, traces_dqn = evaluate_agent(best_dqn, eval_env, seq_final[:3], "R3_balanced",
                                   seed=777, collect_trace=True)
    plots.plot_case_timeline(traces_dqn, os.path.join(FIG_DIR, "fig8_case_dqn.png"),
                             n_cases=2)

    rand_traces = []
    for b in build_baselines(cfg, dataset):
        if b.name == "随机推荐":
            _, rand_traces = evaluate_agent(b, eval_env, seq_final[:3], "R3_balanced",
                                            seed=777, collect_trace=True)
    if rand_traces:
        plots.plot_case_timeline(rand_traces, os.path.join(FIG_DIR, "fig8b_case_random.png"),
                                 n_cases=2)

    plots.plot_reward_design(os.path.join(FIG_DIR, "fig0_reward_design.png"))

    # 状态演化示例
    evolution = []
    obs, _ = eval_env.reset(options=dict(user_id=seq_final[0][0],
                                         season=seq_final[0][1]))
    done = False
    while not done:
        a = best_dqn.act(obs, greedy=True)
        obs, r, term, trunc, info = eval_env.step(a)
        done = term or trunc
        evolution.append(info)
    plots.plot_state_evolution(evolution, os.path.join(FIG_DIR, "fig9_state_evolution.png"))

    _write_json(os.path.join(LOG_DIR, "all_histories.json"), {
        "main": main_hist, "reward": reward_hist,
        "explore_dqn": explore_hist, "explore_ppo": ppo_explore_hist,
        "gamma": gamma_hist,
    })
    _write_json(os.path.join(LOG_DIR, "cases.json"), traces_dqn)
    _write_json(os.path.join(LOG_DIR, "summary.json"), summary)
    print(f"完成，用时 {time.time() - t0:.1f}s，结果已写入 results/")

    # 终端摘要
    print("\n=== 最终评估（统一 R3 指标） ===")
    print(f"{'方法':<12}{'奖励':>8}{'CTR':>8}{'满意度':>8}{'效用':>8}{'多样性':>8}{'重复率':>8}")
    for r in rows:
        print(f"{r['method']:<12}{r['ret']:>8.3f}{r['ctr']:>8.3f}{r['sat']:>8.3f}"
              f"{r['utility']:>8.3f}{r['diversity']:>8.3f}{r['repeat_rate']:>8.3f}")



if __name__=="__main__":
    main()