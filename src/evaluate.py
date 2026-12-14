"""统一评估：在固定会话序列上比较任意智能体 / 基线。1"""
import numpy as np

from .dqn import DQNAgent
from .ppo import PPOAgent
from .reward import REWARD_SPECS


def _act(agent, obs, env, greedy=True):
    if isinstance(agent, DQNAgent):
        return agent.act(obs, greedy=greedy)
    if isinstance(agent, PPOAgent):
        return agent.act(obs, greedy=greedy)[0]
    return agent.act(obs, env)


def evaluate_agent(agent, env, sequence, eval_reward="R3_balanced",
                   seed=777, collect_trace=False):
    """返回 (metrics, traces)。

    评估奖励可独立于训练奖励（默认统一用 R3_balanced 作为"业务指标"），
    以便公平比较"用不同奖励训练出来的策略"。
    """
    orig_name, orig_spec = env.reward_name, env.spec_reward
    env.reward_name, env.spec_reward = eval_reward, REWARD_SPECS[eval_reward]
    env.rng = np.random.default_rng(seed)

    eps = []
    traces = []
    for uid, season in sequence:
        obs, _ = env.reset(options=dict(user_id=uid, season=season))
        rec = dict(ret=0.0, clicks=0, sats=[], utility=0.0,
                   cats=[], repeats=0, steps=0)
        trace = []
        done = False
        while not done:
            a = _act(agent, obs, env)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            rec["ret"] += r
            rec["clicks"] += int(info["click"])
            rec["utility"] += info["utility"]
            rec["repeats"] += int(info["repeat"])
            rec["cats"].append(info["cat"])
            if info["click"]:
                rec["sats"].append(info["sat"])
            rec["steps"] += 1
            if collect_trace:
                trace.append(dict(
                    step=rec["steps"], item=info["item_name"],
                    category=info["category"], click=info["click"],
                    sat=info["sat"], p_click=info["p_click"],
                    match=info["match"], reward=info["reward"],
                    utility=info["utility"],
                ))
        eps.append(rec)
        if collect_trace:
            traces.append(dict(user_id=uid, season=season, records=trace))

    total_steps = sum(e["steps"] for e in eps)
    total_clicks = sum(e["clicks"] for e in eps)
    all_sats = [s for e in eps for s in e["sats"]]
    n_cat = env.cfg.n_categories
    metrics = dict(
        ret=float(np.mean([e["ret"] for e in eps])),
        ctr=float(total_clicks / max(1, total_steps)),
        sat=float(np.mean(all_sats)) if all_sats else 0.0,
        utility=float(np.mean([e["utility"] for e in eps])),
        diversity=float(np.mean([
            len(set(e["cats"])) / min(e["steps"], n_cat) for e in eps])),
        repeat_rate=float(sum(e["repeats"] for e in eps) / max(1, total_steps)),
        ep_len=float(np.mean([e["steps"] for e in eps])),
        clicks_per_ep=float(np.mean([e["clicks"] for e in eps])),
        n_episodes=len(eps),
    )
    env.reward_name, env.spec_reward = orig_name, orig_spec
    return metrics, traces


def make_eval_fn(env_factory, sequence, eval_reward="R3_balanced", seed=777):
    """训练过程中的在线评估回调（DQN/PPO 的 history 会记录这些指标）。"""
    env = env_factory()

    def _fn(agent):
        m, _ = evaluate_agent(agent, env, sequence, eval_reward, seed=seed)
        return m

    return _fn
