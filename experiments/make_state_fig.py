"""单独生成 fig9（会话内状态演化），避免为了重画一张图重跑全部实验。"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Config
from src.data import build_dataset
from src.env import TravelRecEnv, make_eval_sequence
from src.dqn import DQNAgent
from src.evaluate import evaluate_agent
from src import plots

cfg = Config()
ds = build_dataset(cfg)
seq_train = make_eval_sequence(cfg, n=16, seed=12345)
seq_final = make_eval_sequence(cfg, n=32, seed=54321)
ev = TravelRecEnv(cfg, ds, seed=999)

env = TravelRecEnv(cfg, ds, seed=42)
agent = DQNAgent(cfg, seed=42)
print("训练 DQN ...")
agent.train(env, eval_fn=lambda ag: evaluate_agent(ag, ev, seq_train, "R3_balanced", seed=777)[0])

# 选一个点击次数最多的会话做展示
best, best_clicks = None, -1
for uid, season in seq_final:
    obs, _ = ev.reset(options=dict(user_id=uid, season=season))
    ev.rng = np.random.default_rng(777)
    evs, done = [], False
    while not done:
        a = agent.act(obs, greedy=True)
        obs, r, term, trunc, info = ev.step(a)
        done = term or trunc
        evs.append(info)
    clicks = sum(i["click"] for i in evs)
    if clicks > best_clicks:
        best, best_clicks = evs, clicks

print(f"选中会话：{len(best)} 步，点击 {best_clicks} 次")
plots.plot_state_evolution(best, os.path.join(ROOT, "results", "figures",
                                              "fig9_state_evolution.png"))
print("fig9 已更新")
