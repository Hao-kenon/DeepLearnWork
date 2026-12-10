"""临时诊断脚本：中等规模训练，观察 DQN / PPO 的学习趋势。"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import Config
from src.data import build_dataset
from src.env import TravelRecEnv, make_eval_sequence
from src.dqn import DQNAgent
from src.ppo import PPOAgent
from src.baselines import build_baselines
from src.evaluate import evaluate_agent

cfg = Config()
dataset = build_dataset(cfg)
seq_train = make_eval_sequence(cfg, n=12, seed=12345)
seq_final = make_eval_sequence(cfg, n=24, seed=54321)
eval_env = TravelRecEnv(cfg, dataset, seed=999)
eval_env.rng = np.random.default_rng(777)

for b in build_baselines(cfg, dataset):
    m, _ = evaluate_agent(b, eval_env, seq_final, "R3_balanced", seed=777)
    print(f"{b.name:<10} ret={m['ret']:6.2f} ctr={m['ctr']:.3f} sat={m['sat']:.3f} "
          f"util={m['utility']:6.2f} div={m['diversity']:.3f} rep={m['repeat_rate']:.3f}")

t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 200

for algo, cls, kw in [
    ("DQN", DQNAgent, {}),
    ("PPO", PPOAgent, {"lr_actor": 1e-3, "lr_critic": 1e-3}),
]:
    env = TravelRecEnv(cfg, dataset, seed=42)
    agent = cls(cfg, seed=42, **kw)
    ev = TravelRecEnv(cfg, dataset, seed=999)

    def _fn(ag):
        return evaluate_agent(ag, ev, seq_train, "R3_balanced", seed=777)[0]

    h = agent.train(env, n_episodes=N, eval_every=25, eval_fn=_fn)
    print(f"\n{algo}  ({time.time()-t0:.1f}s)")
    for x in h:
        print(f"  ep={x['episode']:4d} ret={x['ret']:7.2f} ctr={x['ctr']:.3f} "
              f"sat={x['sat']:.3f} util={x['utility']:7.2f} div={x['diversity']:.3f}")
