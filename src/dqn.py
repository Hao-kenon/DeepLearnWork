"""DQN（Deep Q-Network）完整实现：经验回放、目标网络、Huber 损失、ε-greedy / 玻尔兹曼探索。
1
值函数方法：学习 Q(s,a)，策略由 argmax_a Q(s,a) 隐式导出（off-policy）。
"""
import numpy as np

from .nets import MLP, Adam, clip_grad_norm, softmax


class ReplayBuffer:
    def __init__(self, capacity, state_dim):
        self.cap = capacity
        self.s = np.zeros((capacity, state_dim), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, state_dim), dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, s2, done):
        i = self.ptr
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.done[i] = s2, float(done)
        self.ptr = (i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch, rng):
        idx = rng.integers(0, self.size, size=batch)
        return dict(s=self.s[idx], a=self.a[idx], r=self.r[idx],
                    s2=self.s2[idx], done=self.done[idx])


# 探索策略配置（用于消融实验）
EXPLORE_CONFIGS = {
    "eps_linear": dict(mode="epsilon", schedule="linear",
                       start=1.0, end=0.05, frac=0.60),
    "eps_fast_decay": dict(mode="epsilon", schedule="linear",
                           start=1.0, end=0.02, frac=0.15),
    "eps_fixed_0.10": dict(mode="epsilon", schedule="fixed", value=0.10),
    "eps_fixed_0.30": dict(mode="epsilon", schedule="fixed", value=0.30),
    "boltzmann": dict(mode="boltzmann", T0=1.0, T1=0.10, frac=0.60),
}
DEFAULT_EXPLORE = "eps_linear"


class DQNAgent:
    def __init__(self, cfg, seed=0, gamma=None, explore=DEFAULT_EXPLORE,
                 lr=None, total_train_steps=None):
        self.cfg = cfg
        self.n_actions = cfg.n_items
        self.gamma = cfg.gamma if gamma is None else gamma
        self.rng = np.random.default_rng(seed + 1000)
        self.q = MLP([cfg.state_dim, *cfg.hidden, cfg.n_items],
                     seed=seed + 1, final_scale=0.01)
        self.q_target = MLP([cfg.state_dim, *cfg.hidden, cfg.n_items],
                            seed=seed + 2, final_scale=0.01)
        self.q_target.copy_from(self.q)
        self.opt = Adam(self.q.params(), lr=cfg.dqn_lr if lr is None else lr)
        self.buffer = ReplayBuffer(cfg.dqn_buffer, cfg.state_dim)
        self.total_steps = 0
        self.n_updates = 0
        self.explore = (EXPLORE_CONFIGS[explore] if isinstance(explore, str)
                        else dict(explore))
        self.total_train_episodes = (total_train_steps or cfg.train_episodes)
        self._episode = 0
        self.last_loss = np.nan

    # ------------------------------------------------------------------
    def _progress(self):
        return min(1.0, self._episode / max(1, self.total_train_episodes))

    def epsilon(self):
        e = self.explore
        if e.get("mode") == "boltzmann":
            return 0.0
        if e.get("schedule") == "fixed":
            return float(e["value"])
        f = min(1.0, self._progress() / e["frac"])
        return float(e["start"] + (e["end"] - e["start"]) * f)

    def temperature(self):
        e = self.explore
        f = min(1.0, self._progress() / e["frac"])
        return float(e["T0"] + (e["T1"] - e["T0"]) * f)

    def act(self, obs, greedy=False):
        logits = self.q.forward(np.asarray(obs, dtype=np.float64)[None, :])[0]
        if self.explore["mode"] == "boltzmann" and not greedy:
            p = softmax(logits / max(self.temperature(), 1e-3))
            return int(self.rng.choice(self.n_actions, p=p))
        if not greedy and self.rng.random() < self.epsilon():
            return int(self.rng.integers(0, self.n_actions))
        return int(np.argmax(logits))

    # ------------------------------------------------------------------
    def observe(self, s, a, r, s2, done):
        self.buffer.add(s, a, r, s2, done)
        self.total_steps += 1

    def learn(self):
        if (self.buffer.size < self.cfg.dqn_warmup
                or self.total_steps % self.cfg.dqn_train_freq != 0):
            return None
        b = self.buffer.sample(self.cfg.dqn_batch, self.rng)
        s, a, r, s2, done = b["s"], b["a"], b["r"], b["s2"], b["done"]
        s = s.astype(np.float64)
        s2 = s2.astype(np.float64)
        B = len(s)

        # Double DQN：online 网络选动作，target 网络估值，缓解过估计
        a_next = self.q.forward(s2).argmax(axis=1)
        q_next = self.q_target.forward(s2)[np.arange(B), a_next]
        # 重新前向 s 以恢复正确的反向缓存
        q_all = self.q.forward(s)
        target = r + self.gamma * q_next * (1.0 - done)
        diff = q_all[np.arange(B), a] - target

        # Huber 损失
        absd = np.abs(diff)
        loss = float(np.mean(np.where(absd < 1.0, 0.5 * diff ** 2, absd - 0.5)))
        grad = np.where(absd < 1.0, diff, np.sign(diff)).astype(np.float64)
        dq = np.zeros_like(q_all)
        dq[np.arange(B), a] = grad / B

        self.q.zero_grad()
        self.q.backward(dq)
        clip_grad_norm(self.q.params(), self.cfg.dqn_grad_clip)
        self.opt.step()
        self.n_updates += 1
        self.last_loss = loss
        if self.total_steps % self.cfg.dqn_target_sync == 0:
            self.q_target.copy_from(self.q)
        return loss

    # ------------------------------------------------------------------
    def train(self, env, n_episodes=None, eval_every=None, eval_fn=None):
        n_episodes = n_episodes or self.cfg.train_episodes
        eval_every = eval_every or self.cfg.eval_every
        history = []
        for ep in range(1, n_episodes + 1):
            self._episode = ep
            obs, _ = env.reset()
            ep_ret = 0.0
            done = False
            while not done:
                a = self.act(obs)
                obs2, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                self.observe(obs, a, r, obs2, done)
                self.learn()
                ep_ret += r
                obs = obs2
            if eval_fn is not None and ep % eval_every == 0:
                m = eval_fn(self)
                history.append(dict(episode=ep, train_return=ep_ret,
                                    epsilon=self.epsilon(), loss=self.last_loss, **m))
        return history
