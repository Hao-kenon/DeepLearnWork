"""PPO（Proximal Policy Optimization）完整实现：Actor-Critic、GAE、裁剪目标、熵正则。
1
策略梯度方法：直接参数化策略 π(a|s)，用裁剪的重要性采样比率限制更新幅度（on-policy）。
"""
import numpy as np

from .nets import MLP, Adam, clip_grad_norm, softmax, log_softmax


ENTROPY_CONFIGS = {
    "entropy_0.00": 0.0,
    "entropy_0.01": 0.01,
    "entropy_0.05": 0.05,
    "entropy_0.10": 0.10,
}
DEFAULT_ENTROPY = 0.02


class PPOAgent:
    def __init__(self, cfg, seed=0, gamma=None, entropy_coef=None,
                 lr_actor=None, lr_critic=None):
        self.cfg = cfg
        self.n_actions = cfg.n_items
        self.gamma = cfg.gamma if gamma is None else gamma
        self.entropy_coef = (cfg.ppo_entropy if entropy_coef is None
                             else entropy_coef)
        self.rng = np.random.default_rng(seed + 2000)
        self.actor = MLP([cfg.state_dim, *cfg.hidden, cfg.n_items],
                         seed=seed + 11, final_scale=0.01)
        self.critic = MLP([cfg.state_dim, *cfg.hidden, 1],
                          seed=seed + 12, final_scale=0.01)
        self.opt_a = Adam(self.actor.params(),
                          lr=cfg.ppo_lr_actor if lr_actor is None else lr_actor)
        self.opt_c = Adam(self.critic.params(),
                          lr=cfg.ppo_lr_critic if lr_critic is None else lr_critic)
        self.buffer = []
        self.last_stats = dict(policy_loss=np.nan, value_loss=np.nan, entropy=np.nan)
        self.total_steps = 0

    # ------------------------------------------------------------------
    def act(self, obs, greedy=False):
        logits = self.actor.forward(np.asarray(obs, dtype=np.float64)[None, :])[0]
        logp_all = log_softmax(logits)
        p = np.exp(logp_all)
        a = int(np.argmax(logits)) if greedy else int(self.rng.choice(self.n_actions, p=p))
        return a, float(logp_all[a])

    def value(self, obs):
        x = np.asarray(obs, dtype=np.float64)
        return float(self.critic.forward(x[None, :])[0, 0])

    # ------------------------------------------------------------------
    def _gae(self, traj):
        n = len(traj)
        obs = np.stack([t[0] for t in traj])
        a = np.array([t[1] for t in traj])
        r = np.array([t[2] for t in traj], dtype=np.float64)
        logp = np.array([t[3] for t in traj], dtype=np.float64)
        v = np.array([t[4] for t in traj], dtype=np.float64)
        done = np.array([t[5] for t in traj], dtype=np.float64)
        adv = np.zeros(n)
        last = 0.0
        for t in range(n - 1, -1, -1):
            next_v = 0.0 if t == n - 1 else v[t + 1]
            delta = r[t] + self.gamma * next_v * (1.0 - done[t]) - v[t]
            last = delta + self.gamma * self.cfg.ppo_gae_lambda * (1.0 - done[t]) * last
            adv[t] = last
        ret = adv + v
        return obs, a, logp, adv, ret

    def update(self):
        if not self.buffer:
            return self.last_stats
        obs, a, old_logp, adv, ret = [], [], [], [], []
        for traj in self.buffer:
            o, aa, lp, ad, rt = self._gae(traj)
            obs.append(o); a.append(aa); old_logp.append(lp)
            adv.append(ad); ret.append(rt)
        obs = np.concatenate(obs).astype(np.float64)
        a = np.concatenate(a)
        old_logp = np.concatenate(old_logp)
        adv = np.concatenate(adv)
        ret = np.concatenate(ret)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        n = len(obs)
        mb = self.cfg.ppo_minibatch
        idx_all = np.arange(n)
        stats = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0, n_updates=0)

        for _ in range(self.cfg.ppo_epochs):
            self.rng.shuffle(idx_all)
            for start in range(0, n, mb):
                idx = idx_all[start:start + mb]
                B = len(idx)
                s = obs[idx]; aa = a[idx]; olp = old_logp[idx]
                A = adv[idx]; R = ret[idx]

                # ---- Actor ----
                logits = self.actor.forward(s)
                logp_all = log_softmax(logits)
                p = np.exp(logp_all)
                new_logp = logp_all[np.arange(B), aa]
                ratio = np.exp(np.clip(new_logp - olp, -20.0, 20.0))
                unclipped = ratio * A
                clipped = np.clip(ratio, 1.0 - self.cfg.ppo_clip,
                                  1.0 + self.cfg.ppo_clip) * A
                use_unclipped = unclipped <= clipped
                policy_loss = -float(np.mean(np.minimum(unclipped, clipped)))

                coef = np.where(use_unclipped, -ratio * A, 0.0) / B
                onehot = np.zeros_like(logp_all)
                onehot[np.arange(B), aa] = 1.0
                dlogits = coef[:, None] * (onehot - p)

                H = -(p * logp_all).sum(axis=1)          # (B,)
                dH = -p * (logp_all + H[:, None])        # dH/dlogits
                dlogits += (-self.entropy_coef) * dH / B  # L = -β H

                self.actor.zero_grad()
                self.actor.backward(dlogits)
                clip_grad_norm(self.actor.params(), self.cfg.ppo_grad_clip)
                self.opt_a.step()

                # ---- Critic ----
                v = self.critic.forward(s).ravel()
                value_loss = float(np.mean((v - R) ** 2))
                dv = self.cfg.ppo_value_coef * 2.0 * (v - R) / B
                self.critic.zero_grad()
                self.critic.backward(dv[:, None])
                clip_grad_norm(self.critic.params(), self.cfg.ppo_grad_clip)
                self.opt_c.step()

                stats["policy_loss"] += policy_loss
                stats["value_loss"] += value_loss
                stats["entropy"] += float(H.mean())
                stats["n_updates"] += 1
        for k in ("policy_loss", "value_loss", "entropy"):
            stats[k] /= max(1, stats["n_updates"])
        self.buffer = []
        self.last_stats = stats
        return stats

    # ------------------------------------------------------------------
    def train(self, env, n_episodes=None, eval_every=None, eval_fn=None):
        n_episodes = n_episodes or self.cfg.train_episodes
        eval_every = eval_every or self.cfg.eval_every
        history = []
        for ep in range(1, n_episodes + 1):
            obs, _ = env.reset()
            traj = []
            ep_ret = 0.0
            done = False
            while not done:
                a, logp = self.act(obs)
                v = self.value(obs)
                obs2, r, terminated, truncated, info = env.step(a)
                done = terminated or truncated
                traj.append((obs, a, r, logp, v, float(done)))
                ep_ret += r
                obs = obs2
            self.buffer.append(traj)
            self.total_steps += len(traj)
            if len(self.buffer) >= self.cfg.ppo_episodes_per_update:
                self.update()
            if eval_fn is not None and ep % eval_every == 0:
                m = eval_fn(self)
                history.append(dict(episode=ep, train_return=ep_ret,
                                    entropy=self.last_stats.get("entropy", np.nan),
                                    pi_loss=self.last_stats.get("policy_loss", np.nan),
                                    v_loss=self.last_stats.get("value_loss", np.nan),
                                    **m))
        return history
