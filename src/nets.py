"""纯 NumPy 实现的轻量神经网络（MLP + Adam + 梯度裁剪 + 数值梯度检查）。
1
不依赖 PyTorch / TensorFlow：作业要求"实现 DQN 与 PPO 两种算法"，
这里把前向、反向、优化器全部显式写出，便于审阅算法细节，
同时保证在任何只装了 numpy 的服务器 / 本机上都能直接复现。
"""
import numpy as np


class Linear:
    def __init__(self, nin, nout, rng, scale=None):
        scale = np.sqrt(2.0 / nin) if scale is None else scale
        self.W = rng.normal(0.0, scale, size=(nin, nout))
        self.b = np.zeros(nout)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.x = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dy):
        self.dW = self.x.T @ dy
        self.db = dy.sum(axis=0)
        return dy @ self.W.T


class ReLU:
    def __init__(self):
        self.mask = None

    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dy):
        return dy * self.mask


class Tanh:
    def __init__(self):
        self.y = None

    def forward(self, x):
        self.y = np.tanh(x)
        return self.y

    def backward(self, dy):
        return dy * (1.0 - self.y ** 2)


class MLP:
    def __init__(self, dims, seed=0, activation="relu", final_scale=0.01):
        rng = np.random.default_rng(seed)
        self.layers = []
        for i in range(len(dims) - 1):
            scale = final_scale if i == len(dims) - 2 else None
            self.layers.append(Linear(dims[i], dims[i + 1], rng, scale=scale))
            if i < len(dims) - 2:
                self.layers.append(ReLU() if activation == "relu" else Tanh())
        self._x = None

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, dout):
        grad = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def params(self):
        return [l for l in self.layers if isinstance(l, Linear)]

    def zero_grad(self):
        for p in self.params():
            p.dW.fill(0.0)
            p.db.fill(0.0)

    def copy_from(self, other):
        for p, q in zip(self.params(), other.params()):
            p.W[:] = q.W
            p.b[:] = q.b

    def soft_update_from(self, other, tau):
        for p, q in zip(self.params(), other.params()):
            p.W[:] = tau * q.W + (1.0 - tau) * p.W
            p.b[:] = tau * q.b + (1.0 - tau) * p.b


def clip_grad_norm(params, max_norm):
    total = sum(float((p.dW ** 2).sum() + (p.db ** 2).sum()) for p in params)
    norm = np.sqrt(total)
    if norm > max_norm and norm > 0:
        s = max_norm / (norm + 1e-8)
        for p in params:
            p.dW *= s
            p.db *= s
    return float(norm)


class Adam:
    def __init__(self, params, lr=3e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = params
        self.lr = lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.state = {}
        for p in params:
            self.state[id(p)] = dict(
                t=0,
                mW=np.zeros_like(p.W), vW=np.zeros_like(p.W),
                mb=np.zeros_like(p.b), vb=np.zeros_like(p.b),
            )

    def step(self):
        for p in self.params:
            st = self.state[id(p)]
            st["t"] += 1
            t = st["t"]
            for key, val, grad, mname, vname in (
                ("W", p.W, p.dW, "mW", "vW"),
                ("b", p.b, p.db, "mb", "vb"),
            ):
                st[mname] = self.b1 * st[mname] + (1 - self.b1) * grad
                st[vname] = self.b2 * st[vname] + (1 - self.b2) * (grad ** 2)
                mhat = st[mname] / (1 - self.b1 ** t)
                vhat = st[vname] / (1 - self.b2 ** t)
                val -= self.lr * mhat / (np.sqrt(vhat) + self.eps)

    def set_lr(self, lr):
        self.lr = lr


def softmax(logits, axis=-1):
    z = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def log_softmax(logits, axis=-1):
    z = logits - logits.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def gradient_check(seed=0, tol=1e-6):
    """对 MLP 的解析梯度做数值校验，供 tests 调用。"""
    rng = np.random.default_rng(seed)
    net = MLP([4, 5, 3], seed=seed)
    x = rng.normal(0, 1, size=(2, 4))
    target = rng.normal(0, 1, size=(2, 3))
    out = net.forward(x)
    loss = float(((out - target) ** 2).mean())
    dout = 2.0 * (out - target) / (x.shape[0] * target.shape[1])
    net.zero_grad()
    net.backward(dout)
    analytic = np.concatenate([p.dW.ravel() for p in net.params()]
                              + [p.db.ravel() for p in net.params()])
    eps = 1e-5
    slots = []
    for p in net.params():
        for idx in np.ndindex(*p.W.shape):
            slots.append((p.W, idx))
    for p in net.params():
        for idx in np.ndindex(*p.b.shape):
            slots.append((p.b, idx))

    def _loss():
        out = net.forward(x)
        return float(((out - target) ** 2).mean())

    numeric = []
    for arr, idx in slots:
        orig = arr[idx]
        arr[idx] = orig + eps
        lp = _loss()
        arr[idx] = orig - eps
        lm = _loss()
        arr[idx] = orig
        numeric.append((lp - lm) / (2 * eps))
    numeric = np.array(numeric)
    err = float(np.max(np.abs(analytic - numeric)))
    return err < tol, err, loss
