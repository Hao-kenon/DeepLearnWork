"""绘图工具：统一中文字体与配色，输出训练曲线、对比柱状图、案例图等。"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.bbox"] = "tight"

PALETTE = {
    "DQN": "#2E6F95", "PPO": "#C8553D", "随机推荐": "#9AA5B1",
    "热度推荐": "#7A9E7E", "基于内容推荐": "#E0A458", "协同过滤": "#6C5B7B",
}
GRID_KW = dict(alpha=0.25, linestyle="--", linewidth=0.7)


def _ensure(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def smooth(x, k=5):
    x = np.asarray(x, dtype=float)
    if len(x) < k or k <= 1:
        return x
    kernel = np.ones(k) / k
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, kernel, mode="valid")[: len(x)]


def plot_learning_curves(histories, out_path, metric="ret", title=None,
                         ylabel=None, smooth_k=3):
    """histories: dict name -> list(seed) of list(dict)。画均值±标准差。"""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for name, runs in histories.items():
        ep = np.array([h["episode"] for h in runs[0]], dtype=float)
        vals = np.array([smooth([h[metric] for h in run], smooth_k) for run in runs])
        mean = vals.mean(axis=0)
        std = vals.std(axis=0)
        color = PALETTE.get(name, None)
        ax.plot(ep, mean, label=name, color=color, linewidth=1.8)
        ax.fill_between(ep, mean - std, mean + std, color=color, alpha=0.18,
                        linewidth=0)
    ax.set_xlabel("训练 Episode")
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f"训练曲线（{metric}）")
    ax.grid(**GRID_KW)
    ax.legend(frameon=False)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_grouped_bars(categories, series, out_path, title, ylabel,
                      figsize=(8.2, 4.2), ylim=None, annotate=True):
    """series: dict label -> list(values)，按 categories 分组。"""
    n = len(series)
    x = np.arange(len(categories))
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=figsize)
    for i, (label, vals) in enumerate(series.items()):
        offset = (i - (n - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width * 0.92, label=label,
                      color=PALETTE.get(label, None), edgecolor="white", linewidth=0.6)
        if annotate:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", **GRID_KW)
    ax.legend(frameon=False)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_multi_metric_bars(labels, metrics_dict, out_path, title):
    """metrics_dict: dict metric_name -> list(values aligned to labels)。"""
    metrics = list(metrics_dict.keys())
    n_m = len(metrics)
    fig, axes = plt.subplots(1, n_m, figsize=(3.4 * n_m, 4.0))
    if n_m == 1:
        axes = [axes]
    colors = ["#2E6F95", "#C8553D", "#7A9E7E", "#E0A458", "#6C5B7B", "#9AA5B1"]
    for ax, m in zip(axes, metrics):
        vals = metrics_dict[m]
        bars = ax.bar(range(len(labels)), vals,
                      color=colors[: len(labels)], edgecolor="white")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.5)
        ax.set_title(m, fontsize=11)
        ax.grid(axis="y", **GRID_KW)
        for b, v in zip(bars, vals):
            txt = f"{v:.0f}" if abs(v) >= 100 else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt,
                    ha="center", va="bottom", fontsize=7.5)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_reward_design(out_path):
    """奖励函数设计示意图（分层结构）。"""
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, text, color, fs=9.5):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                           facecolor=color, edgecolor="#3D4451", linewidth=1.0)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color="#22262B", wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle="-|>", mutation_scale=11,
                                     linewidth=1.0, color="#4A5462"))

    box(3.4, 5.0, 3.2, 0.72, "环境状态 $s_t$ + 推荐动作 $a_t$", "#DCE6F0")
    box(3.2, 3.85, 3.6, 0.75, "用户响应（点击 $c_t$、满意度 $sat_t$）", "#E8F0E4")

    # 三类分量
    box(0.25, 1.55, 2.9, 1.55,
        "即时业务收益\n$w_c c_t + w_s c_t sat_t$", "#F6D9C9", 9)
    box(3.55, 1.55, 2.9, 1.55,
        "偏好塑形\n$w_m c_t match_t + w_e c_t season_t$", "#D9E7F5", 9)
    box(6.85, 1.55, 2.9, 1.55,
        "长期体验约束\n$w_d novel_t - w_r rep_t - w_p price_t - w_f fatigue_t$",
        "#E3DAEC", 8.6)

    box(2.7, 0.15, 4.6, 0.78, "总奖励 $r_t$（价值函数 / 优势估计的目标）", "#EDE3C8")

    arrow(5.0, 5.0, 5.0, 4.62)
    arrow(5.0, 3.85, 1.7, 3.12)
    arrow(5.0, 3.85, 5.0, 3.12)
    arrow(5.0, 3.85, 8.3, 3.12)
    arrow(1.7, 1.55, 4.2, 0.95)
    arrow(5.0, 1.55, 5.0, 0.95)
    arrow(8.3, 1.55, 5.8, 0.95)
    ax.set_title("奖励函数分层设计（主方案 R3_balanced）", fontsize=13, pad=6)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_case_timeline(traces, out_path, n_cases=1):
    """推荐案例展示：横向条形图，每一步推荐的类目、物品、点击概率与满意度。"""
    traces = traces[:n_cases]
    heights = [len(t["records"]) + 1.2 for t in traces]
    fig = plt.figure(figsize=(8.6, 1.2 + 0.30 * sum(len(t["records"]) for t in traces)))
    gs = fig.add_gridspec(len(traces), 1, height_ratios=heights, hspace=0.45)
    for k, tr in enumerate(traces):
        ax = fig.add_subplot(gs[k])
        recs = tr["records"]
        y = np.arange(len(recs))
        p = [r["p_click"] for r in recs]
        colors = ["#7FB3D5" if r["click"] else "#E5E7EB" for r in recs]
        ax.barh(y, p, color=colors, edgecolor="#5D6D7E", linewidth=0.6, height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(
            [f"{i+1:02d}. {r['category']}·{r['item'][:8]}" for i, r in enumerate(recs)],
            fontsize=6.8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("点击概率", fontsize=8)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.grid(axis="x", **GRID_KW)
        for i, r in enumerate(recs):
            if r["click"]:
                ax.text(r["p_click"] + 0.012, i, f"满意度 {r['sat']:.2f}",
                        va="center", fontsize=6.2, color="#B03A2E")
        ax.set_title(
            f"用户 #{tr['user_id']} · 季节「{'春夏秋冬'[tr['season']]}」"
            f" · 点击 {sum(r['click'] for r in recs):.0f}/{len(recs)}",
            fontsize=9.5, pad=4)
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_state_evolution(info_list, out_path):
    """会话内疲劳 / 满意度的演化：柱状为推荐类目疲劳，折线为点击满意度。"""
    steps = np.arange(1, len(info_list) + 1)
    fatigue = [i["fatigue_prev"] for i in info_list]
    sat = [i["sat"] if i["click"] > 0 else np.nan for i in info_list]

    fig, ax1 = plt.subplots(figsize=(7.6, 3.9))
    ax1.bar(steps, fatigue, color="#E6B0AA", edgecolor="#C8553D",
            linewidth=0.6, width=0.55, label="推荐类目疲劳度")
    ax1.set_xlabel("会话步数")
    ax1.set_ylabel("类目疲劳度（红）", color="#C8553D")
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    ax2.plot(steps, sat, color="#2E6F95", marker="o", markersize=5,
             linewidth=1.6, label="本次点击满意度")
    ax2.set_ylabel("满意度（蓝）", color="#2E6F95")
    ax2.set_ylim(0, 1.05)

    ax1.grid(axis="y", **GRID_KW)
    ax1.set_xticks(steps)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=8)
    ax1.set_title("会话内状态演化：类目疲劳与点击满意度（断点表示未点击）")
    fig.tight_layout()
    _ensure(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
