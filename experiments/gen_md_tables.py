"""把实验 CSV 结果转换为 Markdown 表格，便于粘贴进报告。"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables")


def read(name):
    with open(os.path.join(TAB, name), "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fmt(v, nd=3):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def table(rows, cols, heads, nd_map=None):
    lines = ["| " + " | ".join(heads) + " |",
             "|" + "|".join(["---"] * len(heads)) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            nd = (nd_map or {}).get(c, 3)
            cells.append(fmt(r.get(c, ""), nd))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    out = []

    rows = read("main_comparison.csv")
    out.append("### 表 1 各推荐策略统一评测结果\n")
    out.append(table(rows,
                     ["method", "ret", "ctr", "sat", "utility", "diversity",
                      "repeat_rate", "ep_len"],
                     ["方法", "累计奖励", "CTR", "满意度", "真实效用",
                      "多样性", "重复率", "会话长度"],
                     {"ep_len": 1}))

    rr = read("reward_ablation.csv")
    out.append("\n### 表 2 奖励函数消融\n")
    out.append(table(rr,
                     ["reward", "algo", "ret", "ctr", "sat", "utility", "diversity"],
                     ["奖励方案", "算法", "累计奖励", "CTR", "满意度", "真实效用", "多样性"]))

    ex = read("explore_dqn.csv")
    out.append("\n### 表 3 DQN 探索策略对比\n")
    out.append(table(ex, ["name", "final_ret", "conv_episode"],
                     ["探索配置", "最终累计奖励", "达到 90% 最优所需回合"],
                     {"conv_episode": 0}))

    ep = read("explore_ppo.csv")
    out.append("\n### 表 4 PPO 熵正则系数对比\n")
    out.append(table(ep, ["name", "coef", "final_ret", "conv_episode"],
                     ["熵系数配置", "β", "最终累计奖励", "达到 90% 最优所需回合"],
                     {"conv_episode": 0}))

    g = read("gamma_dqn.csv")
    out.append("\n### 表 5 折扣因子对比（DQN）\n")
    out.append(table(g, ["gamma", "final_ret", "conv_episode"],
                     ["γ", "最终累计奖励", "达到 90% 最优所需回合"],
                     {"conv_episode": 0, "gamma": 2}))

    text = "\n".join(out)
    with open(os.path.join(TAB, "report_tables.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
