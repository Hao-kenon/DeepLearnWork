"""奖励函数设计与变体。
1
主方案 R3_balanced 采用"即时业务收益 + 质量塑形 + 长期体验约束"三层结构：

    r = w_c * c                         (点击，稀疏主信号)
      + w_s * c * sat                  (满意度，点击质量)
      + w_m * c * match                (偏好匹配，势能塑形)
      + w_e * c * seasonal             (季节适配)
      + w_d * novel_cat                (多样性 / 新类目探索)
      - w_r * repeat                   (重复曝光惩罚)
      - w_p * price                    (价格 / 预算成本)
      - w_f * fatigue_prev             (类目疲劳惩罚)

变体用于消融，检验"奖励设计 → 策略行为"的因果关系：
    R1_click          仅点击，信号稀疏
    R2_click_sat      点击 + 满意度，密集但无约束
    R3_balanced       综合塑形（主方案）
    R4_diversity_heavy 过度强调多样性，模拟奖励设计失衡
"""
from dataclasses import dataclass


@dataclass
class RewardSpec:
    name: str
    w_click: float = 0.0
    w_sat: float = 0.0
    w_match: float = 0.0
    w_season: float = 0.0
    w_diversity: float = 0.0
    w_repeat: float = 0.0       # 取正值，计算时减去
    w_price: float = 0.0        # 取正值，计算时减去
    w_fatigue: float = 0.0      # 取正值，计算时减去
    desc: str = ""


REWARD_SPECS = {
    "R1_click": RewardSpec(
        name="R1_click", w_click=1.0,
        desc="仅点击反馈，稀疏奖励；不区分点击质量，易产生标题党式高热单品轰炸。"),
    "R2_click_sat": RewardSpec(
        name="R2_click_sat", w_click=0.4, w_sat=1.4,
        desc="点击 + 满意度，密集奖励；能区分质量，但缺少重复曝光与疲劳约束。"),
    "R3_balanced": RewardSpec(
        name="R3_balanced", w_click=0.6, w_sat=1.4, w_match=0.8, w_season=0.3,
        w_diversity=0.50, w_repeat=1.00, w_price=0.10, w_fatigue=0.40,
        desc="综合塑形：业务收益 + 质量 + 匹配度 + 强去重与疲劳约束，兼顾当期收益与长期体验。"),
    "R4_diversity_heavy": RewardSpec(
        name="R4_diversity_heavy", w_click=0.05, w_sat=0.30, w_match=0.10, w_season=0.05,
        w_diversity=3.00, w_repeat=2.50, w_price=0.10, w_fatigue=0.80,
        desc="过度放大多样性与重复惩罚、压低点击权重，用于观察奖励失衡造成的效用损失。"),
}

DEFAULT_REWARD = "R3_balanced"


def compute_reward(spec: RewardSpec, ctx: dict) -> float:
    """ctx 需包含 click, sat, match, seasonal, novel_cat, repeat, price, fatigue_prev。"""
    c = float(ctx["click"])
    r = (spec.w_click * c
         + spec.w_sat * c * ctx["sat"]
         + spec.w_match * c * ctx["match"]
         + spec.w_season * c * ctx["seasonal"]
         + spec.w_diversity * float(ctx["novel_cat"]))
    r -= spec.w_repeat * float(ctx["repeat"])
    r -= spec.w_price * float(ctx["price"])
    r -= spec.w_fatigue * float(ctx["fatigue_prev"])
    return float(r)


def reward_breakdown(spec: RewardSpec, ctx: dict) -> dict:
    """返回各分量的数值，用于报告中的奖励构成图。"""
    c = float(ctx["click"])
    return {
        "点击": spec.w_click * c,
        "满意度": spec.w_sat * c * ctx["sat"],
        "偏好匹配": spec.w_match * c * ctx["match"],
        "季节适配": spec.w_season * c * ctx["seasonal"],
        "多样性": spec.w_diversity * float(ctx["novel_cat"]),
        "重复惩罚": -spec.w_repeat * float(ctx["repeat"]),
        "价格成本": -spec.w_price * float(ctx["price"]),
        "疲劳惩罚": -spec.w_fatigue * float(ctx["fatigue_prev"]),
    }
