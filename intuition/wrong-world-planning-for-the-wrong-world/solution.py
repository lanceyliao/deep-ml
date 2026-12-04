import math

def wasted(true_chances: list[float], planned_chances: list[float]) -> float:
    """
    计算由于认知偏差（按 planned_chances 规划，实际按 true_chances 发生）
    导致的平均额外提问次数，即 KL 散度 D_KL(P || Q)。
    """
    extra_questions = 0.0
    
    for p, q in zip(true_chances, planned_chances):
        # 约定 0 * log(0 / q) = 0：从不发生的事件不会带来任何实际浪费
        if p == 0:
            continue
            
        # 边际浪费 = 真实发生频率 * (实际编码长度 - 最优编码长度)
        # 即 p * (log2(1/q) - log2(1/p)) = p * math.log2(p / q)
        extra_questions += p * math.log2(p / q)
        
    return extra_questions