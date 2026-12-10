# --- cell 1 ---
import math
from collections import defaultdict, Counter

def train(text: str, max_order: int = 6):
    """
    统计从 0-gram 到 max_order-gram 的所有上下文频次。
    使用字典树/扁平前缀映射存储，兼顾内存与查询速度。
    """
    vocab = sorted(set(text))
    vocab_size = len(vocab)
    
    # counts[order][context_str] = Counter({next_char: count})
    # order = 0 表示无条件分布 P(c)
    counts = [defaultdict(Counter) for _ in range(max_order)]
    totals = [defaultdict(int) for _ in range(max_order)]
    
    n = len(text)
    for i in range(n):
        ch = text[i]
        # 统计不同长度上下文后的字符频次
        max_ctx = min(i, max_order - 1)
        for order in range(max_ctx + 1):
            ctx = text[i - order : i]
            counts[order][ctx][ch] += 1
            totals[order][ctx] += 1
            
    return {
        "max_order": max_order,
        "vocab_size": vocab_size,
        "counts": counts,
        "totals": totals,
    }

def logprob(model, seq: str) -> list[float]:
    """
    严格因果地计算序列中每个字符的自然对数概率 log P(seq[i] | seq[:i])。
    采用 Jelinek-Mercer 线性插值思想，从高阶向低阶平滑回退。
    """
    max_order = model["max_order"]
    vocab_size = model["vocab_size"]
    counts = model["counts"]
    totals = model["totals"]
    
    # 兜底均匀分布：包含训练集中所有字符 + 1 个未知字符(OOV)槽位
    # 确保任何未见字符的概率严格大于 0，且总概率和为 1
    p_uniform = 1.0 / (vocab_size + 1)
    
    # 插值权重 lambda：上下文越长、出现次数越多，越信任高阶模型
    # 实际使用 Witten-Bell 思想：lambda = total / (total + alpha)
    alpha = 2.0  # 平滑超参数，控制回退力度
    
    result = []
    for i, ch in enumerate(seq):
        # 起始概率设为均匀兜底概率
        prob = p_uniform
        
        max_ctx = min(i, max_order - 1)
        # 从 0 阶（Unigram）逐步向上插值到最高阶
        for order in range(max_ctx + 1):
            ctx = seq[i - order : i]
            total = totals[order].get(ctx, 0)
            if total > 0:
                c_count = counts[order][ctx].get(ch, 0)
                p_mle = c_count / total
                # 动态插值权重：样本越多，越信任当前阶的经验分布
                weight = total / (total + alpha)
                prob = weight * p_mle + (1.0 - weight) * prob
                
        # 边界保护：防止浮点误差导致概率 > 1.0（即 logprob > 0）
        prob = min(prob, 1.0)
        result.append(math.log(prob))
        
    return result