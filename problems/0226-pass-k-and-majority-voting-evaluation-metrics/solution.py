import numpy as np
from collections import Counter

def pass_at_1(responses_correct: np.ndarray) -> float:
    """
    Compute pass@1 by averaging correctness.
    """
    if len(responses_correct) == 0:
        return 0.0
    return float(np.mean(responses_correct))

def majority_voting(responses: list[str]) -> str:
    """
    Return the most frequent response; break ties by first appearance.
    """
    if not responses:
        return ""
    # Python 3.7+ 中 Counter 保持插入顺序，most_common(1) 在频次相同时天然返回先出现的元素
    return Counter(responses).most_common(1)[0][0]

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased pass@k estimator using iterative product to prevent factorial overflow.
    """
    if n - c < k:
        return 1.0
    if k <= 0:
        return 0.0
    
    # 计算全抽中错误样本的概率: prod_{i=0}^{k-1} (n - c - i) / (n - i)
    prob_all_wrong = 1.0
    for i in range(k):
        prob_all_wrong *= (n - c - i) / (n - i)
        
    return float(1.0 - prob_all_wrong)