import numpy as np

def chance_yes(score):
    """
    将任意实数区间 (-∞, +∞) 的模型原始得分 (logit) 映射为 (0, 1) 的概率。
    采用分段数值稳定写法，防止极端负值导致 exp(-score) 溢出。
    """
    z = np.asarray(score, dtype=np.float64)
    
    # 当 z >= 0 时，-z <= 0，exp(-z) 落在 (0, 1]，绝对安全
    # 当 z < 0 时，分子分母同乘 exp(z)，转化为 exp(z) / (1 + exp(z))，exp(z) 落在 (0, 1)，同样绝对安全
    prob = np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-z)),
        np.exp(z) / (1.0 + np.exp(z))
    )
    
    # 若输入是 Python 原生标量，返回标准 float；若为数组则返回 ndarray
    return float(prob) if np.ndim(score) == 0 else prob