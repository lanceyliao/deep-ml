import math


def distance(a, b):
    """计算两点 a 和 b 之间的直线（欧几里得）距离。

    支持任意维度，例如 2D 点 [0, 0] 和 [3, 4]，或高维特征向量。
    """
    # 1. 使用 zip(a, b) 将两个点的对应坐标（如 x 与 x, y 与 y）配对
    # 2. 计算每一维差值的平方并求和，最后开平方根
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))