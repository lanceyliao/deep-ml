import numpy as np

def between(square, fx, fy):
    def lerp(a, b, t):
        return a + t * (b - a)

    # 1. 水平方向（沿 x 轴）分别对顶行、底行做一维线性插值
    top = lerp(square[0, 0], square[0, 1], fx)
    bottom = lerp(square[1, 0], square[1, 1], fx)

    # 2. 垂直方向（沿 y 轴）对两个水平中间值再做一次线性插值
    return float(lerp(top, bottom, fy))