import numpy as np


def qb_route(scores: np.ndarray, beta: np.ndarray, k: int):
    """单微批次（Micro-batch）路由与局部分位数偏置求解"""
    T, N = scores.shape
    if (T * k) % N != 0:
        raise ValueError(f"T * k ({T * k}) must be divisible by N ({N}).")
    C = (T * k) // N

    # 1. 计算减去偏置后的有效分数
    biased = scores - beta  # shape: (T, N)

    # 2. 对每个 token 按有效分数降序排列，分数相同时保持原始索引升序（稳定排序）
    # 取负号利用 mergesort 升序稳定排序，等价于降序 + 索引小者优先
    order = np.argsort(-biased, axis=1, kind="mergesort")
    idx = order[:, :k]  # 选中的前 k 个专家索引, shape: (T, k)

    # 3. 提取第 (k + 1) 大的有效分数作为每个 token 的“落选最高门槛” a_t
    # 注意：若 k == N，所有专家均被选中，理论上不存在落选者，此处题目隐含 k < N
    runner_up_idx = order[:, k]
    a_t = biased[np.arange(T), runner_up_idx]  # shape: (T,)

    # 4. 计算每位专家在每个 token 上相对于落选门槛的“超额边际 (Margin)”
    # 物理含义：只要 beta_e < margin[t, e]，专家 e 就能击败 a_t 赢得该 token
    margins = scores - a_t[:, None]  # shape: (T, N)

    # 5. 按列（每个专家内部）降序排列边际，取第 (C + 1) 大（即 0-indexed 的第 C 个）
    # 这样设定阈值后，恰好有 C 个 token 的边际严格高于该阈值（不含边界平局时）
    sorted_margins = np.sort(margins, axis=0)[::-1]
    beta_local = sorted_margins[C, :]  # shape: (N,)

    return idx, beta_local


def qb_train(steps: list, k: int, ema: float = 0.0) -> dict:
    """多全局步（Global-batch）训练循环与负载均衡追踪"""
    # 从首个 micro-batch 获取专家总数 N
    N = steps[0][0].shape[1]
    beta = np.zeros(N, dtype=float)

    global_maxvio_hist = []
    micro_maxvio_hist = []

    def calc_maxvio(counts: np.ndarray) -> float:
        mean_c = counts.mean()
        return float(np.max(counts / mean_c - 1.0))

    for global_batch in steps:
        global_counts = np.zeros(N, dtype=float)
        beta_locals = []
        micro_vios = []

        # 遍历全局批次内的所有微批次（均使用当前同一份 beta 进行路由）
        for micro_scores in global_batch:
            idx, b_local = qb_route(micro_scores, beta, k)
            counts = np.bincount(idx.ravel(), minlength=N)

            global_counts += counts
            beta_locals.append(b_local)
            micro_vios.append(calc_maxvio(counts))

        # 记录本步的全局与微批次负载不均衡度
        global_maxvio_hist.append(round(calc_maxvio(global_counts), 4))
        micro_maxvio_hist.append(round(float(np.mean(micro_vios)), 4))

        # 聚合微批次求解出的偏置，进行 EMA 平滑与零均值中心化（防止数值漂移）
        beta_bar = np.mean(beta_locals, axis=0)
        beta = ema * beta + (1.0 - ema) * beta_bar
        beta = beta - np.mean(beta)

    return {
        "global_maxvio": global_maxvio_hist,
        "micro_maxvio": micro_maxvio_hist,
        "beta": np.round(beta, 4).tolist(),
    }