import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss of a square matrix."""
    F = np.asarray(F, dtype=np.float64)

    # 1. 严格校验：必须是非空二维方阵
    if F.ndim != 2 or F.shape[0] == 0 or F.shape[0] != F.shape[1]:
        raise ValueError("F must be a non-empty square 2D matrix.")

    # 2. Log-Sum-Exp 数值稳定化：按行减去最大值，消除 exp 溢出
    row_max = np.max(F, axis=1, keepdims=True)
    log_sum_exp = row_max.squeeze(axis=1) + np.log(
        np.sum(np.exp(F - row_max), axis=1)
    )

    # 3. 每行损失 = log(分母) - 对角线正样本得分
    per_row = log_sum_exp - np.diag(F)
    loss = float(np.sum(per_row))

    return loss, per_row