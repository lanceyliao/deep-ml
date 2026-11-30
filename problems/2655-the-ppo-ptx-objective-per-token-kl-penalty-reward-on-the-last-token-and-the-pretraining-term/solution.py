import numpy as np


def token_rewards(
    score: float,
    logp_rl: list[float],
    logp_sft: list[float],
    beta: float = 0.02,
) -> list[float]:
    """计算单条回复的逐 Token 奖励：每个 Token 承担 KL 惩罚，最后一个 Token 额外获得奖励模型打分。"""
    rl_arr = np.asarray(logp_rl, dtype=np.float64)
    sft_arr = np.asarray(logp_sft, dtype=np.float64)

    # 1. 逐 Token 计算 KL 惩罚项: -beta * log(pi_RL / pi_SFT)
    rewards = -beta * (rl_arr - sft_arr)

    # 2. 奖励模型只在完整回复结束时给出标量评价，挂载到最后一个 Token 上
    rewards[-1] += score

    return [round(float(r), 6) for r in rewards]


def ppo_ptx_objective(
    scores: list[float],
    logp_rl: list[list[float]],
    logp_sft: list[list[float]],
    pretrain_logp: list[list[float]],
    beta: float = 0.02,
    gamma: float = 27.8,
) -> dict[str, float]:
    """计算 PPO-ptx 的三项核心指标及总目标函数值（基于未舍入的精确值相加）。"""
    # 1. 计算每条 Episode 的序列级 log-ratio（注意：序列的对数概率等于各 Token 对数概率之和，而非均值）
    log_ratios = [
        float(np.sum(rl) - np.sum(sft))
        for rl, sft in zip(logp_rl, logp_sft)
    ]
    mean_log_ratio = float(np.mean(log_ratios))

    # 2. RL 项：E[ r_theta(x, y) - beta * log(pi_RL(y|x) / pi_SFT(y|x)) ]
    rl_values = [s - beta * lr for s, lr in zip(scores, log_ratios)]
    rl_term = float(np.mean(rl_values))

    # 3. 预训练项 (PTX)：E[ log pi_RL(x) ]，若无预训练序列则退化为标准 PPO (0.0)
    if pretrain_logp:
        ptx_term = float(np.mean([np.sum(seq) for seq in pretrain_logp]))
    else:
        ptx_term = 0.0

    # 4. 联合目标函数（使用未舍入的精确中间值计算）
    objective = rl_term + gamma * ptx_term

    return {
        "mean_log_ratio": round(mean_log_ratio, 4),
        "rl_term": round(rl_term, 4),
        "ptx_term": round(ptx_term, 4),
        "objective": round(objective, 4),
    }


def rlhf_settings(iteration: int, n_episodes: int = 256000) -> dict[str, int | float]:
    """返回 InstructGPT 论文中的 RLHF 超参数配置及当前迭代步的学习率缩放比例。"""
    batch = 512
    minibatch = 64
    minibatches = batch // minibatch          # 8
    inner_epochs = 1
    iterations = n_episodes // batch          # 500 (默认 256k episodes)
    gradient_steps = iterations * minibatches * inner_epochs

    pretrain_ratio = 8
    pretrain_per_minibatch = minibatch * pretrain_ratio  # 512
    pretrain_total = n_episodes * pretrain_ratio         # 2,048,000

    # 学习率在前 10 个 iteration 从 0.1 线性预热至 1.0，之后保持恒定
    if iteration < 10:
        lr_scale = 0.1 + 0.9 * (iteration / 10.0)
    else:
        lr_scale = 1.0

    return {
        "batch": batch,
        "minibatch": minibatch,
        "minibatches": minibatches,
        "inner_epochs": inner_epochs,
        "iterations": iterations,
        "gradient_steps": gradient_steps,
        "beta": 0.02,
        "gamma": 27.8,
        "clip": 0.2,
        "ema_decay": 0.992,
        "pretrain_per_minibatch": pretrain_per_minibatch,
        "pretrain_total": pretrain_total,
        "lr_scale": round(lr_scale, 10),
    }


def ema_update(
    ema: list[float],
    params: list[float],
    decay: float = 0.992,
) -> list[float]:
    """执行一步指数移动平均 (EMA) 权重更新：ema_new = decay * ema + (1 - decay) * params。"""
    ema_arr = np.asarray(ema, dtype=np.float64)
    params_arr = np.asarray(params, dtype=np.float64)
    updated = decay * ema_arr + (1.0 - decay) * params_arr
    return [round(float(w), 6) for w in updated]