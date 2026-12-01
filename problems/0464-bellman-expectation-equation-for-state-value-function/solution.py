import numpy as np


def bellman_expectation_value(
    P: np.ndarray,
    R: np.ndarray,
    policy: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    通过直接求解线性方程组 (I - gamma * P_pi) @ V_pi = r_pi，
    精确计算给定随机策略 policy 下的状态价值函数 V^pi。

    约定维度 (n = num_states, m = num_actions):
        P:      (n, m, n) -> P[s, a, s'] = P(s' | s, a)
        R:      (n, m, n) -> R[s, a, s'] = R(s, a, s')
        policy: (n, m)    -> policy[s, a] = pi(a | s)
        gamma:  float     -> [0, 1]
    """
    P = np.asarray(P, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    policy = np.asarray(policy, dtype=np.float64)

    n = P.shape[0]

    # 1. 策略加权转移矩阵 P_pi[s, s'] = sum_a policy[s, a] * P[s, a, s']
    # 注意起点状态 s 与终点状态 s' 用不同字母 (s, k) 区分
    P_pi = np.einsum("sa,sak->sk", policy, P)

    # 2. 策略加权即时期望奖励 r_pi[s] = sum_a policy[s, a] * sum_{s'} P[s, a, s'] * R[s, a, s']
    r_pi = np.einsum("sa,sak,sak->s", policy, P, R)

    # 3. 求解 (I - gamma * P_pi) @ V_pi = r_pi
    A = np.eye(n, dtype=np.float64) - gamma * P_pi
    V_pi = np.linalg.solve(A, r_pi)

    return V_pi