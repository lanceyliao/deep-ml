def classify_llm_phases(
    num_params: int,
    sequence_length: int,
    batch_size: int,
    bytes_per_param: int,
    peak_flops: float,
    peak_bandwidth: float,
) -> dict:
    """
    使用 Roofline 模型分析大语言模型推理中 Prefill 与 Decode 阶段的性能瓶颈。
    """
    # 硬件算力拐点 (Ridge Point): 达到峰值算力所需的最小算术强度 (FLOPs/Byte)
    ridge_point = peak_flops / peak_bandwidth

    def analyze_phase(num_tokens: int) -> dict:
        # 1. 计算总量：每个参数对每个 token 贡献 1 次乘法和 1 次加法 (2 FLOPs)
        total_flops = 2 * num_params * num_tokens

        # 2. 访存总量：假设模型权重在当前阶段仅从显存 (HBM) 加载一次
        memory_bytes = num_params * bytes_per_param

        # 3. 算术强度 (Arithmetic Intensity)：每搬运 1 字节权重能执行多少次浮点运算
        arithmetic_intensity = total_flops / memory_bytes

        # 4. 瓶颈判定与 Roofline 实际性能上限
        if arithmetic_intensity >= ridge_point:
            bottleneck = "compute-bound"
            achieved_flops = peak_flops
        else:
            bottleneck = "memory-bound"
            achieved_flops = arithmetic_intensity * peak_bandwidth

        # 5. 硬件算力利用率百分比
        utilization_percent = (achieved_flops / peak_flops) * 100.0

        return {
            "total_flops": total_flops,
            "memory_bytes": memory_bytes,
            "arithmetic_intensity": round(arithmetic_intensity, 4),
            "bottleneck": bottleneck,
            "achieved_flops": round(achieved_flops, 4),
            "utilization_percent": round(utilization_percent, 4),
        }

    return {
        "ridge_point": round(ridge_point, 4),
        "prefill": analyze_phase(sequence_length),
        "decode": analyze_phase(batch_size),
    }