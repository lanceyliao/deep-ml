import ctypes
import os
import subprocess
import tempfile
import numpy as np


def _row_major_strides(shape):
    """计算 row-major（C 顺序）下每个维度的物理步长。"""
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return strides


def render_reduce(shape, axes, op="sum", name="reduce"):
    """将任意维度、任意归约轴的 reduction 渲染为 C 函数源码。"""
    ndim = len(shape)
    # 兼容负数轴（如 -1）并保持顺序去重
    reduce_axes = sorted({a % ndim for a in axes})
    kept_axes = [i for i in range(ndim) if i not in reduce_axes]

    in_strides = _row_major_strides(shape)
    out_shape = tuple(shape[i] for i in kept_axes)
    out_strides = _row_major_strides(out_shape)

    # 构造扁平化下标表达式：r0 * s0 + r1 * s1 + ...
    flat_in = " + ".join(f"r{i} * {in_strides[i]}" for i in range(ndim)) or "0"
    flat_out = " + ".join(
        f"r{ax} * {out_strides[k]}" for k, ax in enumerate(kept_axes)
    ) or "0"

    # 归约算子的幺元（Identity）与更新规则
    if op == "sum":
        init_val = "0.0f"
        update_expr = f"acc = acc + in[{flat_in}];"
    elif op == "max":
        init_val = "-INFINITY"
        update_expr = f"acc = fmaxf(acc, in[{flat_in}]);"
    else:
        raise ValueError(f"Unsupported op: {op}")

    lines = [f"void {name}(float* restrict out, const float* restrict in) {{"]
    indent = 1

    # 1. 外层循环：遍历保留轴（Kept Axes）——决定“算哪一个输出格子”
    for ax in kept_axes:
        lines.append(
            f"{'  ' * indent}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{"
        )
        indent += 1

    # 2. 初始化标量累加器：每个输出元素只重置一次
    lines.append(f"{'  ' * indent}float acc = {init_val};")

    # 3. 内层循环：遍历归约轴（Reduced Axes）——沿着输入张量“吃掉”数据
    for ax in reduce_axes:
        lines.append(
            f"{'  ' * indent}for (int r{ax} = 0; r{ax} < {shape[ax]}; r{ax}++) {{"
        )
        indent += 1

    # 4. 循环体：执行累加更新
    lines.append(f"{'  ' * indent}{update_expr}")

    # 5. 关闭归约循环
    for _ in reduce_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    # 6. 写回输出：每个输出元素只写一次内存
    lines.append(f"{'  ' * indent}out[{flat_out}] = acc;")

    # 7. 关闭外层循环
    for _ in kept_axes:
        indent -= 1
        lines.append(f"{'  ' * indent}}}")

    lines.append("}")
    return "\n".join(lines)


def run_reduce(shape, axes, x, op="sum"):
    """渲染 C 代码 -> 调用系统编译器生成 .so -> ctypes 加载并执行。"""
    x_arr = np.ascontiguousarray(x, dtype=np.float32)
    ndim = len(shape)
    reduce_set = {a % ndim for a in axes}
    out_shape = tuple(shape[i] for i in range(ndim) if i not in reduce_set)

    # 全轴归约时，np.empty(()) 仍是有效的 0-d 标量数组
    out_arr = np.empty(out_shape, dtype=np.float32)

    c_code = "#include <math.h>\n\n" + render_reduce(shape, axes, op=op, name="reduce")

    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = os.path.join(tmpdir, "kernel.c")
        so_path = os.path.join(tmpdir, "kernel.so")

        with open(src_path, "w") as f:
            f.write(c_code)

        # -O2 开启向量化/循环优化，-shared -fPIC 生成动态链接库
        subprocess.run(
            ["cc", "-O2", "-shared", "-fPIC", "-w", src_path, "-o", so_path, "-lm"],
            check=True,
        )

        lib = ctypes.CDLL(so_path)
        fn = lib.reduce
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = None

        fn(
            out_arr.ctypes.data_as(ctypes.c_void_p),
            x_arr.ctypes.data_as(ctypes.c_void_p),
        )

    return out_arr