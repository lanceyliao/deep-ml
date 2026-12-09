import re
from typing import Dict, List, Union

class CycleError(Exception):
    """自定义异常：用于在深层递归中一旦发现环，立刻穿透返回。"""
    pass

def evaluate(operations: List[List[str]]) -> List[Union[int, str]]:
    # 存储每个单元格的原始定义（整数字符串 或 '='开头的公式）
    cells: Dict[str, str] = {}
    results: List[Union[int, str]] = []

    # 预编译正则：匹配单元格引用（如 AA10）、整数、运算符
    token_pattern = re.compile(r'[A-Z]+\d+|\d+|[+\-*]')

    def eval_cell(cell: str, memo: Dict[str, Union[int, None]]) -> int:
        # 1. 命中当前调用栈（灰色节点）-> 发现环！
        if cell in memo:
            if memo[cell] is None:
                raise CycleError()
            # 2. 已完成计算（黑色节点）-> 记忆化直接返回
            return memo[cell]

        # 未设置的单元格默认为 0
        raw = cells.get(cell, "0")

        # 如果是纯数字字面量
        if not raw.startswith("="):
            val = int(raw)
            memo[cell] = val
            return val

        # 标记为“正在访问（灰色）”
        memo[cell] = None

        # 词法切分：去掉开头的 '='
        tokens = token_pattern.findall(raw[1:])
        val = eval_tokens(tokens, memo)

        # 标记为“已完成（黑色）”并写入结果
        memo[cell] = val
        return val

    def eval_tokens(tokens: List[str], memo: Dict[str, Union[int, None]]) -> int:
        """
        处理 +, -, * 运算符优先级：
        第一遍扫描：先解决所有高优先级的乘法 (*)，将结果压入栈中；
        第二遍扫描：栈中只剩加减法 (+, -)，从左到右累加即可。
        """
        def resolve_operand(tok: str) -> int:
            return int(tok) if tok.isdigit() else eval_cell(tok, memo)

        # 栈中交替存放：数字、'+' 或 '-'
        stack: List[Union[int, str]] = [resolve_operand(tokens[0])]

        i = 1
        while i < len(tokens):
            op = tokens[i]
            right_val = resolve_operand(tokens[i + 1])
            if op == "*":
                # 乘法立即与栈顶数字规约
                stack[-1] = int(stack[-1]) * right_val
            else:
                # 加减法暂存，留待第二遍处理
                stack.append(op)
                stack.append(right_val)
            i += 2

        # 第二遍：顺序计算加减法
        total = int(stack[0])
        for j in range(1, len(stack), 2):
            op = stack[j]
            num = int(stack[j + 1])
            if op == "+":
                total += num
            else:
                total -= num
        return total

    for op_item in operations:
        action = op_item[0]
        if action == "set":
            _, cell, value = op_item
            cells[cell] = value
        elif action == "get":
            _, cell = op_item
            try:
                # 每次 get 拥有独立的 memo，自动隔离历史修改带来的过期缓存
                results.append(eval_cell(cell, {}))
            except CycleError:
                results.append("CYCLE")

    return results