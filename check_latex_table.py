#!/usr/bin/env python3
r"""
校验 stargazer 生成的 LaTeX tabular 结构是否正确。

背景：表格生成器曾经在单元格内部塞了 `\\` 和换行，导致每一行的 `&`
数量与 tabular 声明的列数对不上。LaTeX 遇到这种表会直接报
"Extra alignment tab has been changed to \cr" —— 表格根本编译不过，
但脚本退出码是 0，看起来一切正常。

这个校验器按 LaTeX 的真实规则数每行的单元格数：
  · 普通单元格：按 `&` 切分
  · \\multicolumn{n}{..}{..}：占 n 列
  · 忽略以 \\ 开头的命令行（\\hline、\\cline 等）

用法：python3 check_latex_table.py <table.tex>
"""
import re
import sys


def count_cells(line: str) -> int:
    """返回一行实际占用的列数。"""
    # 先把 \multicolumn{n}{c}{内容} 替换成 n 个占位单元格
    def mc_repl(m):
        return "&".join([""] * int(m.group(1))) + " "
    line = re.sub(r"\\multicolumn\{(\d+)\}", mc_repl, line)
    # 去掉行尾的 \\
    line = re.sub(r"\\\\\s*$", "", line)
    return len(line.split("&"))


def main():
    if len(sys.argv) < 2:
        print("用法: python3 check_latex_table.py <table.tex>")
        return 2
    path = sys.argv[1]
    txt = open(path, encoding="utf-8").read()

    m = re.search(r"\\begin\{tabular\}\{([^}]*)\}", txt)
    if not m:
        print("❌ 未找到 tabular 环境")
        return 1
    spec = m.group(1)
    n_cols = len(re.findall(r"[lcr]", spec))
    print(f"列定义: {spec}  → {n_cols} 列")

    end = txt.find(r"\end{tabular}")
    body = txt[m.end():end]

    bad = 0
    for i, line in enumerate(body.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        # 纯命令行（hline / cline / multicolumn 开头）跳过
        if re.match(r"^\\[a-zA-Z]+", s) and "&" not in s:
            continue
        if not s.endswith(r"\\"):
            continue
        n = count_cells(s)
        if n != n_cols:
            print(f"  ❌ 第 {i} 行: {n} 个单元格（应为 {n_cols}）: {s[:90]}")
            bad += 1

    if bad:
        print(f"\n❌ {bad} 行结构错误 —— LaTeX 会编译失败")
        return 1
    print("\n✅ 结构正确，每行列数一致，LaTeX 可编译")
    return 0


if __name__ == "__main__":
    sys.exit(main())
