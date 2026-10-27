#!/usr/bin/env python3
"""
生成回归测试用的合成数据。

这三份数据是 `test_all_skills.py` 的输入，也是数值正确性断言
（NUMERIC_CHECKS）的真值来源。**真值已知**，所以测试能验证估计量
本身是否无偏，而不只是"脚本没报错"：

  1. synthetic_panel.csv     200 firm × 8 年，错位处理（DID）
                              真值处理效应 = 0.70
  2. survival_synthetic.csv  800 样本含右删失（Weibull + 指数删失）
                              真值 log HR(it_investment_g) = 0.50
  3. psm_known_dgp.csv       4000 样本，ATT 真值 = 0.50
                              含【字符串分类协变量 x2】—— 正是
                              pandas 3.0 里 dtype 从 object 变 str
                              那个 bug 的触发条件，必须留在回归里

注意：user_data/ 在 .gitignore 里，所以这些 CSV 不进版本库，
改为提交本生成器（固定随机种子，可完全复现）。

用法：python3 make_test_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "user_data"


def make_panel():
    """错位处理的面板数据，真值处理效应 0.70。"""
    rng = np.random.default_rng(20261027)
    n_firm, n_year = 200, 8
    years = list(range(2016, 2016 + n_year))
    firm_fe = rng.normal(0, 1, n_firm)
    # 约 25% 的公司永不采纳（first_adoption_year = 0）
    adopt = rng.choice([0] + years[2:], size=n_firm,
                       p=[0.25] + [0.75 / (n_year - 2)] * (n_year - 2))
    rows = []
    for y in years:
        for f in range(n_firm):
            alpha = firm_fe[f]
            it = rng.normal(0, 1)
            u = 0.6 * it + rng.normal(0, 1)          # 未观测冲击（与 it 相关）
            treated = 1 if (adopt[f] and y >= adopt[f]) else 0
            roa = (0.5 + 0.3 * it + 0.8 * alpha + 0.5 * u
                   + 0.7 * treated + 0.2 * rng.normal(0, 1))
            rows.append({
                "firm_id": f + 1, "year": y, "roa": roa,
                "it_investment_g": it,
                "co_size_ln": np.log(rng.uniform(1, 100)),
                "lev": rng.uniform(0.1, 0.8),
                "age": rng.integers(1, 20),
                "ln_gov_proc": rng.normal(0, 1),
                "first_adoption_year": adopt[f],
                "did_treat": treated,
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "synthetic_panel.csv", index=False)
    print(f"✅ synthetic_panel.csv  {df.shape}  "
          f"处理组占比={df.did_treat.mean():.3f}  真值处理效应=0.70")


def make_survival():
    """含右删失的生存数据，真值 log HR(it_investment_g) = 0.50。"""
    rng = np.random.default_rng(7)
    n = 800
    size = rng.normal(0, 1, n)
    lev = rng.uniform(0.1, 0.8, n)
    it = rng.normal(0, 1, n)
    age = rng.integers(20, 50, n)
    industry = rng.choice(["Tech", "Finance", "Retail", "Energy"], n)
    lam = 0.02 * np.exp(0.5 * it + 0.4 * lev + 0.02 * age)
    T = rng.weibull(1.5, n) / lam          # 真实失效时间
    C = rng.exponential(4.0, n)            # 删失时间
    dur = np.minimum(T, C)
    event = (T <= C).astype(int)
    df = pd.DataFrame({
        "student_id": range(n),
        "survival_years": np.round(dur, 3),
        "failure": event,
        "co_size_ln": np.round(size, 4),
        "lev": np.round(lev, 4),
        "it_investment_g": np.round(it, 4),
        "age": age,
        "industry": industry,
    })
    df.to_csv(OUT / "survival_synthetic.csv", index=False)
    print(f"✅ survival_synthetic.csv  {df.shape}  "
          f"事件率={df.failure.mean():.3f}  真值 log HR=0.50")


def make_psm():
    """PSM 数据，ATT 真值 = 0.50；朴素回归会因选择偏差高估到 ~0.92。"""
    rng = np.random.default_rng(2026)
    n = 4000
    x1 = rng.normal(0, 1, n)                       # 连续协变量
    x2 = rng.choice(["A", "B", "C"], n)            # 字符串分类协变量
    x3 = rng.uniform(0, 1, n)                     # 连续协变量（与处理无关）
    ps = 1 / (1 + np.exp(-(-0.3 + 0.8 * x1 - 0.5 * (x2 == "B"))))
    d = (rng.random(n) < ps).astype(int)
    y = (0.2 + 0.6 * x1 + 0.3 * (x2 == "B") - 0.4 * x3
         + 0.5 * d + rng.normal(0, 1, n))          # 真值 ATT = 0.50
    df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x3": x3, "x2": x2})
    df.to_csv(OUT / "psm_known_dgp.csv", index=False)
    naive = y[d == 1].mean() - y[d == 0].mean()
    print(f"✅ psm_known_dgp.csv  {df.shape}  "
          f"真值 ATT=0.50（朴素回归={naive:.4f}，有偏）")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    make_panel()
    make_survival()
    make_psm()
    print(f"\n全部写入: {OUT}")


if __name__ == "__main__":
    main()
