#!/usr/bin/env python3
"""
Survival Analysis: Cox 比例风险模型 + Kaplan-Meier 生存曲线估计

Usage:
    python survival_analysis.py --data <path> --duration <var> --event <var>
                                --covariates <var1> [var2 ...]
                                [--strata <var>]
                                --output_pickle <path>
                                [--output_plot <path.png>]

依赖:
    pandas, numpy, scipy, statsmodels (Cox PH: statsmodels.duration.hazard_regression.PHReg)
    matplotlib (可选，仅用于绘制 KM 曲线；缺失时自动跳过)

说明:
    - Kaplan-Meier 估计、Nelson-Aalen 累积风险、Log-rank 检验、Schoenfeld 残差
      PH 假设检验均为本脚本自行实现，不依赖 lifelines。
"""

import sys
import pickle
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def load_data(data_path):
    """读取数据文件，自动识别 .csv/.dta/.xlsx 格式。"""
    suffix = Path(data_path).suffix.lower()
    if suffix == ".dta":
        return pd.read_stata(data_path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(data_path)
    return pd.read_csv(data_path)


def fmt_p(p):
    """p 值格式化。"""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "N/A"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def stars(p):
    """显著性星号。"""
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def build_design(df, covariates):
    """
    构造协变量设计矩阵。
    数值型变量直接使用；非数值型变量自动展开为虚拟变量。
    返回 (X, 展开说明列表)
    """
    notes = []
    data = {}
    for cov in covariates:
        if cov not in df.columns:
            raise ValueError(
                f"协变量 '{cov}' 不存在于数据中。可用变量: {list(df.columns)}"
            )
        s = df[cov]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if is_num:
            data[cov] = s.astype(float)
        else:
            dummies = pd.get_dummies(
                s.astype(str), prefix=cov, drop_first=True, dtype=float
            )
            if dummies.shape[1] == 0:
                raise ValueError(f"分类协变量 '{cov}' 无法构造有效虚拟变量")
            for col in dummies.columns:
                data[col] = dummies[col]
            notes.append(
                f"{cov}（分类变量，已展开为 {dummies.shape[1]} 个虚拟变量："
                f"{', '.join(dummies.columns)}）"
            )
    X = pd.DataFrame(data, index=df.index)
    return X, notes


# ---------------------------------------------------------------------------
# Cox 比例风险模型（statsmodels PHReg）
# ---------------------------------------------------------------------------

def fit_cox(df, duration_col, event_col, covariates):
    """拟合 Cox PH 模型，返回 (results, X, 协变量展开说明)。"""
    from statsmodels.duration.hazard_regression import PHReg

    X, notes = build_design(df, covariates)

    work = pd.DataFrame(
        {
            "_duration": df[duration_col].astype(float),
            "_event": df[event_col].astype(float),
        }
    )
    work = pd.concat([work, X], axis=1)
    work = work.replace([np.inf, -np.inf], np.nan).dropna()

    if (work["_duration"] <= 0).any():
        n_bad = int((work["_duration"] <= 0).sum())
        work = work[work["_duration"] > 0]
        print(f"⚠️ [数据清理] 剔除 {n_bad} 条生存时间 <= 0 的观测")

    if work.empty:
        raise ValueError("清洗后没有可用的观测值")

    events = work["_event"].astype(int)
    if not set(events.unique()).issubset({0, 1}):
        raise ValueError("事件指示变量必须为 0/1（1=发生事件，0=右删失）")
    if events.sum() == 0:
        raise ValueError("样本中没有任何事件发生（event 全为 0），无法估计 Cox 模型")

    model = PHReg(
        endog=work["_duration"].values,
        exog=work[X.columns].values,
        status=events.values,
        ties="efron",
    )
    results = model.fit()
    return results, work, notes


def cox_pseudo_r2(work, X_cols, ll_full):
    """
    Cox-Snell 伪 R²:  R² = 1 - exp(-2 * (ll_full - ll_null) / n)
    ll_null 来自仅含截距的空模型。若空模型不可用则返回 None。
    """
    from statsmodels.duration.hazard_regression import PHReg

    try:
        n = len(work)
        null_model = PHReg(
            endog=work["_duration"].values,
            exog=np.ones((n, 1), dtype=float),
            status=work["_event"].values,
            ties="efron",
        )
        null_res = null_model.fit()
        ll_null = float(null_res.llf)
        if not np.isfinite(ll_null) or not np.isfinite(ll_full):
            return None
        r2 = 1.0 - np.exp(-2.0 * (float(ll_full) - ll_null) / n)
        return float(r2)
    except Exception:
        return None


def cox_table(results, X_cols):
    """从 PHReg 结果中抽取系数/标准误/p 值/风险比。"""
    params = np.asarray(results.params, dtype=float)
    bse = np.asarray(results.bse, dtype=float)
    pvals = np.asarray(results.pvalues, dtype=float)

    z = 1.959963984540054  # 95% 置信区间
    out = []
    for i, name in enumerate(X_cols):
        beta = float(params[i])
        se = float(bse[i])
        p = float(pvals[i])
        out.append(
            {
                "var": name,
                "log_hr": beta,
                "se": se,
                "p": p,
                "hr": float(np.exp(beta)),
                "ci_low": float(np.exp(beta - z * se)),
                "ci_high": float(np.exp(beta + z * se)),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Schoenfeld 残差 + Grambsch-Therneau (rho) 比例风险假设检验
# ---------------------------------------------------------------------------

def schoenfeld_ph_test(duration, event, X, X_cols, beta=None):
    """
    自行计算 Schoenfeld 残差并做 Grambsch-Therneau rho 检验。

    对每个事件时间 t:
        风险集 R(t) = {i : T_i >= t}
        加权风险集均值 x_bar_jk(beta) = Σ_{R(t)} x_ik w_i / Σ_{R(t)} w_i,  w_i = exp(beta'x_i)
        Schoenfeld 残差 r_jk = Σ_{i: T_i = t, 事件} (x_ik - x_bar_jk(beta))
    然后用 Spearman 秩相关衡量残差与事件时间的秩相关 rho,
    检验统计量 chi2 = (m - 1) * rho^2 ~ chi2(1)，m 为事件时间个数。
    """
    from scipy import stats as sps

    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=float)
    X = np.asarray(X, dtype=float)

    event_times = np.unique(duration[event == 1])
    n_events = int((event == 1).sum())

    # 风险集权重 w_i = exp(beta'x_i)（使用拟合系数；无系数时退化为等权）
    if beta is None:
        weights = np.ones(len(duration), dtype=float)
    else:
        beta = np.asarray(beta, dtype=float)
        lin = X @ beta
        lin = lin - np.max(lin)
        weights = np.exp(lin)

    per_var = []
    global_chi2 = 0.0
    ok_global = True

    if n_events < 3:
        return {
            "available": False,
            "reason": f"事件数过少 (n={n_events})，无法进行 Schoenfeld 残差检验",
            "per_variable": [],
        }

    for k, name in enumerate(X_cols):
        scaled_resid = []
        resid_times = []
        for t in event_times:
            risk = duration >= t
            n_risk = int(risk.sum())
            if n_risk <= 0:
                continue
            deaths = (duration == t) & (event == 1)
            d = int(deaths.sum())
            if d == 0:
                continue
            w_risk = weights[risk]
            w_sum = w_risk.sum()
            if w_sum <= 0:
                continue
            # 加权风险集均值（标准 Schoenfeld 残差定义）
            mean_risk = float((w_risk * X[risk, k]).sum() / w_sum)
            mean_death = X[deaths, k].mean()
            # 事件时间 t 上的 Schoenfeld 残差（Grambsch-Therneau 定义）
            scaled_resid.append(float(d * (mean_death - mean_risk)))
            resid_times.append(float(t))

        if len(scaled_resid) < 3:
            per_var.append(
                {
                    "var": name,
                    "rho": float("nan"),
                    "chi2": float("nan"),
                    "p": float("nan"),
                    "note": "有效事件过少，跳过",
                }
            )
            ok_global = False
            continue

        scaled_resid = np.asarray(scaled_resid, dtype=float)
        resid_times = np.asarray(resid_times, dtype=float)

        try:
            rho = float(sps.spearmanr(resid_times, scaled_resid).statistic)
        except Exception:
            rho = float("nan")

        if np.isnan(rho):
            per_var.append(
                {
                    "var": name,
                    "rho": float("nan"),
                    "chi2": float("nan"),
                    "p": float("nan"),
                    "note": "残差无变异，无法计算秩相关",
                }
            )
            ok_global = False
            continue

        chi2 = (len(scaled_resid) - 1) * rho ** 2
        p = float(sps.chi2.sf(chi2, 1))
        global_chi2 += chi2
        per_var.append(
            {
                "var": name,
                "rho": rho,
                "chi2": float(chi2),
                "p": p,
                "note": "",
            }
        )

    n_valid = sum(1 for v in per_var if not np.isnan(v.get("chi2", float("nan"))))
    global_p = (
        float(sps.chi2.sf(global_chi2, n_valid)) if n_valid > 0 else float("nan")
    )

    return {
        "available": ok_global and n_valid > 0,
        "reason": "" if ok_global else "部分变量无法计算，已忽略",
        "per_variable": per_var,
        "global_chi2": float(global_chi2),
        "global_df": n_valid,
        "global_p": global_p,
        "n_events": n_events,
    }


# ---------------------------------------------------------------------------
# Kaplan-Meier 估计 + Nelson-Aalen + Log-rank 检验
# ---------------------------------------------------------------------------

def kaplan_meier(duration, event):
    """
    Kaplan-Meier 生存函数估计。

    返回 dict: times, surv, n_risk, n_event, cumhaz, median, n, n_events, n_censored
    """
    duration = np.asarray(duration, dtype=float)
    event = np.asarray(event, dtype=float)

    order = np.argsort(duration, kind="mergesort")
    d_sorted = duration[order]
    e_sorted = event[order]

    times = np.unique(d_sorted[e_sorted == 1])

    surv = 1.0
    cumhaz = 0.0
    out_t, out_s, out_h, out_n, out_d = [], [], [], [], []
    for t in times:
        n_risk = int((d_sorted >= t).sum())
        d_t = int(((d_sorted == t) & (e_sorted == 1)).sum())
        if n_risk <= 0:
            continue
        surv *= 1.0 - d_t / n_risk
        cumhaz += d_t / n_risk
        out_t.append(float(t))
        out_s.append(float(surv))
        out_h.append(float(cumhaz))
        out_n.append(n_risk)
        out_d.append(d_t)

    median = None
    for t, s in zip(out_t, out_s):
        if s <= 0.5:
            median = t
            break

    return {
        "times": np.array(out_t),
        "surv": np.array(out_s),
        "cumhaz": np.array(out_h),
        "n_risk": np.array(out_n),
        "n_event": np.array(out_d),
        "median": median,
        "n": int(len(duration)),
        "n_events": int((event == 1).sum()),
        "n_censored": int((event == 0).sum()),
        "max_followup": float(np.max(duration)) if len(duration) else float("nan"),
    }


def logrank_test(groups):
    """
    Log-rank 检验（多组）。

    groups: list of dict(duration=..., event=...)
    返回 chi2, df, p, 逐组 O/E
    """
    from scipy import stats as sps

    g = len(groups)
    if g < 2:
        return {"chi2": float("nan"), "df": 0, "p": float("nan"), "observed": [], "expected": []}

    all_times = np.unique(
        np.concatenate([gr["duration"][gr["event"] == 1] for gr in groups])
    )

    O = np.zeros(g)
    E = np.zeros(g)
    V = np.zeros(g)

    for t in all_times:
        n_risk = np.array(
            [float((gr["duration"] >= t).sum()) for gr in groups], dtype=float
        )
        d = np.array(
            [
                float(((gr["duration"] == t) & (gr["event"] == 1)).sum())
                for gr in groups
            ],
            dtype=float,
        )
        n_tot = n_risk.sum()
        d_tot = d.sum()
        if n_tot <= 0 or d_tot <= 0:
            continue
        O += d
        E += d_tot * (n_risk / n_tot)
        denom = n_tot - 1
        if denom <= 0:
            continue
        factor = d_tot * (n_tot - d_tot) / denom
        V += (n_risk / n_tot) * (1.0 - n_risk / n_tot) * factor

    V = np.where(V <= 0, np.nan, V)
    with np.errstate(invalid="ignore"):
        chi2 = float(np.nansum((O - E) ** 2 / V))
    df = g - 1
    p = float(sps.chi2.sf(chi2, df)) if not np.isnan(chi2) else float("nan")
    return {
        "chi2": chi2,
        "df": df,
        "p": p,
        "observed": O.tolist(),
        "expected": E.tolist(),
    }


# ---------------------------------------------------------------------------
# 绘图（matplotlib 可选）
# ---------------------------------------------------------------------------

def make_km_plot(km_results, labels, output_plot, title):
    """绘制 KM 生存曲线；matplotlib 缺失时优雅跳过。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(
            f"⚠️ [绘图跳过] 未安装 matplotlib（{exc.__class__.__name__}），"
            f"已跳过 KM 曲线图输出。安装方法: pip install matplotlib"
        )
        return None

    try:
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, km in zip(labels, km_results):
            times = np.concatenate([[0.0], km["times"]])
            surv = np.concatenate([[1.0], km["surv"]])
            ax.step(times, surv, where="post", label=label, linewidth=1.8)
        ax.set_xlabel("生存时间")
        ax.set_ylabel("生存概率 S(t)")
        ax.set_title(title or "Kaplan-Meier 生存曲线")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
        out_dir = Path(output_plot).parent
        if str(out_dir):
            out_dir.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output_plot, dpi=150)
        plt.close(fig)
        print(f"✅ [KM曲线图已保存] {output_plot}")
        return output_plot
    except Exception as exc:
        print(f"⚠️ [绘图失败] 生成 KM 曲线图时出错: {exc}")
        return None


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def run_survival_analysis(args):
    # ---------------- 数据读取与校验 ----------------
    try:
        df = load_data(args.data)
    except Exception as exc:
        print(f"❌ [数据读取失败] {exc}")
        sys.exit(1)

    print(f"\n{'=' * 64}")
    print("📉 生存分析 (Cox 比例风险模型 + Kaplan-Meier 估计)")
    print(f"{'=' * 64}\n")

    if args.duration not in df.columns:
        print(f"❌ [变量错误] 生存时间变量 '{args.duration}' 不存在。可用变量: {list(df.columns)}")
        sys.exit(1)
    if args.event not in df.columns:
        print(f"❌ [变量错误] 事件指示变量 '{args.event}' 不存在。可用变量: {list(df.columns)}")
        sys.exit(1)
    if args.strata and args.strata not in df.columns:
        print(f"❌ [变量错误] 分层变量 '{args.strata}' 不存在。可用变量: {list(df.columns)}")
        sys.exit(1)

    n_raw = len(df)
    required = [args.duration, args.event] + list(args.covariates)
    missing = {
        v: int(df[v].isna().sum())
        for v in required
        if v in df.columns and df[v].isna().sum() > 0
    }
    df_clean = df.dropna(subset=[v for v in required if v in df.columns]).copy()
    if missing:
        print("⚠️ [缺失值警告]")
        for v, n in missing.items():
            print(f"   - {v}: {n:,} ({n / n_raw * 100:.1f}%)")
    print(f"📋 [样本概况] 原始观测 {n_raw:,} 条 → 有效观测 {len(df_clean):,} 条")

    # ---------------- Cox 模型 ----------------
    try:
        results, work, notes = fit_cox(
            df_clean, args.duration, args.event, args.covariates
        )
    except Exception as exc:
        print(f"❌ [Cox 估计失败] {exc}")
        sys.exit(1)

    X_cols = list(work.columns[2:])
    coef_table = cox_table(results, X_cols)

    n_obs = int(len(work))
    n_events = int((work["_event"] == 1).sum())
    n_censored = n_obs - n_events

    ll_full = float(getattr(results, "llf", float("nan")))
    pseudo_r2 = cox_pseudo_r2(work, X_cols, ll_full)
    wald_chi2_global = float(
        np.sum(
            [
                (row["log_hr"] / row["se"]) ** 2
                for row in cox_table(results, X_cols)
                if row["se"] > 0
            ]
        )
    )

    print(f"\n📈 [Cox 估计中]")
    print(f"   - 生存时间变量: {args.duration}")
    print(f"   - 事件指示变量: {args.event}（事件数 {n_events:,}，删失数 {n_censored:,}）")
    print(f"   - 协变量: {', '.join(X_cols)}")
    for note in notes:
        print(f"   - {note}")

    print(f"\n{'=' * 64}")
    print("📉 [Cox 比例风险回归结果]")
    print(f"{'=' * 64}\n")
    print("| 变量 | HR（风险比） | 95% CI | P值 | 显著性 |")
    print("|------|-------------|--------|-----|--------|")
    for row in coef_table:
        print(
            f"| {row['var']} | {row['hr']:.3f} | "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] | "
            f"{fmt_p(row['p'])} | {stars(row['p'])} |"
        )

    # 解读
    print("\n解读：")
    for row in coef_table:
        var = row["var"]
        pct = (1 - row["hr"]) * 100
        direction = "降低" if row["hr"] < 1 else "升高"
        if abs(pct) < 0.05:
            print(f"   - {var}：风险比 HR = {row['hr']:.3f}，效应接近于零。")
        else:
            print(
                f"   - {var}：协变量每增加 1 个单位，事件风险{direction}约 "
                f"{abs(pct):.1f}%（HR = {row['hr']:.3f}, p = {fmt_p(row['p'])}）。"
            )

    # ---------------- PH 假设检验 ----------------
    print(f"\n{'=' * 64}")
    print("📉 [比例风险假设检验 — Schoenfeld 残差法]")
    print(f"{'=' * 64}\n")

    ph = None
    try:
        ph = schoenfeld_ph_test(
            work["_duration"].values,
            work["_event"].values,
            work[X_cols].values,
            X_cols,
            beta=np.asarray(results.params, dtype=float),
        )
    except Exception as exc:
        ph = {"available": False, "reason": f"计算过程出错: {exc}", "per_variable": []}

    if not ph.get("available"):
        print(f"⚠️ [跳过 PH 检验] {ph.get('reason', '未知原因')}")
        print("   说明：未获得可用的 Schoenfeld 残差，无法判断比例风险假设是否成立。")
    else:
        print("| 变量 | rho | chi2 | P值 | 结论 |")
        print("|------|------|------|-----|------|")
        for item in ph["per_variable"]:
            if np.isnan(item.get("chi2", float("nan"))):
                print(f"| {item['var']} | - | - | - | ⚠️ 无法计算 |")
                continue
            verdict = "✅ 通过" if item["p"] > 0.05 else "❌ 违反"
            print(
                f"| {item['var']} | {item['rho']:.3f} | {item['chi2']:.2f} | "
                f"{fmt_p(item['p'])} | {verdict} |"
            )
        g_p = ph.get("global_p", float("nan"))
        g_verdict = "✅ 整体通过" if (not np.isnan(g_p) and g_p > 0.05) else "❌ 整体存在违反"
        print(
            f"| GLOBAL |  | {ph.get('global_chi2', float('nan')):.2f} | "
            f"{fmt_p(g_p)} | {g_verdict} |"
        )
        if not np.isnan(g_p) and g_p <= 0.05:
            print(
                "\n⚠️ [PH假设违反] 比例风险假设不成立，建议考虑分层 Cox、"
                "时变协变量或 RMST 等稳健方法。"
            )
        else:
            print("\n✅ [PH假设通过] 比例风险假设成立，Cox 模型结果可解释。")

    # ---------------- Kaplan-Meier 分组比较 ----------------
    print(f"\n{'=' * 64}")
    print("📉 [Kaplan-Meier 分组比较 — Log-rank 检验]")
    print(f"{'=' * 64}\n")

    km_results = []
    km_labels = []
    logrank = None

    if args.strata:
        grp_series = df_clean[args.strata]
        if grp_series.nunique(dropna=True) < 2:
            print(f"⚠️ [分组无效] 分层变量 '{args.strata}' 只有一个取值，无法进行分组比较。")
        else:
            groups = list(grp_series.value_counts().index)
            groups = sorted(groups, key=lambda g: str(g))
            binary = len(groups) == 2
            for g in groups:
                mask = (grp_series == g).values
                km = kaplan_meier(
                    df_clean.loc[mask, args.duration].values,
                    df_clean.loc[mask, args.event].values,
                )
                label = f"{g}"
                if binary:
                    try:
                        if float(g) == 1.0:
                            label = f"高组 ({args.strata}=1)"
                        elif float(g) == 0.0:
                            label = f"低组 ({args.strata}=0)"
                    except (TypeError, ValueError):
                        pass
                km_results.append(km)
                km_labels.append(label)

            print(f"分组变量: {args.strata}（{len(groups)} 组）")
            for label, km in zip(km_labels, km_results):
                med = km["median"]
                med_txt = f"{med:.2f}" if med is not None else "未达到中位数"
                print(
                    f"- {label}：N = {km['n']:,}（事件 {km['n_events']:,} / "
                    f"删失 {km['n_censored']:,}），中位生存期: {med_txt}"
                )

            logrank = logrank_test(
                [
                    {
                        "duration": df_clean.loc[(grp_series == g).values, args.duration].values,
                        "event": df_clean.loc[(grp_series == g).values, args.event].values,
                    }
                    for g in groups
                ]
            )
            print(f"- Log-rank 统计量: {logrank['chi2']:.4f}")
            print(f"- 自由度: {logrank['df']}")
            print(f"- P 值: {fmt_p(logrank['p'])}")

            if not np.isnan(logrank["p"]) and logrank["p"] < 0.05:
                best = max(
                    zip(km_labels, km_results),
                    key=lambda kv: (
                        kv[1]["median"] if kv[1]["median"] is not None else float("inf")
                    ),
                )
                print(
                    f"\n✅ [分组差异显著] {best[0]} 的生存时间显著长于其他组 "
                    f"(p = {fmt_p(logrank['p'])})"
                )
            else:
                print(f"\n✅ [分组差异不显著] 各组生存曲线无统计学差异 (p = {fmt_p(logrank['p'])})")

            # Nelson-Aalen 累积风险
            print(f"\n📉 [Nelson-Aalen 累积风险估计]")
            for label, km in zip(km_labels, km_results):
                if len(km["cumhaz"]):
                    print(
                        f"- {label}：H(t={km['max_followup']:.2f}) = "
                        f"{km['cumhaz'][-1]:.4f}，S(t) = {km['surv'][-1]:.4f}"
                    )
                else:
                    print(f"- {label}：无可用事件时间")
    else:
        print("ℹ️ [提示] 未提供 --strata，跳过 KM 分组比较与 Log-rank 检验。")
        km = kaplan_meier(
            df_clean[args.duration].values, df_clean[args.event].values
        )
        km_results = [km]
        km_labels = ["全样本"]
        med = km["median"]
        print(
            f"- 全样本：中位生存期: {f'{med:.2f}' if med is not None else '未达到中位数'}"
            f"（N = {km['n']:,}，事件 {km['n_events']:,}，删失 {km['n_censored']:,}）"
        )

    # ---------------- 绘图 ----------------
    if args.output_plot:
        title = (
            f"Kaplan-Meier 生存曲线（按 {args.strata} 分组）"
            if args.strata
            else "Kaplan-Meier 生存曲线"
        )
        make_km_plot(km_results, km_labels, args.output_plot, title)

    # ---------------- 保存 pickle ----------------
    params = {row["var"]: float(row["log_hr"]) for row in coef_table}
    std_errors = {row["var"]: float(row["se"]) for row in coef_table}
    pvalues = {row["var"]: float(row["p"]) for row in coef_table}
    hazard_ratios = {row["var"]: float(row["hr"]) for row in coef_table}

    # results 必须是纯 dict（不得放入自定义类实例，否则 pickle 反序列化会失败）。
    # 键名与 SKILL.md 约定一致；额外提供 "coefficients" 别名供 stargazer-exporter
    # 的表格生成函数使用。
    results_payload = {
        "params": params,
        "coefficients": dict(params),
        "std_errors": std_errors,
        "pvalues": pvalues,
        "n_obs": n_obs,
        "r_squared": pseudo_r2,
        "f_statistic": wald_chi2_global,
    }

    payload = {
        "results": results_payload,
        "model": "Cox Proportional Hazards (statsmodels PHReg, Efron ties)",
        "duration": args.duration,
        "event": args.event,
        "covariates": list(X_cols),
        "strata": args.strata,
        "n_obs": n_obs,
        "n_events": n_events,
        "n_censored": n_censored,
        "hazard_ratios": hazard_ratios,
        "hr_ci_lower": {row["var"]: float(row["ci_low"]) for row in coef_table},
        "hr_ci_upper": {row["var"]: float(row["ci_high"]) for row in coef_table},
        "wald_chi2": {
            row["var"]: float((row["log_hr"] / row["se"]) ** 2)
            for row in coef_table
            if row["se"] > 0
        },
        "wald_chi2_global": wald_chi2_global,
        "log_likelihood": ll_full,
        "pseudo_r_squared": pseudo_r2,
        "ph_test": ph,
        "km": {
            "labels": km_labels,
            "groups": [
                {
                    "label": label,
                    "median": (float(k["median"]) if k["median"] is not None else None),
                    "n": int(k["n"]),
                    "n_events": int(k["n_events"]),
                    "n_censored": int(k["n_censored"]),
                    "times": k["times"].tolist(),
                    "survival": k["surv"].tolist(),
                    "cumhaz": k["cumhaz"].tolist(),
                }
                for label, k in zip(km_labels, km_results)
            ],
        },
        "logrank": logrank,
        "output_plot": args.output_plot,
    }

    out_path = Path(args.output_pickle)
    if str(out_path.parent):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    summary = {
        "n_obs": n_obs,
        "n_events": n_events,
        "n_censored": n_censored,
        "params": params,
        "std_errors": std_errors,
        "pvalues": pvalues,
        "hazard_ratios": hazard_ratios,
        "ph_global_p": (ph.get("global_p") if ph else None),
        "pseudo_r_squared": pseudo_r2,
        "wald_chi2_global": wald_chi2_global,
        "logrank_chi2": (logrank["chi2"] if logrank else None),
        "logrank_p": (logrank["p"] if logrank else None),
        "output_pickle": str(out_path),
    }
    return summary



def _flat_names(values):
    """把 '--x "a b c"'（单个含空格的字符串）展平成 ['a', 'b', 'c']。

    argparse 的 nargs="+" 收到单个带空格的字符串时不会拆分，
    会把 "a b c" 当成一个列名 —— 后续 df[['a b c']] 直接 KeyError。
    Web UI 面板与 LLM 常把变量列表写成带引号的单个字符串，故做兼容。
    """
    out = []
    for v in (values or []):
        if isinstance(v, str) and (' ' in v or '\t' in v):
            out.extend([x for x in v.split() if x])
        else:
            out.append(v)
    return out

def main():
    parser = argparse.ArgumentParser(
        description="Survival Analysis: Cox PH regression + Kaplan-Meier estimation"
    )
    parser.add_argument("--data", required=True, help="数据文件路径 (.csv/.dta/.xlsx)")
    parser.add_argument("--duration", required=True, help="生存时间变量")
    parser.add_argument("--event", required=True, help="事件指示变量 (1=发生, 0=删失)")
    parser.add_argument("--covariates", required=True, nargs="+", help="协变量列表（空格分隔）")
    parser.add_argument("--strata", default=None, help="分层/分组变量（用于 KM 曲线与 Log-rank）")
    parser.add_argument("--output_pickle", required=True, help="输出 pickle 路径")
    parser.add_argument("--output_plot", default=None, help="KM 曲线图输出路径 (.png)")

    args = parser.parse_args()
    args.covariates = _flat_names(args.covariates)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = run_survival_analysis(args)

    print(f"\n📋 [分析摘要]")
    print(f"   - 有效样本量: N = {summary['n_obs']:,}")
    print(f"   - 事件数: {summary['n_events']:,} | 删失数: {summary['n_censored']:,}")
    print(f"   - PH 假设全局 p 值: {fmt_p(summary['ph_global_p'])}")
    print(f"   - Cox-Snell 伪 R²: {summary['pseudo_r_squared']:.4f}")
    print(f"   - 全局 Wald chi²: {summary['wald_chi2_global']:.4f}")
    if summary["logrank_chi2"] is not None:
        print(
            f"   - Log-rank: chi2 = {summary['logrank_chi2']:.4f}, "
            f"p = {fmt_p(summary['logrank_p'])}"
        )
    print(f"✅ [结果已保存] {summary['output_pickle']}")

    return summary


if __name__ == "__main__":
    main()
