#!/usr/bin/env python3
"""
Difference-in-Discontinuities: Regression Discontinuity Design (RDD)

支持：
  - 清晰断点 (Sharp RDD)
  - 模糊断点 (Fuzzy RDD，IV 框架)
  - 局部多项式估计（三角核 / 矩形核），多项式阶数可调
  - 带宽自动优化（CCT / IK 风格 MSES 准则：偏差校正 + 参考估计 + 方差）
  - McCrary 密度检验（分箱密度 + 二项检验近似实现）
  - 带宽敏感性分析（0.5x / 1.0x / 1.5x / 2.0x 最优带宽）
  - 可选 RD 图（matplotlib 缺失时自动跳过）

Usage:
    python rdd_analysis.py --data <path> --y <dep> --x <running> --cutoff <float>
                            [--fuzzy <treat>] [--kernel triangular|rectangular|uniform]
                            [--bandwidth <float>] [--order <int>]
                            --output_pickle <path> [--output_plot <path>]
"""

import os
import sys
import pickle
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

KERNELS = ["triangular", "rectangular", "uniform"]


# ----------------------------------------------------------------------
# 数据读取与基础校验
# ----------------------------------------------------------------------
def load_data(data_path):
    """按扩展名自动识别数据格式。"""
    suffix = Path(data_path).suffix.lower()
    if suffix == ".dta":
        return pd.read_stata(data_path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(data_path)
    if suffix == ".parquet":
        return pd.read_parquet(data_path)
    return pd.read_csv(data_path)


def validate_columns(df, y, x, fuzzy):
    """检查变量是否存在。"""
    missing = [v for v in [y, x] + ([fuzzy] if fuzzy else []) if v not in df.columns]
    if missing:
        raise ValueError(
            f"❌ [变量缺失] 数据中找不到列: {missing}。可用列: {list(df.columns)}"
        )


def prepare_sample(df, y, x, fuzzy):
    """删除关键变量缺失 / 非有限的观测。"""
    cols = [y, x] + ([fuzzy] if fuzzy else [])
    n_before = len(df)
    df = df.dropna(subset=cols)
    df = df[np.isfinite(df[y].astype(float)) & np.isfinite(df[x].astype(float))]
    if fuzzy:
        df = df[np.isfinite(df[fuzzy].astype(float))]
    n_after = len(df)
    if n_before != n_after:
        print(f"⚠️ [缺失值警告] 删除 {n_before - n_after:,} 条含缺失/非有限值的观测")
    return df


# ----------------------------------------------------------------------
# 核函数与局部多项式
# ----------------------------------------------------------------------
def kernel_weights(u, h, kernel):
    """核权重：u = x - cutoff。"""
    if kernel == "triangular":
        return np.clip(1.0 - np.abs(u) / h, 0.0, None)
    # rectangular / uniform：窗内权重为 1
    return np.ones_like(u, dtype=float)


def bias_coef(h, kernel):
    """
    局部线性估计在边界点处的偏差系数：
        Bias(intercept) ≈ c(h) * f''(c),  c(h) = (ΣK u²) / (2 ΣK)
    三角核: c(h) = h²/12；矩形/均匀核: c(h) = h²/6
    """
    if kernel == "triangular":
        return h ** 2 / 12.0
    return h ** 2 / 6.0


def _design(u, order):
    return np.column_stack([u ** j for j in range(order + 1)])


def _wls(y, X, w):
    import statsmodels.api as sm
    return sm.WLS(y, X, weights=w).fit()


def local_jump(df, outcome, x, cutoff, h, order, kernel):
    """
    断点两侧独立局部多项式估计。

    返回:
        jump      断点处跳跃（右截距 - 左截距）
        se        跳跃的标准误（两侧独立，Var = Var_L + Var_R）
        jump_bc   偏差校正后的跳跃（局部线性 + 二阶导数校正）
        f2_left / f2_right  两侧二阶导数估计（用于偏差校正）
        n_left / n_right / n_obs
    """
    u = df[x].to_numpy(dtype=float) - cutoff
    y = df[outcome].to_numpy(dtype=float)

    inside = np.abs(u) <= h
    if inside.sum() < 2 * (order + 1) + 6:
        raise ValueError("带宽过窄")
    u, y = u[inside], y[inside]
    left = u < 0
    right = u >= 0
    if left.sum() < order + 2 or right.sum() < order + 2:
        raise ValueError("带宽过窄（断点一侧样本不足）")

    w = kernel_weights(u, h, kernel)

    res_l = _wls(y[left], _design(u[left], order), w[left])
    res_r = _wls(y[right], _design(u[right], order), w[right])

    a0, se_a0 = float(res_l.params[0]), float(res_l.bse[0])
    b0, se_b0 = float(res_r.params[0]), float(res_r.bse[0])
    jump = b0 - a0
    se = float(np.sqrt(se_a0 ** 2 + se_b0 ** 2))

    # ---- 二阶导数估计（用于偏差校正）----
    f2_left = f2_right = np.nan
    try:
        if order == 1 and left.sum() >= 4 and right.sum() >= 4:
            q_l = _wls(y[left], _design(u[left], 2), w[left])
            q_r = _wls(y[right], _design(u[right], 2), w[right])
            f2_left = 2.0 * float(q_l.params[2])
            f2_right = 2.0 * float(q_r.params[2])
    except Exception:
        pass

    bias = np.nan
    jump_bc = jump
    if np.isfinite(f2_left) and np.isfinite(f2_right):
        bias = bias_coef(h, kernel) * (f2_right - f2_left)
        jump_bc = jump - bias

    return {
        "jump": float(jump),
        "se": se,
        "jump_bc": float(jump_bc),
        "bias": float(bias) if np.isfinite(bias) else np.nan,
        "f2_left": float(f2_left) if np.isfinite(f2_left) else np.nan,
        "f2_right": float(f2_right) if np.isfinite(f2_right) else np.nan,
        "n_left": int(left.sum()),
        "n_right": int(right.sum()),
        "n_obs": int(inside.sum()),
    }


def weighted_r2(df, outcome, x, cutoff, h, order, kernel):
    """窗内（含断点跳跃）加权模型的 R²，仅用于报告。"""
    u = df[x].to_numpy(dtype=float) - cutoff
    y = df[outcome].to_numpy(dtype=float)
    inside = np.abs(u) <= h
    if inside.sum() < 2 * (order + 1) + 4:
        return np.nan
    u, y = u[inside], y[inside]
    d = (u >= 0).astype(float)
    w = kernel_weights(u, h, kernel)
    cols = [np.ones_like(u), d]
    for j in range(1, order + 1):
        cols += [u ** j, d * (u ** j)]
    X = np.column_stack(cols)
    try:
        res = _wls(y, X, w)
        return float(res.rsquared)
    except Exception:
        return np.nan


def delta_se_ratio(jump_y, se_y, jump_d, se_d):
    """IV 比值估计量的标准误（delta 方法，近似忽略协方差）。"""
    var = (se_y ** 2) / (jump_d ** 2) + (jump_y ** 2) * (se_d ** 2) / (jump_d ** 4)
    return float(np.sqrt(max(var, 0.0)))


def rdd_estimate(df, y, x, cutoff, h, order, kernel, fuzzy=None, with_r2=True):
    """
    RDD 主估计。
      清晰断点: 断点跳跃即为处理效应。
      模糊断点: IV 估计 = Y 跳跃 / D 跳跃，标准误用 delta 方法。
    """
    jy = local_jump(df, y, x, cutoff, h, order, kernel)

    if fuzzy:
        jd = local_jump(df, fuzzy, x, cutoff, h, order, kernel)
        if abs(jd["jump"]) < 1e-8:
            raise ValueError(
                "❌ [模糊断点失败] 处理变量在断点处跳跃接近 0（无第一阶段），无法做 IV 估计"
            )
        tau = jy["jump"] / jd["jump"]
        se = delta_se_ratio(jy["jump"], jy["se"], jd["jump"], jd["se"])
        f_stat = float((jd["jump"] / jd["se"]) ** 2) if jd["se"] > 0 else np.nan
        r2 = weighted_r2(df, y, x, cutoff, h, order, kernel) if with_r2 else jy.get("r2", np.nan)
        return {
            "tau": float(tau), "se": se,
            "jump_y": jy["jump"], "se_jump_y": jy["se"], "jump_y_bc": jy["jump_bc"],
            "jump_d": jd["jump"], "se_jump_d": jd["se"], "jump_d_bc": jd["jump_bc"],
            "r2": r2, "f_stat": f_stat,
            "n_obs": jy["n_obs"], "n_left": jy["n_left"], "n_right": jy["n_right"],
        }

    t_stat = jy["jump"] / jy["se"] if jy["se"] > 0 else np.nan
    r2 = weighted_r2(df, y, x, cutoff, h, order, kernel) if with_r2 else np.nan
    return {
        "tau": jy["jump"], "se": jy["se"],
        "jump_y": jy["jump"], "se_jump_y": jy["se"], "jump_y_bc": jy["jump_bc"],
        "jump_d": 1.0, "se_jump_d": 0.0, "jump_d_bc": 1.0,
        "r2": r2, "f_stat": float(t_stat ** 2) if np.isfinite(t_stat) else np.nan,
        "n_obs": jy["n_obs"], "n_left": jy["n_left"], "n_right": jy["n_right"],
    }


# ----------------------------------------------------------------------
# 带宽选择：CCT / IK 风格 MSES 准则
# ----------------------------------------------------------------------
def optimize_bandwidth(df, y, x, cutoff, order, kernel, fuzzy=None):
    """
    带宽自动优化（网格搜索）。

    准则（Calonico-Cattaneo-Titiunik 2014 / Imbens-Kalyanaraman 2012 风格）：
        MSE(h) = [ 偏差校正估计(h) - 参考估计(2h) ]² + Var[估计(h)]
    其中
      - 偏差校正估计(h)：局部多项式估计 + 二阶导数偏差校正（仅局部线性时可用）
      - 参考估计(2h)：带宽 2h、阶数 order+2 的局部多项式估计
      - 模糊断点时，准则作用在 IV 比值估计量上

    返回 (最优带宽, 网格明细列表)
    """
    u = df[x].to_numpy(dtype=float) - cutoff
    abs_u = np.abs(u)
    abs_u = abs_u[abs_u > 0]
    if len(abs_u) == 0:
        raise ValueError("❌ [数据错误] 驱动变量取值全部等于断点")

    q = np.quantile(abs_u, np.linspace(0.05, 0.90, 36))
    candidates = sorted(set(np.round(q, 8).tolist()))
    if not candidates:
        raise ValueError("❌ [数据错误] 无法生成候选带宽")

    grid = []
    for h in candidates:
        try:
            est_h = rdd_estimate(df, y, x, cutoff, h, order, kernel, fuzzy, with_r2=False)
            est_ref = rdd_estimate(df, y, x, cutoff, 2.0 * h, order + 2, kernel, fuzzy,
                                   with_r2=False)
        except Exception:
            continue

        if fuzzy:
            bc = est_h["jump_y_bc"] / est_h["jump_d_bc"] if abs(est_h["jump_d_bc"]) > 1e-8 \
                else est_h["tau"]
            ref = est_ref["tau"]
        else:
            bc = est_h["jump_y_bc"]
            ref = est_ref["tau"]

        var = est_h["se"] ** 2
        mse = float((bc - ref) ** 2 + var)
        grid.append({"bandwidth": float(h), "mse": mse, "estimate": est_h["tau"],
                     "se": est_h["se"]})

    if not grid:
        raise ValueError("❌ [带宽优化失败] 所有候选带宽均无法估计，请检查数据与断点设定")

    best = min(grid, key=lambda r: r["mse"])
    return best["bandwidth"], grid


# ----------------------------------------------------------------------
# McCrary 密度连续性检验（近似实现）
# ----------------------------------------------------------------------
def mccary_density_test(df, x, cutoff, bandwidth):
    """
    McCrary 密度检验的近似实现：
      1) 在断点附近窗口 [c-h, c+h] 内计算左右两侧的样本密度；
      2) 以整体样本中 x < cutoff 的比例为 H0 下的理论占比 p，
         对窗口内左侧观测数做二项检验。

    注：这是对经典 McCrary (1990) 核密度对数跳跃检验的近似实现，
    并非完全等价，p 值为近似值。
    """
    from scipy import stats

    xa = df[x].to_numpy(dtype=float)
    n_total = len(xa)
    p_left_global = float((xa < cutoff).sum() / n_total)

    lo, hi = cutoff - bandwidth, cutoff + bandwidth
    n_win = int(((xa >= lo) & (xa <= hi)).sum())
    n_left = int(((xa >= lo) & (xa < cutoff)).sum())
    n_right = int(((xa > cutoff) & (xa <= hi)).sum())

    if n_win < 10:
        return {
            "density_left": np.nan, "density_right": np.nan, "ratio": np.nan,
            "p_value": np.nan, "n_window": n_win,
            "note": "窗口内样本过少，检验不可靠",
        }

    dens_left = n_left / (n_win * bandwidth)
    dens_right = n_right / (n_win * bandwidth)
    ratio = dens_right / dens_left if dens_left > 0 else np.nan

    p0 = min(max(p_left_global, 1e-6), 1 - 1e-6)
    try:
        p_value = float(stats.binomtest(n_left, n_win, p0, alternative="two-sided").pvalue)
    except Exception:
        p_value = np.nan

    return {
        "density_left": float(dens_left),
        "density_right": float(dens_right),
        "ratio": float(ratio) if np.isfinite(ratio) else np.nan,
        "p_value": p_value,
        "n_window": n_win,
        "note": "近似实现（窗口内分箱密度 + 二项检验），非经典 McCrary 核密度对数跳跃检验",
    }


# ----------------------------------------------------------------------
# 可视化（matplotlib 可选）
# ----------------------------------------------------------------------
def make_plot(df, y, x, cutoff, bandwidth, order, kernel, path):
    """绘制 RD 图；matplotlib 缺失时优雅跳过。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("⚠️ [绘图跳过] 未安装 matplotlib，无法生成 RD 图（pip install matplotlib）")
        return False

    try:
        u = df[x].to_numpy(dtype=float) - cutoff
        ya = df[y].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(8, 5))

        in_win = np.abs(u) <= bandwidth
        ax.scatter(u[in_win], ya[in_win], s=12, alpha=0.35, color="#4C78A8", label="样本")

        for side, color, label in ((-1, "#E45756", "左侧拟合"), (1, "#54A24B", "右侧拟合")):
            sel = in_win & ((u * side) > 0)
            if sel.sum() < order + 2:
                continue
            us, ys = u[sel], ya[sel]
            w = kernel_weights(us, bandwidth, kernel)
            coef = np.polyfit(us, ys, order, w=np.sqrt(w))
            xs = np.linspace(us.min(), us.max(), 100)
            ax.plot(xs, np.polyval(coef, xs), color=color, lw=2, label=label)

        ax.axvline(0, color="black", ls="--", lw=1.2, label=f"断点 c={cutoff}")
        ax.set_xlabel(f"{x} - {cutoff}")
        ax.set_ylabel(y)
        ax.set_title(f"RDD 局部多项式拟合（h={bandwidth:.4f}, order={order}, kernel={kernel}）")
        ax.legend()
        fig.tight_layout()
        out_dir = os.path.dirname(os.path.abspath(path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"✅ [图已保存] {path}")
        return True
    except Exception as e:  # 绘图失败不影响主流程
        print(f"⚠️ [绘图失败] {type(e).__name__}: {e}")
        return False


# ----------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------
def run_rdd(args):
    print(f"\n{'=' * 60}")
    print("🔀 [断点回归分析 (RD/RDD)]")
    print(f"{'=' * 60}\n")

    # ---- 数据 ----
    df = load_data(args.data)
    validate_columns(df, args.y, args.x, args.fuzzy)
    df = prepare_sample(df, args.y, args.x, args.fuzzy)

    if len(df) < 30:
        raise ValueError(f"❌ [样本不足] 有效观测仅 {len(df)} 条，RDD 至少需要约 30 条")

    mode = "模糊断点 (Fuzzy RDD)" if args.fuzzy else "清晰断点 (Sharp RDD)"

    print("📋 [数据概览]")
    print(f"   - 数据文件: {args.data}")
    print(f"   - 样本量: N = {len(df):,}")
    print(f"   - 因变量 (Y): {args.y}")
    print(f"   - 驱动变量 (X): {args.x}")
    print(f"   - 断点阈值 (c): {args.cutoff}")
    print(f"   - 估计模式: {mode}")
    if args.fuzzy:
        print(f"   - 处理变量 (D): {args.fuzzy}")
    print(f"   - 核函数: {args.kernel}")
    print(f"   - 多项式阶数: {args.order}")

    # ---- 带宽 ----
    bandwidth_source = "用户指定"
    if args.bandwidth is not None and args.bandwidth > 0:
        bandwidth = float(args.bandwidth)
    else:
        print("\n📐 [带宽优化中] 网格搜索（MSES 准则：偏差校正估计 − 参考估计(2h) 的平方 + 方差）...")
        bandwidth, bw_grid = optimize_bandwidth(
            df, args.y, args.x, args.cutoff, args.order, args.kernel, args.fuzzy
        )
        bandwidth_source = "自动优化 (CCT/IK 风格 MSES 准则：MSE = 偏差² + 方差)"
        print(f"   - 候选带宽数: {len(bw_grid)}")
        print(f"   - 最优带宽: h* = {bandwidth:.6f}")

    if bandwidth <= 0:
        raise ValueError("❌ [带宽错误] 带宽必须为正数")

    # ---- 主估计 ----
    try:
        est = rdd_estimate(df, args.y, args.x, args.cutoff, bandwidth, args.order,
                           args.kernel, args.fuzzy)
    except ValueError:
        raise
    except Exception as e:
        raise RuntimeError(f"❌ [估计失败] {type(e).__name__}: {e}")

    from scipy import stats

    tau, se = est["tau"], est["se"]
    t_stat = tau / se if se > 0 else np.nan
    dof = max(est["n_obs"] - 2 * (args.order + 1), 1)
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df=dof))) if np.isfinite(t_stat) else np.nan
    ci_low, ci_high = tau - 1.96 * se, tau + 1.96 * se

    print("\n📈 [主估计结果]")
    print(f"   - 估计效应 (ATE/LATE): {tau:.4f}")
    print(f"   - 标准误: {se:.4f}")
    print(f"   - t 值: {t_stat:.4f}")
    print(f"   - p 值: {p_value:.4f}")
    print(f"   - 95% 置信区间: [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"   - 最优带宽: h = {bandwidth:.6f}（来源：{bandwidth_source}）")
    print(f"   - 有效样本量: {est['n_obs']:,}（左 {est['n_left']:,} / 右 {est['n_right']:,}）")
    if args.fuzzy:
        print(f"   - Y 断点跳跃: {est['jump_y']:.4f} (SE {est['se_jump_y']:.4f})")
        print(f"   - D 断点跳跃: {est['jump_d']:.4f} (SE {est['se_jump_d']:.4f})")
        print(f"   - 第一阶段强度 F: {est['f_stat']:.2f}"
              + ("  ⚠️ 弱第一阶段" if est["f_stat"] < 10 else "  ✅ 通过"))
    else:
        print(f"   - 断点处跳跃: {est['jump_y']:.4f}")

    # ---- McCrary 密度检验 ----
    try:
        mcc = mccary_density_test(df, args.x, args.cutoff, bandwidth)
    except Exception as e:
        mcc = {"density_left": np.nan, "density_right": np.nan, "ratio": np.nan,
               "p_value": np.nan, "n_window": 0, "note": f"检验失败: {e}"}

    print("\n🔀 [McCrary 密度检验]")
    print(f"- 断点左侧密度: {mcc['density_left']:.3f}")
    print(f"- 断点右侧密度: {mcc['density_right']:.3f}")
    print(f"- 密度比值: {mcc['ratio']:.3f}")
    print(f"- P 值: {mcc['p_value']:.3f}")
    print(f"- （说明: {mcc['note']}）")
    if np.isfinite(mcc["p_value"]) and mcc["p_value"] > 0.05:
        print("\n✅ [密度连续性通过] 断点两侧密度无显著差异，不存在异常分组现象")
    elif np.isfinite(mcc["p_value"]):
        print("\n⚠️ [密度连续性存疑] 断点两侧密度存在显著差异，可能存在样本操纵（manipulation）")
    else:
        print("\n⚠️ [密度检验不可用] 窗口内样本不足，无法完成密度连续性检验")

    # ---- 带宽敏感性分析 ----
    sens_rows = []
    unstable = []
    for mult in [0.5, 1.0, 1.5, 2.0]:
        h = bandwidth * mult
        try:
            e = rdd_estimate(df, args.y, args.x, args.cutoff, h, args.order, args.kernel,
                             args.fuzzy, with_r2=False)
        except Exception:
            continue
        if args.fuzzy and abs(e["jump_d"]) < 3 * e["se_jump_d"]:
            # 第一阶段过弱，IV 比值估计不稳定，跳过该行
            unstable.append(f"{mult:.1f}× BW")
            continue
        sens_rows.append((mult, h, e["tau"], e["se"], e["tau"] - 1.96 * e["se"],
                          e["tau"] + 1.96 * e["se"]))

    print("\n🔀 [带宽敏感性分析]")
    print("| 带宽（相对IK最优）| ATE估计值 | 标准误 | 95% CI |")
    print("|-----------------|-----------|--------|--------|")
    for mult, h, t, s, lo, hi in sens_rows:
        label = f"{mult:.1f}× BW" + (" (IK)" if mult == 1.0 else "")
        print(f"| {label:<17}| {t:9.4f}  | {s:6.4f} | [{lo:.3f}, {hi:.3f}] |")
    if not sens_rows:
        print("| (无可用结果) | | | |")
    if unstable:
        print(f"ℹ️ [说明] 以下带宽因第一阶段过弱（处理变量跳跃不显著）而跳过: {', '.join(unstable)}")

    # ---- 绘图（可选，失败不影响主流程）----
    plot_ok = False
    if args.output_plot:
        try:
            plot_ok = make_plot(df, args.y, args.x, args.cutoff, bandwidth, args.order,
                                args.kernel, args.output_plot)
        except Exception as e:  # 绘图异常不影响主流程与结果保存
            print(f"⚠️ [绘图失败] {type(e).__name__}: {e}")

    # ---- 保存 pickle（stargazer-exporter 兼容结构）----
    results = {
        # 断点处的处理效应估计（清晰断点: 跳跃; 模糊断点: IV 估计）
        "params": {"ate": float(tau)},
        "std_errors": {"ate": float(se)},
        "pvalues": {"ate": float(p_value) if np.isfinite(p_value) else None},
        "n_obs": int(est["n_obs"]),
        "r_squared": float(est["r2"]) if est["r2"] is not None else None,
        "f_statistic": float(est["f_stat"]) if np.isfinite(est["f_stat"]) else None,
        # 与 stargazer-exporter summary 结构一致的别名
        "coefficients": {"ate": float(tau)},
    }

    def _num(v):
        return float(v) if isinstance(v, (int, float, np.integer, np.floating)) and np.isfinite(v) else v

    payload = {
        "results": results,
        # 与 stargazer-exporter.get_model_summary() 输出结构一致的顶层镜像，
        # 便于 stargazer 直接取用（results 保持纯 dict，不做修改）
        "summary": {
            "coefficients": {"ate": float(tau)},
            "std_errors": {"ate": float(se)},
            "pvalues": {"ate": float(p_value) if np.isfinite(p_value) else None},
            "n_obs": int(est["n_obs"]),
            "r_squared": float(est["r2"]) if est["r2"] is not None else None,
            "f_statistic": float(est["f_stat"]) if np.isfinite(est["f_stat"]) else None,
        },
        # ---- 本技能特有元数据（顶层，不污染 results） ----
        "method": "regression_discontinuity",
        "mode": "fuzzy" if args.fuzzy else "sharp",
        "kernel": args.kernel,
        "order": int(args.order),
        "cutoff": float(args.cutoff),
        "bandwidth": float(bandwidth),
        "bandwidth_source": bandwidth_source,
        "ci_95": [float(ci_low), float(ci_high)],
        "t_stat": float(t_stat) if np.isfinite(t_stat) else None,
        "n_left": int(est["n_left"]),
        "n_right": int(est["n_right"]),
        "jump_y": float(est["jump_y"]),
        "jump_d": float(est["jump_d"]),
        "mccary_test": {k: _num(v) for k, v in mcc.items()},
        "bandwidth_sensitivity": [
            {"multiplier": float(m), "bandwidth": float(h), "estimate": float(t),
             "std_error": float(s), "ci_low": float(lo), "ci_high": float(hi)}
            for m, h, t, s, lo, hi in sens_rows
        ],
        "vars": {"y": args.y, "x": args.x, "fuzzy": args.fuzzy},
        "plot_path": args.output_plot if plot_ok else None,
    }

    out_dir = os.path.dirname(os.path.abspath(args.output_pickle))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_pickle, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n✅ [结果已保存] {args.output_pickle}")

    return {
        "method": "rdd",
        "mode": "fuzzy" if args.fuzzy else "sharp",
        "ate": float(tau),
        "std_error": float(se),
        "p_value": float(p_value) if np.isfinite(p_value) else None,
        "bandwidth": float(bandwidth),
        "kernel": args.kernel,
        "order": int(args.order),
        "n_obs": int(est["n_obs"]),
        "r_squared": float(est["r2"]) if est["r2"] is not None else None,
        "f_statistic": float(est["f_stat"]) if np.isfinite(est["f_stat"]) else None,
        "mccary_p_value": float(mcc["p_value"]) if np.isfinite(mcc.get("p_value", np.nan)) else None,
        "output_pickle": args.output_pickle,
        "output_plot": args.output_plot if plot_ok else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Difference-in-Discontinuities (RDD)")
    parser.add_argument("--data", required=True, help="数据文件路径 (.csv/.dta/.xlsx)")
    parser.add_argument("--y", required=True, help="因变量 Y")
    parser.add_argument("--x", required=True, help="驱动变量（分配变量）X")
    parser.add_argument("--cutoff", required=True, type=float, help="断点阈值 c")
    parser.add_argument("--fuzzy", default=None,
                        help="模糊断点模式下的处理变量名（指定则做 Fuzzy RDD）")
    parser.add_argument("--kernel", default="triangular", choices=KERNELS,
                        help="核函数: triangular(默认)/rectangular/uniform")
    parser.add_argument("--bandwidth", default=None, type=float,
                        help="带宽（不指定则自动优化）")
    parser.add_argument("--order", default=1, type=int,
                        help="多项式阶数（默认 1，局部线性）")
    parser.add_argument("--output_pickle", required=True, help="输出 pickle 路径")
    parser.add_argument("--output_plot", default=None, help="RDD 可视化图路径 (.png)")

    args = parser.parse_args()

    try:
        summary = run_rdd(args)
    except (ValueError, RuntimeError) as e:
        print(f"\n{e}")
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"\n❌ [运行失败] {type(e).__name__}: {e}")
        sys.exit(1)

    print(f"\n📋 [回归摘要]")
    print(f"   - 估计模式: {'模糊断点 (Fuzzy RDD)' if args.fuzzy else '清晰断点 (Sharp RDD)'}")
    print(f"   - 断点处效应估计: {summary['ate']:.4f} (SE {summary['std_error']:.4f})")
    print(f"   - 最优带宽: {summary['bandwidth']:.6f}")
    print(f"   - 有效样本量: N = {summary['n_obs']:,}")
    if summary["r_squared"] is not None:
        print(f"   - R²: {summary['r_squared']:.4f}")
    if summary["mccary_p_value"] is not None:
        print(f"   - McCrary 密度检验 p 值: {summary['mccary_p_value']:.4f}")
    return summary


if __name__ == "__main__":
    main()
