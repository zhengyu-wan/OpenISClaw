#!/usr/bin/env python3
"""
Propensity Score Matching: 倾向得分匹配 (PSM)

Usage:
    python psm_analysis.py --data <path> --y <dep_var> --treatment <treat_var>
                            --covariates "x1 x2 x3"
                            [--method nearest|radius|kernel]
                            [--k 1] [--caliper 0.05]
                            --output_pickle <path>

方法:
    nearest  最近邻匹配 (1:k, 卡尺内, 放回)
    radius   半径匹配 (卡尺范围内全部对照, 等权)
    kernel   核函数匹配 (Epanechnikov 核加权)

输出: pickle 供 stargazer-exporter 生成学术表格
"""

import pickle
import argparse
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 数据读取与准备
# ---------------------------------------------------------------------------
def load_data(data_path):
    """按扩展名自动识别数据格式并读取。"""
    suffix = Path(data_path).suffix.lower()
    if suffix == ".dta":
        df = pd.read_stata(data_path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(data_path)
    elif suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)
    return df


def parse_covariates(cov_str):
    """将协变量字符串解析为列表（支持空格或逗号分隔）。"""
    if cov_str is None:
        return []
    return [t.strip() for t in cov_str.replace(",", " ").split() if t.strip()]


def prepare_covariates(df, covariates):
    """检查协变量存在性；非数值变量做哑变量编码；返回 (数据, 编码后列名)。

    pandas 3.0 坑：字符串列的 dtype 是 `str`（ArrowStringArray），
    **不再是 object**。用 `dtype == object` 判断分类变量会全部漏掉，
    后面 `to_numeric(errors='coerce')` 把 "A"/"B" 静默变成 NaN，
    再 dropna 就把整个数据集清空 —— 而且报错信息会指向错误的方向
    （说是处理变量不是 0/1，实际是协变量没了）。所以改用 pandas 的类型 API。
    """
    missing = [c for c in covariates if c not in df.columns]
    if missing:
        raise ValueError(f"❌ [协变量缺失] 变量 {missing} 不在数据中。可用列: {list(df.columns)}")

    def _is_categorical(s):
        if pd.api.types.is_bool_dtype(s):
            return False          # 布尔当作 0/1 数值处理
        if pd.api.types.is_numeric_dtype(s):
            return False
        if pd.api.types.is_datetime64_any_dtype(s):
            raise ValueError(
                f"❌ [协变量类型错误] 协变量 '{s.name}' 是日期类型，"
                f"请先转换为数值（如年份）再使用。"
            )
        return True               # object / str / category 都算分类变量

    obj_cols = [c for c in covariates if _is_categorical(df[c])]
    if obj_cols:
        print(f"ℹ️ [编码提示] 分类变量 {obj_cols} 已转换为哑变量")
        df = pd.get_dummies(df, columns=obj_cols, drop_first=True, dtype=float)

    encoded = []
    for c in covariates:
        if c in df.columns:
            encoded.append(c)
        else:
            encoded.extend([col for col in df.columns
                             if col == c or col.startswith(f"{c}_")])

    for c in encoded:
        before_na = int(df[c].isna().sum())
        df[c] = pd.to_numeric(df[c], errors="coerce")
        after_na = int(df[c].isna().sum())
        if after_na > before_na:
            # 不能静默丢数据 —— 明确报出是哪一列
            raise ValueError(
                f"❌ [协变量类型错误] 协变量 '{c}' 含无法解析为数值的取值"
                f"（新增 {after_na - before_na} 个缺失）。请检查分类变量是否已正确编码。"
            )
    return df, encoded


# ---------------------------------------------------------------------------
# 倾向得分
# ---------------------------------------------------------------------------
def estimate_propensity_score(df, treatment, covariates):
    """Logit 估计倾向得分，失败时回退到 sklearn LogisticRegression。"""
    X = df[covariates].astype(float)
    d = df[treatment].astype(float)

    ps = None
    try:
        import statsmodels.api as sm

        X_design = sm.add_constant(X, has_constant="add")
        res = sm.Logit(d.values, X_design.values).fit(disp=0, maxiter=200)
        ps = np.asarray(res.predict(X_design.values), dtype=float)
        print(f"   - 倾向得分模型: Logit (statsmodels), 收敛={res.mle_retvals.get('converged')}")
    except Exception as e:
        print(f"   ⚠️ [Logit 失败] {str(e)[:120]}，回退至 sklearn LogisticRegression")
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        pipe = Pipeline([("scale", StandardScaler()),
                         ("lr", LogisticRegression(max_iter=2000))])
        pipe.fit(X.values, d.values)
        ps = pipe.predict_proba(X.values)[:, 1]

    return np.clip(np.asarray(ps, dtype=float), 1e-6, 1 - 1e-6)


# ---------------------------------------------------------------------------
# 匹配
# ---------------------------------------------------------------------------
def match_nearest(ps, d, k, caliper_abs):
    """最近邻匹配（1:k，卡尺内，放回）。

    返回 dict: matched_t, pairs (每个处理组的 (对照索引数组, 权重数组))
    """
    from sklearn.neighbors import NearestNeighbors

    treated_idx = np.where(d == 1)[0]
    control_idx = np.where(d == 0)[0]
    if len(treated_idx) == 0 or len(control_idx) == 0:
        raise ValueError("❌ [匹配失败] 处理组或对照组为空，无法进行匹配")

    k_eff = max(1, int(k))
    n_neighbors = min(len(control_idx), max(k_eff, 1) * 5 + 10)

    nn = NearestNeighbors(n_neighbors=n_neighbors)
    nn.fit(ps[control_idx].reshape(-1, 1))
    dist, nbr = nn.kneighbors(ps[treated_idx].reshape(-1, 1))

    matched_t, pairs = [], []
    for i, ti in enumerate(treated_idx):
        picked = []
        for j, dd in zip(nbr[i], dist[i]):
            if dd <= caliper_abs:
                picked.append(control_idx[j])
            if len(picked) >= k_eff:
                break
        if not picked:
            continue
        w = np.full(len(picked), 1.0 / len(picked))
        matched_t.append(ti)
        pairs.append((np.asarray(picked, dtype=int), w))

    return {"matched_t": np.asarray(matched_t, dtype=int), "pairs": pairs}


def match_radius(ps, d, caliper_abs):
    """半径匹配：卡尺范围内全部对照，等权。"""
    treated_idx = np.where(d == 1)[0]
    control_idx = np.where(d == 0)[0]
    if len(treated_idx) == 0 or len(control_idx) == 0:
        raise ValueError("❌ [匹配失败] 处理组或对照组为空，无法进行匹配")

    ps_c = ps[control_idx]
    matched_t, pairs = [], []
    for ti in treated_idx:
        cand = control_idx[np.abs(ps_c - ps[ti]) <= caliper_abs]
        if len(cand) == 0:
            continue
        matched_t.append(ti)
        pairs.append((cand, np.full(len(cand), 1.0 / len(cand))))

    return {"matched_t": np.asarray(matched_t, dtype=int), "pairs": pairs}


def match_kernel(ps, d, bandwidth):
    """核函数匹配：Epanechnikov 核加权（带宽内全部对照参与）。"""
    treated_idx = np.where(d == 1)[0]
    control_idx = np.where(d == 0)[0]
    if len(treated_idx) == 0 or len(control_idx) == 0:
        raise ValueError("❌ [匹配失败] 处理组或对照组为空，无法进行匹配")

    ps_c = ps[control_idx]
    matched_t, pairs = [], []
    for ti in treated_idx:
        u = (ps_c - ps[ti]) / bandwidth
        k = np.where(np.abs(u) < 1.0, 0.75 * (1.0 - u ** 2), 0.0)
        s = k.sum()
        if s <= 0:
            continue
        matched_t.append(ti)
        pairs.append((control_idx.copy(), k / s))

    return {"matched_t": np.asarray(matched_t, dtype=int), "pairs": pairs}


# ---------------------------------------------------------------------------
# ATT 估计
# ---------------------------------------------------------------------------
def compute_att(y, matched_t, pairs, n_boot=500, seed=42):
    """由匹配对计算 ATT 与 bootstrap 标准误。"""
    rng = np.random.default_rng(seed)

    diffs = []
    for ti, (ctrl_idx, w) in zip(matched_t, pairs):
        yhat = float(np.dot(w, y[ctrl_idx]))
        diffs.append(y[ti] - yhat)

    if not diffs:
        raise ValueError("❌ [估计失败] 未获得任何有效匹配对")

    diffs = np.asarray(diffs, dtype=float)
    att = float(diffs.mean())
    n = len(diffs)

    boot = np.array([diffs[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    se = float(boot.std(ddof=1))

    t_stat = att / se if se > 0 else np.nan
    from scipy import stats as sstats
    p_value = float(2 * (1 - sstats.norm.cdf(abs(t_stat)))) if np.isfinite(t_stat) else None

    used = set()
    for ctrl_idx, w in pairs:
        for c, wi in zip(ctrl_idx, w):
            if wi > 0:
                used.add(int(c))
    n_controls_used = len(used)

    return {
        "att": att,
        "se": se,
        "t_stat": float(t_stat) if np.isfinite(t_stat) else None,
        "p_value": p_value,
        "n_treated_matched": int(n),
        "n_controls_used": int(n_controls_used),
        "n_obs": int(n + n_controls_used),
        "diffs": diffs,
    }


# ---------------------------------------------------------------------------
# 平衡性检验
# ---------------------------------------------------------------------------
def smd(x_t, x_c, w_c=None):
    """标准化均值差 (Cohen's d)。"""
    x_t = np.asarray(x_t, dtype=float)
    x_c = np.asarray(x_c, dtype=float)
    if w_c is None:
        w_c = np.ones(len(x_c))
    w_c = np.asarray(w_c, dtype=float)
    if w_c.sum() <= 0:
        return np.nan
    m_t = float(np.mean(x_t))
    m_c = float(np.average(x_c, weights=w_c))
    s_t = float(np.std(x_t, ddof=1)) if len(x_t) > 1 else np.nan
    s_c = float(np.sqrt(np.average((x_c - m_c) ** 2, weights=w_c)))
    pooled = np.sqrt((s_t ** 2 + s_c ** 2) / 2.0)
    if not np.isfinite(pooled) or pooled <= 0:
        return np.nan
    return (m_t - m_c) / pooled


def balance_table(df, covariates, treatment, matched_t, pairs):
    """匹配前后标准化均值差对比（匹配后对照为逐处理组加权反事实）。"""
    d = df[treatment].astype(float).values
    rows = []
    for c in covariates:
        x = df[c].astype(float).values
        before = smd(x[d == 1], x[d == 0])

        t_post, c_post = [], []
        for ti, (ctrl_idx, w) in zip(matched_t, pairs):
            t_post.append(x[ti])
            c_post.append(float(np.dot(w, x[ctrl_idx])))
        after = smd(np.asarray(t_post), np.asarray(c_post))

        if np.isfinite(before) and abs(before) > 1e-12 and np.isfinite(after):
            reduction = (abs(before) - abs(after)) / abs(before) * 100.0
        else:
            reduction = np.nan

        rows.append({"covariate": c, "smd_before": before,
                     "smd_after": after, "bias_reduction": reduction})
    return rows


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_psm(args):
    print(f"\n{'='*60}")
    print("🎯 倾向得分匹配 (Propensity Score Matching)")
    print(f"{'='*60}\n")

    df = load_data(args.data)
    if args.y not in df.columns:
        raise ValueError(f"❌ [因变量缺失] '{args.y}' 不在数据中。可用列: {list(df.columns)}")
    if args.treatment not in df.columns:
        raise ValueError(f"❌ [处理变量缺失] '{args.treatment}' 不在数据中。可用列: {list(df.columns)}")

    covariates = parse_covariates(args.covariates)
    if not covariates:
        raise ValueError("❌ [参数错误] --covariates 不能为空")

    df, covariates = prepare_covariates(df, covariates)
    df_all = df

    need = [args.y, args.treatment] + covariates
    df = df.dropna(subset=need).reset_index(drop=True)
    if len(df) == 0:
        # 明确指出是哪一列把数据全删掉了，否则报错会指向错误方向
        culprits = [c for c in need
                    if df_all[c].isna().all() or df_all[c].isna().any()]
        raise ValueError(
            f"❌ [数据为空] 清洗后样本量为 0。缺失主要来自: {culprits}。"
            f"（协变量若含分类变量，已自动展开为哑变量；仍为空请检查缺失值分布）"
        )

    d = df[args.treatment].astype(float).values
    uniq = sorted(set(np.unique(d).tolist()))
    if uniq not in ([0, 1], [0.0, 1.0], [1, 0], [1.0, 0.0]):
        raise ValueError(f"❌ [处理变量错误] '{args.treatment}' 必须为 0/1 二值，实际取值: {uniq}")

    y = df[args.y].astype(float).values

    print("📋 [数据概览]")
    print(f"   - 数据文件: {args.data}")
    print(f"   - 因变量 Y: {args.y}")
    print(f"   - 处理变量 D: {args.treatment}")
    print(f"   - 协变量: {covariates}")
    print(f"   - 有效样本量: {len(df):,}")

    # ---------------- 倾向得分 ----------------
    print("\n🎯 [倾向得分估计]...")
    ps = estimate_propensity_score(df, args.treatment, covariates)

    n_treated = int((d == 1).sum())
    n_control = int((d == 0).sum())
    ps_sd = float(np.std(ps, ddof=1))
    caliper_abs = float(args.caliper) * ps_sd
    kernel_bw = max(2.0 * caliper_abs, 1e-6)

    t_ps, c_ps = ps[d == 1], ps[d == 0]
    common_low = float(max(t_ps.min(), c_ps.min()))
    common_high = float(min(t_ps.max(), c_ps.max()))
    if common_low > common_high:
        common_low = float(min(t_ps.min(), c_ps.min()))
        common_high = float(max(t_ps.max(), c_ps.max()))
    outside = float(np.mean((t_ps < common_low) | (t_ps > common_high)) * 100)

    print("\n🎯 [倾向得分分布]")
    print(f"处理组样本量: {n_treated:,}")
    print(f"对照组样本量: {n_control:,}")
    print(f"共同支撑范围: [{common_low:.3f}, {common_high:.3f}]")
    print(f"共同支撑外处理组比例: {outside:.1f}%")
    if outside <= 10:
        print(f"\n✅ [共同支撑检验通过] {100 - outside:.1f}% 的处理组个体落在共同支撑区域内")
    else:
        print(f"\n⚠️ [共同支撑检验警告] 仅 {100 - outside:.1f}% 的处理组个体落在共同支撑区域内")

    # 共同支撑外处理组不参与匹配（标准 trimming 处理）
    # 全样本长度掩码：仅处理组位置有意义
    support_mask = np.ones(len(df), dtype=bool)
    support_mask[np.where(d == 1)[0]] = ~((t_ps < common_low) | (t_ps > common_high))
    n_trimmed = int((~support_mask).sum())
    if n_trimmed > 0:
        print(f"ℹ️ [共同支撑修剪] {n_trimmed:,} 个处理组观测落在共同支撑外，已从匹配样本中剔除")

    # ---------------- 匹配 ----------------
    method_results = {}

    def run_method(m):
        if m == "nearest":
            return match_nearest(ps, d, args.k, caliper_abs)
        if m == "radius":
            return match_radius(ps, d, caliper_abs)
        return match_kernel(ps, d, kernel_bw)

    for m in ["nearest", "radius", "kernel"]:
        mo = run_method(m)
        matched_t, pairs = mo["matched_t"], mo["pairs"]
        # 修剪共同支撑外处理组
        keep = [i for i, ti in enumerate(matched_t) if support_mask[ti]]
        matched_t = matched_t[keep]
        pairs = [pairs[i] for i in keep]

        if len(matched_t) == 0:
            print(f"⚠️ [匹配失败] 方法 {m} 在卡尺 {args.caliper} 下无任何有效匹配")
            continue

        est = compute_att(y, matched_t, pairs)
        est["balance"] = balance_table(df, covariates, args.treatment, matched_t, pairs)
        est["matched_t"] = matched_t
        est["pairs"] = pairs
        method_results[m] = est

    if args.method not in method_results:
        raise ValueError(f"❌ [匹配失败] 选定方法 '{args.method}' 未产生任何有效匹配（卡尺是否过大/过小？）")

    primary = method_results[args.method]

    # ---------------- 平衡性检验 ----------------
    print("\n🎯 [匹配平衡性检验 — 匹配前后对比]")
    print(f"(主方法: {args.method} | 卡尺 = {args.caliper} × sd(ps) = {caliper_abs:.4f})")
    print(f"| {'变量':<18} | {'匹配前均值差':>12} | {'匹配后均值差':>12} | {'Bias Reduction':>15} |")
    print(f"|{'-'*20}|{'-'*14}|{'-'*14}|{'-'*17}|")
    for row in primary["balance"]:
        b, a, red = row["smd_before"], row["smd_after"], row["bias_reduction"]
        bs = "N/A" if not np.isfinite(b) else f"{b:.3f}"
        as_ = "N/A" if not np.isfinite(a) else f"{a:.3f}"
        rs = "N/A" if not np.isfinite(red) else f"{red:.1f}%"
        print(f"| {row['covariate']:<18} | {bs:>12} | {as_:>12} | {rs:>15} |")

    after_vals = [abs(r["smd_after"]) for r in primary["balance"] if np.isfinite(r["smd_after"])]
    max_after = max(after_vals) if after_vals else np.nan
    if np.isfinite(max_after) and max_after < 0.05:
        print("\n✅ [平衡性检验通过] 所有协变量匹配后标准化均值差 < 5%，满足条件独立性假设")
    elif np.isfinite(max_after):
        print(f"\n⚠️ [平衡性检验未通过] 最大匹配后标准化均值差 = {max_after:.3f}（阈值 0.05）")
    else:
        print("\n⚠️ [平衡性检验] 无法计算标准化均值差")

    # ---------------- ATT 估计 ----------------
    print("\n🎯 [PSM-ATT 估计结果]")
    labels = {"nearest": f"最近邻(1:{args.k})", "radius": "半径匹配", "kernel": "核函数匹配"}
    print(f"| {'估计方法':<14} | {'ATT':>8} | {'标准误':>8} | {'t值':>7} | {'样本量(处理/对照)':>22} |")
    print(f"|{'-'*16}|{'-'*10}|{'-'*10}|{'-'*9}|{'-'*24}|")
    atts = []
    for m in ["nearest", "radius", "kernel"]:
        if m not in method_results:
            continue
        r = method_results[m]
        atts.append(r["att"])
        t_disp = "N/A" if r["t_stat"] is None else f"{r['t_stat']:.2f}"
        print(f"| {labels[m]:<14} | {r['att']:>8.4f} | {r['se']:>8.4f} | {t_disp:>7} | "
              f"{r['n_treated_matched']:>11,} / {r['n_controls_used']:<10,} |")

    if len(atts) > 1:
        spread = max(atts) - min(atts)
        scale = max(abs(a) for a in atts)
        if scale > 0 and spread / scale < 0.25:
            print(f"\n✅ 三种方法估计结果相近，ATT 约为 {min(atts):.2%}—{max(atts):.2%}，稳健性良好")
        else:
            print(f"\n⚠️ 三种方法估计结果存在差异（极差 {spread:.4f}），建议检查匹配设定")

    # ---------------- 辅助回归（R² / F 统计量） ----------------
    r_squared, f_statistic = None, None
    try:
        import statsmodels.api as sm

        ctrl_used = set()
        for ctrl_idx, w in primary["pairs"]:
            for c, wi in zip(ctrl_idx, w):
                if wi > 0:
                    ctrl_used.add(int(c))
        ctrl_used = sorted(ctrl_used)
        sub_idx = np.concatenate([primary["matched_t"], np.asarray(ctrl_used, dtype=int)])
        Xm = df.iloc[sub_idx][covariates].astype(float)
        Xm = sm.add_constant(Xm, has_constant="add").values
        ym = df.iloc[sub_idx][args.y].astype(float).values
        dm = df.iloc[sub_idx][args.treatment].astype(float).values
        ols = sm.OLS(ym, np.column_stack([Xm, dm])).fit()
        r_squared = float(ols.rsquared)
        f_statistic = float(ols.fvalue) if ols.fvalue is not None else None
    except Exception as e:
        print(f"⚠️ [辅助回归失败] {str(e)[:100]}")

    # ---------------- 保存 pickle ----------------
    att = float(primary["att"])
    se = float(primary["se"])
    pval = primary["p_value"]

    results = OrderedDict()
    results["params"] = {"att": att}
    results["std_errors"] = {"att": se}
    results["pvalues"] = {"att": float(pval) if pval is not None else None}
    results["n_obs"] = int(primary["n_obs"])
    results["r_squared"] = r_squared
    results["f_statistic"] = f_statistic
    results["coefficients"] = {"att": att}
    # 属性形式（供 stargazer-exporter 的 get_model_summary 读取）
    results.params = {"att": att}
    results.std_errors = {"att": se}
    results.pvalues = {"att": float(pval) if pval is not None else None}
    results.nobs = int(primary["n_obs"])
    results.rsquared = r_squared
    results.fvalue = f_statistic

    payload = {
        "results": results,
        "method": args.method,
        "k": int(args.k),
        "caliper": float(args.caliper),
        "caliper_abs": caliper_abs,
        "kernel_bandwidth": kernel_bw,
        "propensity_score_sd": ps_sd,
        "common_support": {"low": common_low, "high": common_high,
                           "treated_outside_pct": outside,
                           "n_trimmed": n_trimmed},
        "n_treated": n_treated,
        "n_control": n_control,
        "balance": primary["balance"],
        "method_comparison": {
            m: {"att": float(r["att"]), "std_error": float(r["se"]),
                "t_stat": r["t_stat"], "p_value": r["p_value"],
                "n_treated_matched": int(r["n_treated_matched"]),
                "n_controls_used": int(r["n_controls_used"])}
            for m, r in method_results.items()
        },
        "vars": {"y": args.y, "treatment": args.treatment, "covariates": covariates},
    }

    out_path = Path(args.output_pickle)
    if str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n✅ [结果已保存] {out_path}")

    return {
        "method": args.method,
        "att": att,
        "std_error": se,
        "t_stat": primary["t_stat"],
        "p_value": pval,
        "n_obs": int(primary["n_obs"]),
        "n_treated": n_treated,
        "n_control": n_control,
        "n_treated_matched": int(primary["n_treated_matched"]),
        "n_controls_used": int(primary["n_controls_used"]),
        "r_squared": r_squared,
        "f_statistic": f_statistic,
        "caliper": float(args.caliper),
        "caliper_abs": caliper_abs,
        "max_smd_after": float(max_after) if np.isfinite(max_after) else None,
        "common_support": [common_low, common_high],
        "treated_outside_support_pct": outside,
        "method_comparison": payload["method_comparison"],
        "output_pickle": str(out_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Propensity Score Matching (倾向得分匹配)")
    parser.add_argument("--data", required=True, help="数据文件路径 (.csv/.dta/.xlsx)")
    parser.add_argument("--y", required=True, help="因变量 Y")
    parser.add_argument("--treatment", required=True, help="处理变量 D (0/1)")
    parser.add_argument("--covariates", required=True, help="协变量列表（空格或逗号分隔）")
    parser.add_argument("--method", default="nearest",
                        choices=["nearest", "radius", "kernel"],
                        help="匹配方法: 'nearest'(默认) / 'radius' / 'kernel'")
    parser.add_argument("--k", type=int, default=1, help="最近邻匹配的近邻个数（默认 1）")
    parser.add_argument("--caliper", type=float, default=0.05,
                        help="卡尺（倾向得分标准差倍数，默认 0.05）")
    parser.add_argument("--output_pickle", required=True, help="输出 pickle 路径")

    args = parser.parse_args()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        summary = run_psm(args)

    print("\n📋 [PSM 摘要]")
    print(f"   - 匹配方法: {summary['method']} (k={args.k}, caliper={summary['caliper']})")
    print(f"   - ATT: {summary['att']:.4f} (标准误 {summary['std_error']:.4f})")
    t, p = summary["t_stat"], summary["p_value"]
    print(f"   - t值: {'N/A' if t is None else f'{t:.3f}'}, p值: {'N/A' if p is None else f'{p:.4f}'}")
    print(f"   - 样本量: 处理组 {summary['n_treated_matched']:,} / 对照组 {summary['n_controls_used']:,}")
    print(f"   - 共同支撑: [{summary['common_support'][0]:.3f}, {summary['common_support'][1]:.3f}]")
    return summary


if __name__ == "__main__":
    main()
