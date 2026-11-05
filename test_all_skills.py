#!/usr/bin/env python3
"""
全技能端到端实跑验证。

对每个技能，用真实数据集（user_data/ai_student_impact_dataset (1).csv）构造参数，
通过 Web UI 的同一个执行路径（/api/run）跑一遍，验证：
  1. 脚本真的执行成功（success=true、returncode=0）
  2. stdout 有实质内容（不是只有报错）
  3. 产出的 pickle 能被 stargazer-exporter 读取且系数非空

用法：python3 test_all_skills.py
"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path("/Users/wanzhengyu/myclawapps/OpenISClaw")
API = "http://localhost:8000/api/run"
DATA = "./user_data/ai_student_impact_dataset (1).csv"
# 合成面板：真实学生数据每个 Student_ID 只出现一次，没有面板结构，
# TWFE 无法估计（个体内部无变异）。面板类技能用它来测。
PANEL = "./user_data/synthetic_panel.csv"

# 技能 -> 参数列表
CASES = {
    "data-cleaning": [
        "--data", DATA, "--entity", "Student_ID", "--time", "Year_of_Study",
        "--missing_strategy", "interpolate",
        "--output_csv", "./user_output/t_cleaned.csv",
        "--report_path", "./user_output/t_clean_report.txt",
    ],
    "variable-construction": [
        "--data", DATA, "--entity", "Student_ID", "--time", "Year_of_Study",
        "--operations", "Post_Semester_GPA:lag1:gpa_l1|Post_Semester_GPA:diff:gpa_d1|Weekly_GenAI_Hours:stdz:hours_z",
        "--output_csv", "./user_output/t_vars.csv",
    ],
    "panel-regression": [
        "--data", PANEL, "--y", "roa",
        "--x", "co_size_ln lev age",
        "--entity", "firm_id", "--time", "year",
        "--output_pickle", "./user_output/t_panel.pkl",
    ],
    "iv-estimator": [
        "--data", PANEL, "--y", "roa",
        "--endog", "it_investment_g",
        "--exog", "co_size_ln lev age",
        "--iv", "ln_gov_proc",
        "--output_pickle", "./user_output/t_iv.pkl",
    ],
    "staggered-did": [
        "--data", PANEL, "--y", "roa",
        "--t", "year", "--id", "firm_id", "--g", "first_adoption_year",
        "--cov", "~ co_size_ln + lev + age",
        "--control_group", "notyettreated",
        "--output_pickle", "./user_output/t_did.pkl",
        "--plot_path", "./user_output/t_event_study.png",
    ],
    "propensity-score-matching": [
        # 用真值已知的合成数据（真值 ATT=0.50），而不是原始学生数据：
        # 原始数据里 Paid_Subscription 与 GPA 无已知关系，无法验证估计是否无偏。
        # 同时带一个【字符串分类协变量】x2 —— pandas 3.0 里它的 dtype 是 str
        # 而非 object，正是这个 bug 的触发条件，必须留在回归里。
        "--data", "./user_data/psm_known_dgp.csv", "--y", "y",
        "--treatment", "d",
        "--covariates", "x1 x3 x2",
        "--method", "nearest", "--k", "1", "--caliper", "0.05",
        "--output_pickle", "./user_output/t_psm.pkl",
    ],
    "difference-in-discontinuities": [
        "--data", DATA, "--y", "Post_Semester_GPA",
        "--x", "Weekly_GenAI_Hours", "--cutoff", "23.31",
        "--kernel", "triangular", "--order", "1",
        "--output_pickle", "./user_output/t_rdd.pkl",
        "--output_plot", "./user_output/t_rdd.png",
    ],
    "is-theory-matcher": [
        "--query", "企业引入新系统后员工不愿意使用",
        "--top_k", "3",
        "--output", "./user_output/t_theory.md",
    ],
    "economic-database": [
        "--db", "worldbank", "--indicators", "NY.GDP.MKTP.CD",
        "--country", "CHN", "--start", "2018", "--end", "2020",
        "--output_csv", "./user_output/t_macro.csv",
    ],
    "regression-diagnostics-report": [
        "--pickles", "./user_output/t_panel.pkl",
        "--models", "面板回归",
        "--output_markdown", "./user_output/t_diag.md",
    ],
    "regression-plotter": [
        "--pickle", "./user_output/t_panel.pkl",
        "--output", "./user_output/t_coef.png",
        "--title", "系数图",
    ],
    "stargazer-exporter": [
        "--pickles", "./user_output/t_panel.pkl", "./user_output/t_psm.pkl",
        "--models", "面板回归", "PSM",
        "--title", "表1", "--output_dir", "./user_output/t_tables",
        "--formats", "latex,html,ascii",
    ],
    "markdown-to-paper": [
        "--input", "./user_output/t_diag.md",
        "--output", "./user_output/t_doc.docx",
        "--output_format", "docx",
    ],
    "survival-analysis": [
        "--data", "./user_data/survival_synthetic.csv",
        "--duration", "survival_years", "--event", "failure",
        "--covariates", "co_size_ln lev it_investment_g age",
        "--strata", "industry",
        "--output_pickle", "./user_output/t_survival.pkl",
        "--output_plot", "./user_output/t_km.png",
    ],
    "paper-writer": [
        "--research_question", "数字化转型对企业绩效的影响",
        "--data_description", "A股上市公司2010-2023年面板数据",
        "--variables", "roa,it_investment_g,co_size_ln,lev,age",
        "--theory", "dynamic_capabilities",
        "--method", "panel-regression",
        "--hypotheses", "H1:数字化转型对企业绩效有显著正向影响",
        "--pickle_results", "./user_output/t_panel.pkl",
        "--output", "./user_output/t_paper.md",
    ],
    "word-template-filler": [
        # 注意：技能脚本的 cwd 是它自己的 scripts/ 目录，
        # 所以模板路径要相对技能目录（与注册表示例一致）
        "--template", "./examples/paper_template.docx",
        "--paper", "./user_output/t_paper.md",
        "--output", "./user_output/t_paper_filled.docx",
    ],
}


# 每个技能应当产出的文件（相对项目根）——用于验证"真的生成了东西"
ARTIFACTS = {
    "data-cleaning": ["./user_output/t_cleaned.csv"],
    "variable-construction": ["./user_output/t_vars.csv"],
    "panel-regression": ["./user_output/t_panel.pkl"],
    "iv-estimator": ["./user_output/t_iv.pkl"],
    "staggered-did": ["./user_output/t_did.pkl", "./user_output/t_event_study.png"],
    "propensity-score-matching": ["./user_output/t_psm.pkl"],
    "difference-in-discontinuities": ["./user_output/t_rdd.pkl", "./user_output/t_rdd.png"],
    "is-theory-matcher": ["./user_output/t_theory.md"],
    "economic-database": ["./user_output/t_macro.csv"],
    "regression-diagnostics-report": ["./user_output/t_diag.md"],
    "regression-plotter": ["./user_output/t_coef.png"],
    "stargazer-exporter": ["./user_output/t_tables/regression_table.tex"],
    "markdown-to-paper": ["./user_output/t_doc.docx"],
    "survival-analysis": ["./user_output/t_survival.pkl", "./user_output/t_km.png"],
    "paper-writer": ["./user_output/t_paper.md"],
    "word-template-filler": ["./user_output/t_paper_filled.docx"],
}


# 数值正确性断言：合成数据的真值已知，估计值必须落在容差内。
# 这比"跑通了"强得多 —— 脚本能跑完但估计有偏，同样是失败。
# 结构: 技能 -> (pickle 产物, 系数名, 期望值, 容差)
NUMERIC_CHECKS = {
    # 合成 DGP: 真值 ATT = 0.50（朴素回归是 0.919，PSM 应还原到 0.50）
    "propensity-score-matching": ("./user_output/t_psm.pkl", "att", 0.50, 0.05),
    # 合成 DGP: 真值处理效应 = 0.70
    "staggered-did": ("./user_output/t_did.pkl", "overall_att", 0.70, 0.10),
}


def check_numeric(skill):
    """返回错误信息列表（空 = 通过）。"""
    if skill not in NUMERIC_CHECKS:
        return []
    pkl_rel, key, expected, tol = NUMERIC_CHECKS[skill]
    p = ROOT / pkl_rel.lstrip("./")
    if not p.exists():
        return [f"数值校验无法进行：产物 {pkl_rel} 不存在"]
    try:
        import pickle
        with open(p, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        return [f"数值校验无法进行：pickle 读取失败 {e}"]

    val = None
    if isinstance(data, dict):
        if key in data:
            val = data[key]
        else:
            res = data.get("results")
            if isinstance(res, dict):
                if key in res:
                    val = res[key]
                else:
                    # 系数可能在 params / coefficients 子字典里
                    for sub in ("params", "coefficients"):
                        d = res.get(sub)
                        if isinstance(d, dict) and key in d:
                            val = d[key]
                            break
    if val is None:
        return [f"数值校验失败：结果里找不到 '{key}'（keys={list(data)[:8]}）"]
    try:
        val = float(val)
    except (TypeError, ValueError):
        return [f"数值校验失败：'{key}' 不是数值: {val!r}"]
    if abs(val - expected) > tol:
        return [f"数值校验失败：{key}={val:.4f}，期望 {expected}±{tol}"]
    return []


def run(skill, args, timeout=300):
    body = json.dumps({"skill": skill, "args": args}).encode()
    req = urllib.request.Request(API, data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        # 显式绕过代理。macOS 的“系统代理”设置会被 urllib 读取（curl 不读），
        # 于是同一台机器上 curl 通、urllib 不通，很容易误判成“服务坏了”。
        # 实测踩过：系统代理指向 127.0.0.1:7993 但代理程序没在跑
        # → 连 localhost 的请求也被代理 → 全部 502 Bad Gateway。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except Exception as e:
        return {"success": False, "stderr": f"请求失败: {e}", "stdout": ""}


# stdout 里出现这些标记说明脚本内部有环节失败了。
# 仅看退出码是不够的 —— staggered-did 曾经在事件研究聚合失败时
# 打印警告、照常保存结果并返回 0，Web UI 会显示"执行成功"。
ERROR_MARKERS = ["❌", "Traceback", "失败", "无法计算", "错误"]


def main():
    print("=" * 78)
    print("全技能端到端实跑验证")
    print("=" * 78)
    results = []
    for skill, args in CASES.items():
        d = run(skill, args)
        out = (d.get("stdout") or "")
        err = (d.get("stderr") or "")
        n_lines = len([x for x in out.splitlines() if x.strip()])

        problems = []
        if not (d.get("success") and d.get("returncode") == 0):
            problems.append(f"returncode={d.get('returncode')}")
        # 假成功检测：退出码为 0 但输出里有失败标记
        for m in ERROR_MARKERS:
            if m in out:
                problems.append(f"输出含失败标记 {m!r}")
                break
        # 产物存在性检查
        for art in ARTIFACTS.get(skill, []):
            p = ROOT / art.lstrip("./")
            if not p.exists():
                problems.append(f"产物缺失 {art}")
            elif p.stat().st_size == 0:
                problems.append(f"产物为空 {art}")

        # LaTeX 表格结构校验（列数对不上会直接编译失败）
        if skill == "stargazer-exporter":
            tex = ROOT / "user_output/t_tables/regression_table.tex"
            if tex.exists():
                import subprocess
                r = subprocess.run([sys.executable, str(ROOT / "check_latex_table.py"),
                                    str(tex)], capture_output=True, text=True)
                if r.returncode != 0:
                    problems.append("LaTeX 表格结构错误（列数不一致，无法编译）")

        # 数值正确性校验（真值已知时）
        problems.extend(check_numeric(skill))

        ok = not problems
        print(f"\n{'✅' if ok else '❌'} {skill}  (stdout {n_lines} 行)")
        if not ok:
            for p in problems:
                print(f"   ⚠️  {p}")
            tail = err.strip().splitlines()[-6:] if err.strip() else []
            for t in tail:
                print(f"   | {t}")
            for line in out.splitlines():
                if any(m in line for m in ERROR_MARKERS):
                    print(f"   > {line.strip()[:120]}")
        results.append((skill, ok, n_lines, out))

    print("\n" + "=" * 78)
    passed = sum(1 for _, ok, _, _ in results if ok)
    print(f"通过 {passed} / {len(results)}")
    for skill, ok, n, _ in results:
        if not ok:
            print(f"  ❌ {skill}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
