#!/usr/bin/env python3
"""
修正 skills_registry.py 中与实际脚本 argparse 定义不符的条目。

背景：注册表的 example 是 Web UI 面板预填参数与 LLM 调用提示的来源。
审计发现 16 个技能里 14 个的示例参数与脚本实际定义对不上（未知参数、漏必填参数），
用户在 UI 里点"运行"会直接报 argparse 错误。

本脚本按各脚本真实的 argparse 定义重写 required_args / optional_args / example。
"""
import re
from pathlib import Path

REG = Path("/Users/wanzhengyu/myclawapps/OpenISClaw/skills/agent-loop/skills_registry.py")
SKILLS_BASE = Path("/Users/wanzhengyu/myclawapps/OpenISClaw/skills")

# ── 各技能的真实参数定义（已用脚本源码核对）────────────────────────────
# 格式: 技能名 -> (脚本相对路径, 必填参数, 可选参数, 示例参数列表)
# 示例参数里的 {data}/{out} 会在生成时替换为真实路径
SPECS = {
    "data-cleaning": (
        "data-cleaning/scripts/data_cleaning.py",
        ["--data", "--entity", "--time", "--output_csv"],
        ["--missing_strategy", "--winsorize", "--report_path"],
        ["--data", "./user_data/panel.csv", "--entity", "firm_id", "--time", "year",
         "--missing_strategy", "interpolate", "--winsorize", "yes,0.01,0.99",
         "--output_csv", "./user_output/panel_cleaned.csv",
         "--report_path", "./user_output/cleaning_report.txt"],
    ),
    "variable-construction": (
        "variable-construction/scripts/build_variables.py",
        ["--data", "--entity", "--time", "--operations", "--output_csv"],
        [],
        ["--data", "./user_data/panel.csv", "--entity", "firm_id", "--time", "year",
         "--operations", "roa:lag1:roa_l1|roa:diff:roa_d1|roa:demean:roa_dm",
         "--output_csv", "./user_output/panel_with_vars.csv"],
    ),
    "regression-plotter": (
        "regression-plotter/scripts/plot_regression.py",
        ["--pickle", "--output"],
        ["--rename", "--title", "--width", "--height", "--format"],
        ["--pickle", "./user_output/panel_results.pkl",
         "--output", "./user_output/coef_plot.png",
         "--title", "回归系数及其95%置信区间",
         "--rename", "it_investment_g:IT投资,co_size_ln:企业规模"],
    ),
    "regression-diagnostics-report": (
        "regression-diagnostics-report/scripts/generate_diagnostics_report.py",
        ["--pickles", "--models", "--output_markdown"],
        ["--plots", "--rename", "--title", "--output_latex"],
        ["--pickles", "./user_output/panel_results.pkl", "./user_output/iv_results.pkl",
         "--models", "双向固定效应", "工具变量回归",
         "--title", "回归诊断报告",
         "--output_markdown", "./user_output/diagnostics_report.md"],
    ),
    "economic-database": (
        "economic-database/scripts/fetch_macro_data.py",
        ["--db", "--indicators", "--start", "--end", "--output_csv"],
        ["--country", "--freq", "--merge_with", "--merge_key", "--output_pickle"],
        ["--db", "worldbank", "--indicators", "NY.GDP.MKTP.CD,FP.CPI.TOTL.ZG",
         "--country", "CHN", "--start", "2010", "--end", "2023",
         "--output_csv", "./user_output/macro_data.csv"],
    ),
    "paper-writer": (
        "paper-writer/scripts/paper_writer.py",
        ["--research_question", "--data_description", "--theory", "--method"],
        ["--variables", "--hypotheses", "--pickle_results", "--diagnostics",
         "--literature", "--language", "--output"],
        ["--research_question", "数字化转型对企业绩效的影响",
         "--data_description", "A股上市公司2010-2023年面板数据",
         "--variables", "roa,digital_transformation,firm_size,leverage,age",
         "--theory", "dynamic_capabilities",
         "--method", "TWFE",
         "--hypotheses", "H1:数字化转型对企业绩效有显著正向影响",
         "--pickle_results", "./user_output/panel_results.pkl",
         "--output", "./user_output/paper.md"],
    ),
    "markdown-to-paper": (
        "markdown-to-paper/scripts/converter.py",
        ["--input", "--output", "--output_format"],
        ["--reference", "--template"],
        ["--input", "./user_output/paper.md",
         "--output", "./user_output/paper.docx",
         "--output_format", "docx"],
    ),
    "word-template-filler": (
        "word-template-filler/scripts/filler.py",
        ["--template", "--paper", "--output"],
        ["--pdf"],
        ["--template", "./examples/paper_template.docx",
         "--paper", "./user_output/paper.md",
         "--output", "./user_output/paper_filled.docx"],
    ),
    "stargazer-exporter": (
        "stargazer-exporter/scripts/generate_table.py",
        ["--pickles", "--output_dir"],
        ["--models", "--rename", "--title", "--formats"],
        ["--pickles", "./user_output/panel_results.pkl", "./user_output/iv_results.pkl",
         "--models", "双向固定效应", "工具变量回归",
         "--rename", "it_investment_g:IT投资,co_size_ln:企业规模,roa:企业绩效",
         "--title", "表1：数字化转型对企业绩效的影响",
         "--output_dir", "./user_output",
         "--formats", "latex,html,docx"],
    ),
    "is-theory-matcher": (
        "is-theory-matcher/scripts/matcher.py",
        ["--query"],
        ["--top_k", "--min_score", "--output", "--format"],
        ["--query", "企业数字化转型对组织结构的影响",
         "--top_k", "3",
         "--output", "./user_output/theory_match.md"],
    ),
    # ── 以下三个脚本原先缺失（只有 SKILL.md），已实现 ──
    "difference-in-discontinuities": (
        "difference-in-discontinuities/scripts/rdd_analysis.py",
        ["--data", "--y", "--x", "--cutoff", "--output_pickle"],
        ["--fuzzy", "--kernel", "--bandwidth", "--order", "--output_plot"],
        ["--data", "./user_data/rdd_data.csv", "--y", "roa", "--x", "gov_proc_ratio",
         "--cutoff", "0.5", "--fuzzy", "digital_adoption",
         "--kernel", "triangular", "--order", "1",
         "--output_pickle", "./user_output/rdd_results.pkl",
         "--output_plot", "./user_output/rdd_plot.png"],
    ),
    "propensity-score-matching": (
        "propensity-score-matching/scripts/psm_analysis.py",
        ["--data", "--y", "--treatment", "--covariates", "--output_pickle"],
        ["--method", "--k", "--caliper"],
        ["--data", "./user_data/psm_data.csv", "--y", "roa",
         "--treatment", "digital_adoption",
         "--covariates", "co_size_ln lev age it_investment_g",
         "--method", "nearest", "--k", "3", "--caliper", "0.05",
         "--output_pickle", "./user_output/psm_results.pkl"],
    ),
    "survival-analysis": (
        "survival-analysis/scripts/survival_analysis.py",
        ["--data", "--duration", "--event", "--covariates", "--output_pickle"],
        ["--strata", "--output_plot"],
        ["--data", "./user_data/survival_data.csv",
         "--duration", "survival_years", "--event", "failure",
         "--covariates", "co_size_ln lev it_investment_g age",
         "--strata", "industry",
         "--output_pickle", "./user_output/survival_results.pkl",
         "--output_plot", "./user_output/km_curve.png"],
    ),
}


def script_args(script_path: Path):
    """从脚本源码解析 argparse 定义。"""
    src = script_path.read_text(encoding="utf-8")
    opts = {}
    for m in re.finditer(r"add_argument\(\s*['\"](--[a-zA-Z0-9_\-]+)['\"]([^)]*)", src, re.S):
        opts[m.group(1)] = "required=True" in m.group(2)
    return opts


def main():
    src = REG.read_text(encoding="utf-8")
    changed = []

    for skill, (rel, required, optional, example_args) in SPECS.items():
        script_path = SKILLS_BASE / rel
        actual = script_args(script_path)

        # 先验证 SPECS 与脚本实际一致，避免我自己写错
        for a in required + optional:
            if a not in actual:
                raise SystemExit(f"❌ {skill}: 参数 {a} 在脚本 {rel} 中不存在")
        for a, is_req in actual.items():
            if is_req and a not in required:
                raise SystemExit(f"❌ {skill}: 脚本中 {a} 是必填，但 SPECS 未列出")
        if required != [a for a, r in actual.items() if r]:
            print(f"  ⚠️  {skill} 必填顺序不同（脚本: {[a for a,r in actual.items() if r]}）")

        # 定位该技能的条目块
        m = re.search(rf'"{re.escape(skill)}": \{{.*?\n    \}},\n', src, re.S)
        if not m:
            print(f"⚠️  找不到条目 {skill}")
            continue
        block = m.group(0)

        def fmt_args(lst, desc_map=None):
            if not lst:
                return "{}"
            items = ",\n".join(
                f'            "{a}": "{desc_map.get(a, "")}"' if desc_map else f'            "{a}": ""'
                for a in lst)
            return "{\n" + items + ",\n        }"

        # 保留原有中文说明（从旧块里抓），没有就用空串
        old_req = re.search(r'"required_args": \{(.*?)\},\n', block, re.S)
        old_opt = re.search(r'"optional_args": \{(.*?)\},\n', block, re.S)

        def old_desc(section):
            out = {}
            if not section:
                return out
            for mm in re.finditer(r'"(--[a-zA-Z0-9_\-]+)":\s*"([^"]*)"', section.group(1)):
                out[mm.group(1)] = mm.group(2)
            return out

        req_desc = old_desc(old_req)
        opt_desc = old_desc(old_opt)

        new_block = block
        # required_args
        new_block = re.sub(
            r'"required_args": \{.*?\},',
            f'"required_args": {fmt_args(required, req_desc)},',
            new_block, count=1, flags=re.S)
        # optional_args
        new_block = re.sub(
            r'"optional_args": \{.*?\},',
            f'"optional_args": {fmt_args(optional, opt_desc)},',
            new_block, count=1, flags=re.S)
        # example
        script_abs = str(script_path)
        ex = " ".join(
            f'"{a}"' if (" " in a or a.startswith("{") or a.endswith("}") or "," in a)
            else a
            for a in example_args)
        ex_block = (f'        "example": (\n'
                    f"            f'python {script_abs} '\n"
                    + "".join(f"            {ex_line!r} + ' '\n" for ex_line in _split_example(example_args))
                    + "        ),\n")
        new_block = re.sub(r'        "example": \(\n(?:.*?\n)*?        \),\n', ex_block, new_block, count=1)

        src = src.replace(block, new_block)
        changed.append(skill)

    REG.write_text(src, encoding="utf-8")
    print(f"✅ 已修正 {len(changed)} 个技能条目: {', '.join(changed)}")


def _split_example(args):
    """把示例参数列表切成若干字符串片段，便于生成易读的 f-string 拼接。"""
    out = []
    buf = []
    i = 0
    while i < len(args):
        a = args[i]
        if a.startswith("--"):
            if buf:
                out.append(" ".join(buf))
                buf = []
            key = a
            val = args[i + 1] if i + 1 < len(args) else ""
            out.append(f"{key} {val}" if val else key)
            i += 2
        else:
            buf.append(a)
            i += 1
    if buf:
        out.append(" ".join(buf))
    return out


if __name__ == "__main__":
    main()
