#!/usr/bin/env python3
"""
技能注册表与脚本参数一致性审计。

背景：注册表里的 example 是 Web UI 面板预填参数的来源。
如果 example 里的参数名/必填项与脚本实际的 argparse 定义对不上，
用户在 UI 里点"运行"就会直接报错 —— 面板实际是坏的。

审计三类问题：
  1. example 里用了脚本不存在的参数（--output vs --output_csv）
  2. example 漏了脚本的必填参数（--entity / --time 等）
  3. example 里的数据文件路径在 user_data 里不存在
另外还审计 **SKILL.md 文档** 里写的参数名 —— 文档是用户手敲命令的依据，
文档写了脚本不支持的参数，用户照着敲就会报错（已真实发生过两处：
is-theory-matcher 的 --verbose、markdown-to-paper 的 --format_config/--latex_preamble）。
"""
import importlib.util
import re
import shlex
import sys
from pathlib import Path

ROOT = Path("/Users/wanzhengyu/myclawapps/OpenISClaw")
SKILLS_BASE = ROOT / "skills"
REGISTRY = SKILLS_BASE / "agent-loop" / "skills_registry.py"

# 示例里通用的占位数据文件名 —— 用户会替换成自己的数据，不算缺陷
PLACEHOLDER_DATA = {
    "panel.csv", "did_panel.csv", "rdd_data.csv",
    "psm_data.csv", "survival_data.csv", "data.csv",
}


def load_registry():
    spec = importlib.util.spec_from_file_location("skills_registry", REGISTRY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SKILLS


def script_args(script_path: Path):
    """静态解析脚本的 argparse 定义，返回 (所有选项, 必填选项)。"""
    try:
        src = script_path.read_text(encoding="utf-8")
    except Exception:
        return None, None
    opts = set()
    required = set()
    # add_argument('--foo', ...) / add_argument("--foo-bar", required=True, ...)
    for m in re.finditer(r"add_argument\(\s*['\"](--[a-zA-Z0-9_\-]+)['\"]", src):
        opts.add(m.group(1))
    for m in re.finditer(r"add_argument\(\s*['\"](--[a-zA-Z0-9_\-]+)['\"][^)]*?required\s*=\s*True", src, re.S):
        required.add(m.group(1))
    return opts, required


def all_script_args(skill_dir: Path):
    """技能目录下【所有】脚本的 argparse 选项并集。

    重要：有些技能是【多脚本】的（paper-writer 有 latex_compiler / latex_writer /
    literature_fetcher / outline_generator / paper_writer 五个），
    而注册表只指向其中一个主脚本。SKILL.md 记录整个工具集是合理的，
    所以查文档漂移时必须用并集，只查主脚本会误报。
    """
    opts = set()
    scripts_dir = skill_dir / "scripts"
    if not scripts_dir.exists():
        return opts
    for sc in sorted(scripts_dir.glob("*.py")):
        o, _ = script_args(sc)
        if o:
            opts |= o
    return opts


def main():
    skills = load_registry()
    data_dir = ROOT / "user_data"
    problems = 0

    print("=" * 78)
    print(f"{'技能':<32} {'问题'}")
    print("=" * 78)

    for key, meta in sorted(skills.items()):
        script = Path(meta.get("script", ""))
        if not script.is_absolute():
            script = SKILLS_BASE / script.lstrip("/")
        example = meta.get("example", "")

        if not script.exists():
            print(f"❌ {key}: 脚本不存在 {script}")
            problems += 1
            continue

        opts, required = script_args(script)
        if opts is None:
            print(f"⚠️  {key}: 无法解析脚本参数")
            continue

        # 只看 example 里传给脚本的部分
        try:
            toks = shlex.split(example)
        except ValueError:
            toks = example.split()
        used = {t for t in toks if t.startswith("--")}

        issues = []
        # 1. example 用了不存在的参数
        unknown = sorted(u for u in used if u not in opts)
        if unknown:
            issues.append(f"未知参数 {unknown}")
        # 2. example 漏了必填参数
        missing = sorted(r for r in (required or set()) if r not in used)
        if missing:
            issues.append(f"漏必填参数 {missing}")
        # 3. example 引用的数据文件不存在
        #    注意：panel.csv / did_panel.csv 这类是【示例占位名】，
        #    用户会换成自己的数据文件，不算 bug。只有指向本项目真实数据集
        #    的路径缺失才算问题。
        for t in toks:
            if t.startswith("./user_data/"):
                name = t[len("./user_data/"):]
                f = data_dir / name
                if not f.exists() and name not in PLACEHOLDER_DATA:
                    issues.append(f"数据文件不存在: {t}")

        if issues:
            problems += 1
            print(f"❌ {key}")
            for i in issues:
                print(f"      · {i}")
        else:
            print(f"✅ {key}")

    # ── 文档一致性：SKILL.md 里写了脚本不支持的参数 ──
    print()
    print("=" * 78)
    print(f"{'技能':<32} {'SKILL.md 文档'}")
    print("=" * 78)
    doc_problems = 0
    for key, meta in sorted(skills.items()):
        script = Path(meta.get("script", ""))
        if not script.is_absolute():
            script = SKILLS_BASE / script.lstrip("/")
        if not script.exists():
            continue
        opts, _ = script_args(script)
        if opts is None:
            continue
        # 技能根目录 = scripts/ 的上一级
        skill_dir = script.parent.parent
        doc = skill_dir / "SKILL.md"
        if not doc.exists():
            print(f"⚠️  {key}: 无 SKILL.md")
            continue
        # 用技能目录下【所有】脚本的参数并集比对（多脚本技能会误报）
        doc_opts = all_script_args(skill_dir)
        try:
            text = doc.read_text(encoding="utf-8")
        except Exception:
            continue
        used = set(re.findall(r"--[a-z][a-z0-9_-]+", text)) - {"--help"}
        bad = sorted(used - doc_opts)
        if bad:
            doc_problems += 1
            print(f"❌ {key}")
            print(f"      · SKILL.md 写了脚本不支持的参数: {bad}")
        else:
            print(f"✅ {key}")
    problems += doc_problems

    print("=" * 78)
    print(f"共 {len(skills)} 个技能，{problems} 个有问题"
          f"（含 {doc_problems} 个文档参数漂移）")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
