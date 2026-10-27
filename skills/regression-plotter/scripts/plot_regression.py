#!/usr/bin/env python3
"""
plot_regression.py — 学术级回归系数森林图生成
"""
import argparse, warnings
warnings.filterwarnings('ignore')
import pickle, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def _to_dict(s):
    """把 Series / dict / None 统一成 {变量名: float}。"""
    if s is None:
        return {}
    try:
        items = s.items()
    except AttributeError:
        return {}
    out = {}
    for k, v in items:
        try:
            out[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def extract_results(pkl_path):
    """把任意形态的回归结果归一化为三个 dict。

    支持三类来源：
      1. linearmodels / statsmodels 的结果对象
         （linearmodels 的 .summary 是【属性】不是方法，调用会报
          "'Summary' object is not callable"）
      2. 新版技能保存的纯 dict：
         {"params": {...}, "std_errors": {...}, "pvalues": {...}}
      3. 外面包了一层 {"results": {...}} 的载荷
    """
    obj = load_pickle(pkl_path)

    # ── dict 形态 ──
    if isinstance(obj, dict):
        inner = obj
        if isinstance(obj.get('results'), dict):
            inner = obj['results']
        coeffs = _to_dict(inner.get('coefficients')) or _to_dict(inner.get('params'))
        ses = _to_dict(inner.get('std_errors'))
        pvals = _to_dict(inner.get('pvalues'))
        return {'coefficients': coeffs, 'standard_errors': ses, 'pvalues': pvals}

    # ── 结果对象形态 ──
    coeffs = _to_dict(getattr(obj, 'params', None))
    if coeffs:
        ses = _to_dict(getattr(obj, 'std_errors', None))
        if not ses:
            ses = _to_dict(getattr(obj, 'bse', None))
        pvals = _to_dict(getattr(obj, 'pvalues', None))
        return {'coefficients': coeffs, 'standard_errors': ses, 'pvalues': pvals}

    return {'coefficients': {}, 'standard_errors': {}, 'pvalues': {}}

def make_forest(pickles_models, rename_map, title, output, width=6, height=4):
    fig, ax = plt.subplots(figsize=(width, height))
    y_labels, coefs, ses, colors = [], [], [], []

    color_map = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i, (pkl_path, model_name) in enumerate(pickles_models):
        res = extract_results(pkl_path)
        coeff_map = res.get('coefficients') or {}
        se_map = res.get('standard_errors') or {}
        if not coeff_map:
            print(f'⚠️ [警告] {pkl_path} 未解析出系数，已跳过')
            continue
        for var, c in coeff_map.items():
            if var.lower() == 'intercept':
                continue
            y_labels.append(f'{model_name} {var}')
            coefs.append(c)
            ses.append(se_map.get(var, 0.0) or 0.0)
            colors.append(color_map[i % len(color_map)])

    if not coefs:
        raise SystemExit('❌ [错误] 未能从任何结果文件中提取到系数，无法绘图。')

    ax.errorbar(coefs, range(len(coefs)), xerr=[1.96*s for s in ses],
                 fmt='o', capsize=4, color='steelblue', markersize=6)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)
    ax.set_xlabel('Coefficient (95% CI)', fontsize=10)
    if title:
        ax.set_title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(output, dpi=300, bbox_inches='tight')
    print(f'\n📈 森林图已保存: {output}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pickle', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--rename')
    parser.add_argument('--title')
    parser.add_argument('--width', type=float, default=6)
    parser.add_argument('--height', type=float, default=4)
    parser.add_argument('--format', default='png', choices=['png','pdf','both'])
    args = parser.parse_args()

    model_name = args.pickle.split('/')[-1].replace('.pkl','')
    make_forest([(args.pickle, model_name)],
                {}, args.title, args.output,
                args.width, args.height)
    if args.format in ('pdf','both'):
        plt.savefig(args.output.replace('.png','.pdf'), dpi=300)
    print('✅ 完成')

if __name__ == '__main__':
    main()