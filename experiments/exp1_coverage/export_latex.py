# experiments/exp1_coverage/export_latex.py
def export_coverage_table(real_cov, gen_cov, path):
    tex = rf"""
\begin{{table}}[htbp]
\centering
\caption{{三级风险指标覆盖情况对比}}
\label{{tab:label_coverage}}
\begin{{tabular}}{{lccc}}
\toprule
数据集 & 三级指标总数 & 覆盖指标数 & 覆盖率 \\
\midrule
真实数据 & {real_cov['total_labels']} & {real_cov['covered_labels']} & {real_cov['coverage']:.2%} \\
生成数据 D0 & {gen_cov['total_labels']} & {gen_cov['covered_labels']} & {gen_cov['coverage']:.2%} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(tex)
