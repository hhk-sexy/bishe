# experiments/exp4_difficulty/exp4_report.py
import os
import json
import argparse
from collections import Counter, defaultdict

import pandas as pd
import matplotlib.pyplot as plt

import ast

def parse_dict_from_string(x):
    """
    把 Python dict 字符串 转成 dict
    失败或不是 dict → 抛异常
    """
    if not isinstance(x, str):
        raise TypeError(f"Expected str, got {type(x)}")

    s = x.strip()
    if not s:
        raise ValueError("Empty string")

    obj = ast.literal_eval(s)

    if not isinstance(obj, dict):
        raise TypeError(f"Parsed object is not dict, got {type(obj)}")

    return obj

def parse_maybe_python_dict(x, default=None):
    if default is None:
        default = {}

    if isinstance(x, (dict, list)):
        return x

    if not isinstance(x, str):
        return default

    s = x.strip()
    if not s:
        return default

    # 先尝试 JSON
    try:
        return json.loads(s)
    except Exception:
        pass

    # 再尝试 Python 字面量
    try:
        return ast.literal_eval(s)
    except Exception:
        return default


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def parse_json_cell(x, default=None):
    # if default is None:
    #     default = {}
    # if x is None:
    #     return default
    # if isinstance(x, (dict, list)):
    #     return x
    # s = str(x).strip()
    # if not s:
    #     return default
    # print(x)
    
    try:
        return json.loads(str(x).strip())
    except Exception:
        return default


def mean_std(xs):
    if not xs:
        return 0.0, 0.0
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return m, v ** 0.5


def latex_escape(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    return (s.replace("\\", r"\textbackslash{}")
             .replace("&", r"\&")
             .replace("%", r"\%")
             .replace("#", r"\#")
             .replace("_", r"\_")
             .replace("{", r"\{")
             .replace("}", r"\}")
             .replace("^", r"\textasciicircum{}")
             .replace("~", r"\textasciitilde{}"))


def write_tex_main_table(out_tex, stats):
    content = []
    content.append(r"\begin{table}[htbp]")
    content.append(r"  \centering")
    content.append(r"  \caption{难度增强有效性（LLM Judge 难度评分统计）}")
    content.append(r"  \label{tab:exp34_4_main}")
    content.append(r"  \begin{tabular}{lccccc}")
    content.append(r"    \toprule")
    content.append(r"    指标 & D0 & D1 & D2 & D3 & 备注 \\")
    content.append(r"    \midrule")
    content.append(
        f'    平均得分 $\mu$ & {stats["mean"]["D0"]:.3f} & {stats["mean"]["D1"]:.3f} & {stats["mean"]["D2"]:.3f} & {stats["mean"]["D3"]:.3f} & 1--5 分，越高越难 \\\\'
    )
    content.append(
        f'    标准差 $\sigma$ & {stats["std"]["D0"]:.3f} & {stats["std"]["D1"]:.3f} & {stats["std"]["D2"]:.3f} & {stats["std"]["D3"]:.3f} & 分布离散程度 \\\\'
    )
    content.append(r"    \midrule")
    content.append(
        f'    单调性通过率 & \\multicolumn{{4}}{{c}}{{{stats["monotonic_rate"]:.3f}}} & $score(D0)\le score(D1)\le score(D2)\le score(D3)$ \\\\'
    )
    content.append(
        f'    平均难度增量 & \\multicolumn{{4}}{{c}}{{{stats["mean_gap_D3_D0"]:.3f}}} & $\mu(D3)-\mu(D0)$ \\\\'
    )
    content.append(
        f'    样本量 & \\multicolumn{{4}}{{c}}{{{stats["n"]}}} & 统计样本数 \\\\'
    )
    content.append(r"    \bottomrule")
    content.append(r"  \end{tabular}")
    content.append(r"\end{table}")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(content) + "\n")


def write_tex_whyharder(out_tex, why_counter, topk=15):
    rows = why_counter.most_common(topk)
    content = []
    content.append(r"\begin{table}[htbp]")
    content.append(r"  \centering")
    content.append(r"  \caption{难度增强原因（WhyHarder）高频要点统计（Top-" + str(topk) + r")}")
    content.append(r"  \label{tab:exp34_4_whyharder}")
    content.append(r"  \begin{tabular}{p{0.75\linewidth} r}")
    content.append(r"    \toprule")
    content.append(r"    要点 & 频次 \\")
    content.append(r"    \midrule")
    for k, v in rows:
        content.append(f"    {latex_escape(k)} & {v} \\\\")
    content.append(r"    \bottomrule")
    content.append(r"  \end{tabular}")
    content.append(r"\end{table}")
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(content) + "\n")


def write_tex_figs(out_tex, out_dir):
    content = rf"""
\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.75\linewidth]{{{latex_escape(os.path.join(out_dir, "difficulty_score_mean.pdf"))}}}
  \caption{{不同难度层级的平均得分（均值$\pm$标准差）}}
  \label{{fig:exp34_4_score_mean}}
\end{{figure}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.75\linewidth]{{{latex_escape(os.path.join(out_dir, "difficulty_score_boxplot.pdf"))}}}
  \caption{{不同难度层级的得分分布（箱线图）}}
  \label{{fig:exp34_4_score_boxplot}}
\end{{figure}}

\begin{{figure}}[htbp]
  \centering
  \includegraphics[width=0.55\linewidth]{{{latex_escape(os.path.join(out_dir, "difficulty_monotonic_rate.pdf"))}}}
  \caption{{难度单调性通过率（MonotonicOK）}}
  \label{{fig:exp34_4_monotonic}}
\end{{figure}}
""".strip() + "\n"
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=15)
    args = ap.parse_args()

    out_dir = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp4_difficulty/outputs/report"
    ensure_dir(out_dir)

    df = pd.read_csv(
        "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/experiments/exp4_difficulty/outputs/difficulty_judge_scores_why.csv"
    )

    # ===== column check =====
    required_cols = ["D0", "D1", "D2", "D3", "monotonic_ok"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # optional why_harder
    c_why = "why_harder" if "why_harder" in df.columns else None
    c_mono = "monotonic_ok"

    # force numeric
    for d in ["D0", "D1", "D2", "D3"]:
        df[d] = pd.to_numeric(df[d], errors="coerce")

    scores_by_diff = defaultdict(list)
    why_counter = Counter()

    mono_ok = 0
    n = len(df)

    # ===== main loop =====
    for _, row in df.iterrows():
        for d in ["D0", "D1", "D2", "D3"]:
            v = row[d]
            if pd.notna(v):
                scores_by_diff[d].append(float(v))

        mono = row[c_mono]
        if isinstance(mono, str):
            mono = mono.strip().lower() in ("true", "1", "yes")
        mono_ok += 1 if bool(mono) else 0
       
        if c_why is not None:
            # print(row[c_why])
            why = parse_json_cell(row[c_why])
            why = parse_maybe_python_dict(row[c_why])
            print(type(why))
            if isinstance(why, dict):
                print(why)
                for dk in ["D1", "D2", "D3"]:
                    bullets = why.get(dk, [])
                    print(bullets)
                    if isinstance(bullets, list):
                        print(bullets)
                        for b in bullets:
                            b = str(b).strip()
                            if b:
                                why_counter[b] += 1
                                print(1111)

    mean = {}
    std = {}
    for d in ["D0", "D1", "D2", "D3"]:
        m, s = mean_std(scores_by_diff.get(d, []))
        mean[d] = m
        std[d] = s

    stats = {
        "n": n,
        "monotonic_rate": mono_ok / n if n > 0 else 0.0,
        "mean": mean,
        "std": std,
        "mean_gap_D3_D0": mean["D3"] - mean["D0"],
    }

    # ===== save json =====
    with open(os.path.join(out_dir, "difficulty_summary.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ===== plots =====
    xs = ["D0", "D1", "D2", "D3"]

    plt.figure()
    plt.errorbar(xs, [mean[d] for d in xs], yerr=[std[d] for d in xs], marker="o")
    plt.ylim(1, 5)
    plt.xlabel("Difficulty level")
    plt.ylabel("Score (1–5)")
    plt.title("Difficulty score mean ± std")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "difficulty_score_mean.pdf"))
    plt.close()

    plt.figure()
    plt.boxplot([scores_by_diff[d] for d in xs], labels=xs, showfliers=False)
    plt.ylim(1, 5)
    plt.xlabel("Difficulty level")
    plt.ylabel("Score (1–5)")
    plt.title("Difficulty score distribution (boxplot)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "difficulty_score_boxplot.pdf"))
    plt.close()

    plt.figure()
    plt.bar(["MonotonicOK", "NotOK"], [stats["monotonic_rate"], 1 - stats["monotonic_rate"]])
    plt.ylim(0, 1)
    plt.ylabel("Rate")
    plt.title("Monotonicity check")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "difficulty_monotonic_rate.pdf"))
    plt.close()

    # ===== LaTeX =====
    write_tex_main_table(os.path.join(out_dir, "exp34_4_main.tex"), stats)
    write_tex_whyharder(os.path.join(out_dir, "exp34_4_whyharder_top.tex"), why_counter, topk=args.topk)
    write_tex_figs(os.path.join(out_dir, "exp34_4_figs.tex"), out_dir)

    print(f"[OK] Wrote report to: {out_dir}")
    print(" - difficulty_summary.json")
    print(" - difficulty_score_mean.pdf / difficulty_score_boxplot.pdf / difficulty_monotonic_rate.pdf")
    print(" - exp34_4_main.tex / exp34_4_whyharder_top.tex / exp34_4_figs.tex")


if __name__ == "__main__":
    main()
