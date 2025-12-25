# experiments/exp1_coverage/plot_distribution.py
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib import font_manager

def plot_freq_curve(real_csv, gen_csv, out_path):
    real = pd.read_csv(real_csv).sort_values("freq", ascending=False)
    gen = pd.read_csv(gen_csv).sort_values("freq", ascending=False)

    font_path = "/home/honghk/honghk_nfs_data/Risk_Finance/data_generation/STHeiti-Medium.ttc"
    font_prop = font_manager.FontProperties(fname=font_path)
    plt.figure(figsize=(6, 4))
    plt.plot(range(len(real)), real["freq"], label="Real", linewidth=2)
    plt.plot(range(len(gen)), gen["freq"], label="Generated (D0)", linewidth=2)

    plt.yscale("log")
    plt.xlabel("风险指标排序（按频次降序）", fontproperties=font_prop)
    plt.ylabel("样本频次（对数刻度）", fontproperties=font_prop)
    plt.title("三级风险指标样本频次分布对比", fontproperties=font_prop)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
