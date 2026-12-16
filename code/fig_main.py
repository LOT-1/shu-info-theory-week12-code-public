"""图 2：五种策略在 K=3 / K=5 下的六项指标对比。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8") as f:
    res = json.load(f)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

names = ["BM25", "TF-IDF", "BM25+MMR", "Graph-BM25", "Graph-Cover"]
labels = ["BM25", "TF-IDF", "BM25+MMR", "Graph-BM25", "Graph-Cover"]
panels = [
    ("Recall", "段落召回率 ↑", (0.50, 1.0)),
    ("AllRecall", "完整证据召回率 ↑", (0.20, 1.0)),
    ("AnswerAcc", "段落答案可得性 ↑", (0.45, 0.90)),
    ("Redundancy", "冗余率 ↓", (0.09, 0.24)),
    ("Tokens", "打包正文词数 ↓", (170, 460)),
    ("Recall/1kTok", "每千词召回 ↑", (1.7, 3.9)),
]
fig, axes = plt.subplots(2, 3, figsize=(11.4, 5.8))
for ax, (metric, title, xlim) in zip(axes.ravel(), panels):
    ys = list(range(len(names)))[::-1]
    for y, n in zip(ys, names):
        v3, v5 = res[n]["3"][metric], res[n]["5"][metric]
        ax.plot([v3, v5], [y, y], color="#9a9a9a", lw=1.0, zorder=1)
        ax.scatter([v3], [y], s=42, color="#2b2b2b", zorder=3)
        ax.scatter([v5], [y], s=46, marker="D", facecolor="white",
                   edgecolor="#2b2b2b", linewidth=1.2, zorder=3)
    if metric == "Redundancy":
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=11.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.grid(axis="x", color="#e8e8e8", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    # 高亮 Graph-Cover 行
    ax.axhspan(ys[-1] - 0.42, ys[-1] + 0.42, color="#e6e6e6", zorder=0)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color("#1a1a1a")

handles = [
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2b2b2b",
               markersize=7, label="三段预算 (K=3)"),
    plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white",
               markeredgecolor="#2b2b2b", markersize=7, label="五段预算 (K=5)"),
]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10.5,
           bbox_to_anchor=(0.5, 0.995))
fig.tight_layout(rect=[0, 0, 1, 0.955])
out = os.path.join(ROOT, "figures", "fig_main_cn.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)