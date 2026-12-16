"""图 5：两种抽取式阅读器上的端到端 F1，以及三项输入侧诊断。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "e2e_ci.json"), encoding="utf-8") as f:
    e2e = json.load(f)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

strategies = ["BM25", "Graph-BM25", "Graph-Cover"]
disp = ["BM25", "Graph-BM25", "Graph-Cover"]
keys = {"BM25": "f1_base", "Graph-BM25": "graph_f1", "Graph-Cover": "f1_sel"}
shades = ["white", "#bdbdbd", "#3b3b3b"]

fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
ax = axes[0]
ys = list(range(len(e2e)))[::-1]
for y, rec, reader in zip(ys, e2e, ["BERT-base", "DistilBERT"]):
    for j, s in enumerate(strategies):
        v = rec[keys[s]]
        ax.barh(y + (1 - j) * 0.24, v, height=0.22, color=shades[j],
                edgecolor="#333333", linewidth=0.8)
        ax.text(v + 0.004, y + (1 - j) * 0.24, "%.3f" % v, va="center", fontsize=8.1)
ax.set_yticks(ys)
ax.set_yticklabels(["BERT-base", "DistilBERT-SQuAD2"], fontsize=10)
ax.set_ylim(-0.45, 1.45)
ax.set_xlim(0, 0.33)
ax.set_title("(a) 端到端 F1", fontsize=11.5)
ax.set_xlabel("F1（越高越好）", fontsize=10)
ax.grid(axis="x", color="#e8e8e8", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax = axes[1]
metric_rows = [
    ("aic_base", "aic_sel", "答案在输入中"),
    ("sic_base", "sic_sel", "支持段覆盖率"),
    ("sent_cov_base", "sent_cov_sel", "金标句覆盖率"),
]
xs = list(range(len(metric_rows)))
for j, (base_key, sel_key, _) in enumerate(metric_rows):
    b = e2e[0][base_key]
    g = e2e[0][sel_key]
    ax.bar(j - 0.18, b, width=0.34, color="white", edgecolor="#333333", linewidth=0.9)
    ax.bar(j + 0.18, g, width=0.34, color="#3b3b3b", edgecolor="#333333", linewidth=0.9)
    ax.text(j - 0.18, b + 0.012, "%.3f" % b, ha="center", fontsize=8.3)
    ax.text(j + 0.18, g + 0.012, "%.3f" % g, ha="center", fontsize=8.3)
ax.set_xticks(xs)
ax.set_xticklabels([x[2] for x in metric_rows], fontsize=9.6)
ax.set_ylim(0, 0.92)
ax.set_title("(b) 输入侧诊断（两阅读器共用同一打包）", fontsize=11.5)
ax.set_ylabel("题比例", fontsize=10)
ax.grid(axis="y", color="#e8e8e8", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#333333", label="BM25"),
    plt.Rectangle((0, 0), 1, 1, facecolor="#3b3b3b", edgecolor="#333333", label="Graph-Cover"),
], frameon=False, fontsize=9, loc="upper left")

fig.tight_layout()
out = os.path.join(ROOT, "figures", "fig_e2e_cn.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)