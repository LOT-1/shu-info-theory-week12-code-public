"""图 4：留出集上的消融与熵降权重敏感性（配对差值与 95% 区间）。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(ROOT, "results", "bootstrap_ci.json"), encoding="utf-8") as f:
    rows = json.load(f)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

base = next(r for r in rows if r["a"] == "Graph-Cover" and r["b"] == "BM25"
            and r["K"] == "3" and r["metric"] == "Recall")
with open(os.path.join(ROOT, "results", "results.json"), encoding="utf-8") as f:
    base_recall = json.load(f)["Graph-Cover"]["3"]["Recall"]

spec = [
    ("去掉图支持项", "Graph-Cover w/o graph", "Graph-Cover"),
    ("去掉题干覆盖项", "Graph-Cover w/o q-entity", "Graph-Cover"),
    ("去掉新颖度项", "Graph-Cover w/o novelty", "Graph-Cover"),
    ("熵降权重 0.10", "Graph-Cover+dh.10", "Graph-Cover"),
    ("熵降权重 0.35", "Graph-Cover+dh.35", "Graph-Cover"),
    ("仅熵降项（其余归零）", "Seed+dh", "Graph-Cover"),
]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
ys = list(range(len(spec)))[::-1]
ax.axvline(0, color="#999999", lw=1.0, ls="--", zorder=1)
for y, (label, a, b) in zip(ys, spec):
    r = next(x for x in rows if x["a"] == a and x["b"] == b
             and x["K"] == "3" and x["metric"] == "Recall")
    sig = r["lo"] > 0 or r["hi"] < 0
    ax.plot([r["lo"], r["hi"]], [y, y], color="#444444", lw=1.6, zorder=2)
    ax.scatter([r["diff"]], [y], s=55, marker="s",
               facecolor="#333333" if sig else "white",
               edgecolor="#333333", linewidth=1.3, zorder=3)
    ax.text(0.045, y, "%+.3f  [%+.3f, %+.3f]" % (r["diff"], r["lo"], r["hi"]),
            va="center", ha="left", fontsize=9.2)
ax.set_yticks(ys)
ax.set_yticklabels([x[0] for x in spec], fontsize=9.8)
ax.set_xlim(-0.30, 0.20)
ax.set_xlabel("相对 Graph-Cover 的段落召回差值（负值表示下降）", fontsize=10.5)
ax.set_title("留出集消融：Graph-Cover 基准召回 %.3f（K=3）" % base_recall, fontsize=11.5)
ax.grid(axis="x", color="#e8e8e8", lw=0.6)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.text(0.02, -0.23, "实心：区间不跨零；空心：区间跨零；横线为 95% 配对 bootstrap 区间",
        transform=ax.transAxes, fontsize=8.6, color="#555555")
fig.tight_layout()
out = os.path.join(ROOT, "figures", "fig_ablation_cn.png")
fig.savefig(out, dpi=200, bbox_inches="tight")
print("saved", out)