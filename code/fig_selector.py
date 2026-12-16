"""Figures for the selector and ablation results (grayscale safe)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results_ig.json")
OUT = os.path.join(ROOT, "figures")

STRATS = ["BM25", "TF-IDF", "BM25+MMR", "Graph-BM25", "IG-Graph"]
PANELS = [
    ("Recall", "段落召回（越高越好）", "%"),
    ("SentRecall", "句召回（越高越好）", "%"),
    ("AnswerAcc", "答案可得性（越高越好）", "%"),
    ("Redundancy", "冗余率（越低越好）", "red"),
    ("Tokens", "词数（越少越好）", "tok"),
    ("Recall/1kTok", "每千词召回（越高越好）", "eff"),
]


def setup_fonts():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False


def main_figure(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(7.3, 4.35))
    axes = axes.ravel()
    y = np.arange(len(STRATS))
    for ax, (key, title, kind) in zip(axes, PANELS):
        for i, s in enumerate(STRATS):
            v3 = res[s]["3"][key]
            v5 = res[s]["5"][key]
            ax.plot([v3, v5], [i - 0.17, i + 0.17], color="#BDBDBD", lw=0.8, zorder=1)
            ax.scatter(v3, i - 0.17, s=24, marker="o", facecolor="#3F3F3F",
                       edgecolor="black", linewidth=0.4, zorder=3,
                       label="三段预算" if i == 0 and ax is axes[0] else None)
            ax.scatter(v5, i + 0.17, s=25, marker="D", facecolor="white",
                       edgecolor="#222222", linewidth=0.8, zorder=3,
                       label="五段预算" if i == 0 and ax is axes[0] else None)
        # no per-point value labels: keep the overview readable
        ax.set_title(title, fontsize=9.2, pad=3)
        ax.set_yticks(y)
        if ax in (axes[0], axes[3]):
            ax.set_yticklabels(STRATS, fontsize=8.2)
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=7.4, length=2.2, pad=1.5)
        ax.tick_params(axis="y", length=0)
        if kind == "%":
            ax.set_xlim(0, 1.0)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        elif kind == "red":
            ax.set_xlim(0.2, 0.4)
            ax.set_xticks([0.2, 0.3, 0.4])
        elif kind == "tok":
            ax.set_xlim(0, 470)
            ax.set_xticks([0, 150, 300, 450])
        else:
            ax.set_xlim(0, 4.2)
            ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(axis="x", color="#E3E3E3", lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        ax.spines["bottom"].set_linewidth(0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=8.6, handletextpad=0.4, columnspacing=1.4,
               bbox_to_anchor=(0.52, 1.005))
    fig.subplots_adjust(left=0.105, right=0.992, top=0.90, bottom=0.095,
                        wspace=0.12, hspace=0.56)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def ablation_figure(path):
    rows = [
        ("IG-Graph（完整模型）", 0.0, None, None, None),
        ("去掉图支持项", -0.1114, -0.139, -0.083, True),
        ("去掉题干覆盖项", -0.0843, -0.111, -0.057, True),
        ("去掉新颖度项", -0.0029, -0.013, 0.007, False),
        ("信息增益权重 0.10", -0.0014, -0.007, 0.004, False),
        ("信息增益权重 0.35", -0.0100, -0.024, 0.004, False),
        ("仅信息增益（其余归零）", -0.2443, -0.279, -0.211, True),
    ]
    fig, ax = plt.subplots(figsize=(6.7, 2.65))
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.axvline(0, color="#777777", lw=0.8, ls="--", zorder=0)
    for y, (label, pt, lo, hi, sig) in zip(ys, rows):
        if lo is None:
            ax.scatter(pt, y, s=26, marker="o", facecolor="#3F3F3F",
                       edgecolor="black", linewidth=0.4, zorder=3)
            txt = "0.817"
        else:
            ax.plot([lo, hi], [y, y], color="#444444", lw=1.15,
                    solid_capstyle="butt", zorder=2)
            if sig:
                ax.scatter(pt, y, s=30, marker="s", facecolor="#3F3F3F",
                           edgecolor="black", linewidth=0.4, zorder=3)
            else:
                ax.scatter(pt, y, s=30, marker="o", facecolor="white",
                           edgecolor="#222222", linewidth=0.9, zorder=3)
            txt = f"{pt:.3f}  [{lo:.3f}, {hi:+.3f}]".replace("-", "−")
        ax.text(1.025, y, txt, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=6.6, color="#222222",
                clip_on=False)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.1)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r[0] in ("IG-Graph（完整模型）", "去掉图支持项", "去掉题干覆盖项",
                    "仅信息增益（其余归零）"):
            tick.set_fontweight("bold")
    ax.set_xlim(-0.30, 0.035)
    ax.set_xticks([-0.30, -0.20, -0.10, 0.0])
    ax.set_xticklabels(["−0.30", "−0.20", "−0.10", "0"])
    ax.tick_params(axis="x", labelsize=6.8, length=2.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("相对完整模型的段落召回差值（负值表示下降）", fontsize=7.2, labelpad=2)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.spines["bottom"].set_linewidth(0.5)
    ax.grid(axis="x", color="#E5E5E5", lw=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.245, right=0.735, top=0.97, bottom=0.24)
    fig.text(0.245, 0.025, "实心：区间不跨零    空心：区间跨零    横线为 95% 置信区间",
             fontsize=6.2, color="#555555", ha="left")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    setup_fonts()
    res = json.load(open(RES, encoding="utf-8"))
    main_figure(res, os.path.join(OUT, "fig_main_cn.png"))
    ablation_figure(os.path.join(OUT, "fig_ablation_cn.png"))
    print("ok")


if __name__ == "__main__":
    main()