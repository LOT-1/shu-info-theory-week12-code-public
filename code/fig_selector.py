"""Figures for selector, ablation, end-to-end and diagnostic results (grayscale safe)."""
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "results_ig.json")
BOOT = os.path.join(ROOT, "results", "bootstrap_ci.json")
E2E = os.path.join(ROOT, "results", "e2e_ci.json")
E2E_ROWS = os.path.join(ROOT, "results", "selector_e2e_bert_b224.jsonl")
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
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
        "WenQuanYi Zen Hei", "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def main_figure(res, path):
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 3.85))
    axes = axes.ravel()
    y = np.arange(len(STRATS))
    for ax, (key, title, kind) in zip(axes, PANELS):
        # Subtle row band keeps the full model easy to locate in print.
        ax.axhspan(len(STRATS) - 1.5, len(STRATS) - 0.5, color="#F3F3F3",
                   linewidth=0, zorder=0)
        for i, s in enumerate(STRATS):
            v3 = res[s]["3"][key]
            v5 = res[s]["5"][key]
            ax.plot([v3, v5], [i - 0.17, i + 0.17], color="#BDBDBD", lw=0.9, zorder=2)
            ax.scatter(v3, i - 0.17, s=27, marker="o", facecolor="#3F3F3F",
                       edgecolor="black", linewidth=0.4, zorder=3,
                       label="三段预算" if i == 0 and ax is axes[0] else None)
            ax.scatter(v5, i + 0.17, s=28, marker="D", facecolor="white",
                       edgecolor="#222222", linewidth=0.85, zorder=3,
                       label="五段预算" if i == 0 and ax is axes[0] else None)
        # no per-point value labels: keep the overview readable
        ax.set_title(title, fontsize=10.4, pad=3)
        ax.set_yticks(y)
        if ax in (axes[0], axes[3]):
            ticks = ax.set_yticklabels(STRATS, fontsize=9.0)
            ticks[-1].set_fontweight("bold")
        else:
            ax.set_yticklabels([])
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=8.4, length=2.4, pad=1.5)
        ax.tick_params(axis="y", length=0)
        if kind == "%":
            ax.set_xlim(0, 1.0)
            ax.set_xticks([0, 0.5, 1.0])
        elif kind == "red":
            ax.set_xlim(0.2, 0.4)
            ax.set_xticks([0.2, 0.3, 0.4])
        elif kind == "tok":
            ax.set_xlim(0, 470)
            ax.set_xticks([0, 150, 300, 450])
        else:
            ax.set_xlim(0, 4.2)
            ax.set_xticks([0, 1, 2, 3, 4])
        ax.grid(axis="x", color="#E3E3E3", lw=0.5, zorder=1)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        ax.spines["bottom"].set_linewidth(0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               fontsize=9.4, handletextpad=0.4, columnspacing=1.4,
               bbox_to_anchor=(0.52, 1.01))
    fig.subplots_adjust(left=0.118, right=0.992, top=0.895, bottom=0.10,
                        wspace=0.16, hspace=0.48)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def ablation_figure(res, boot, path):
    base = res["IG-Graph"]["3"]["Recall"]
    lookup = {(r["a"], r["b"], str(r["K"]), r["metric"]): r for r in boot}
    specs = [
        ("IG-Graph（完整模型）", None),
        ("去掉图支持项", ("w/o graph", "IG-Graph", "3", "Recall")),
        ("去掉题干覆盖项", ("w/o q-entity", "IG-Graph", "3", "Recall")),
        ("去掉新颖度项", ("w/o novelty", "IG-Graph", "3", "Recall")),
        ("信息增益权重 0.10", ("IG-Graph w_ig=.10", "IG-Graph", "3", "Recall")),
        ("信息增益权重 0.35", ("IG-Graph w_ig=.35", "IG-Graph", "3", "Recall")),
        ("仅信息增益（其余归零）", ("IG only", "IG-Graph", "3", "Recall")),
    ]
    rows = []
    for label, key in specs:
        if key is None:
            rows.append((label, 0.0, None, None, None))
        else:
            r = lookup[key]
            lo, hi = r["lo"], r["hi"]
            rows.append((label, r["diff"], lo, hi, hi < 0 or lo > 0))
    fig, ax = plt.subplots(figsize=(5.9, 2.5))
    n = len(rows)
    ys = np.arange(n)[::-1]
    ax.axvline(0, color="#777777", lw=0.8, ls="--", zorder=0)
    for y, (label, pt, lo, hi, sig) in zip(ys, rows):
        if lo is None:
            ax.scatter(pt, y, s=28, marker="o", facecolor="#3F3F3F",
                       edgecolor="black", linewidth=0.4, zorder=3)
            txt = f"基准 {base:.3f}"
        else:
            ax.plot([lo, hi], [y, y], color="#444444", lw=1.2,
                    solid_capstyle="butt", zorder=2)
            if sig:
                ax.scatter(pt, y, s=32, marker="s", facecolor="#3F3F3F",
                           edgecolor="black", linewidth=0.4, zorder=3)
            else:
                ax.scatter(pt, y, s=32, marker="o", facecolor="white",
                           edgecolor="#222222", linewidth=0.9, zorder=3)
            txt = f"{pt:.3f}  [{lo:.3f}, {hi:+.3f}]".replace("-", "−")
        ax.text(1.025, y, txt, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.1, color="#222222",
                clip_on=False)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r[0] in ("IG-Graph（完整模型）", "去掉图支持项", "去掉题干覆盖项",
                    "仅信息增益（其余归零）"):
            tick.set_fontweight("bold")
    ax.set_xlim(-0.30, 0.035)
    ax.set_xticks([-0.30, -0.20, -0.10, 0.0])
    ax.set_xticklabels(["−0.30", "−0.20", "−0.10", "0"])
    ax.tick_params(axis="x", labelsize=8.0, length=2.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("相对完整模型的段落召回差值（负值表示下降）", fontsize=8.3, labelpad=2)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.spines["bottom"].set_linewidth(0.5)
    ax.grid(axis="x", color="#E5E5E5", lw=0.5)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=0.255, right=0.675, top=0.97, bottom=0.24)
    fig.text(0.255, 0.025, "实心：区间不跨零    空心：区间跨零    横线为 95% 置信区间",
             fontsize=7.2, color="#555555", ha="left")
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def e2e_diag_figure(e2e, rows, path):
    by_reader = {r["reader"]: r for r in e2e}
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.85), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )

    readers = ["BERT-SQuAD2", "DistilBERT-SQuAD2"]
    y1 = [1.0, 0.0]
    bar_h = 0.21
    specs = [
        ("BM25", "f1_base", "white", "#222222", 0.25),
        ("Graph-BM25", "graph_f1", "#BDBDBD", "#222222", 0.0),
        ("IG-Graph", "f1_sel", "#454545", "black", -0.25),
    ]
    for name, key, fc, ec, off in specs:
        vals = [by_reader[r][key] for r in readers]
        ax1.barh([y + off for y in y1], vals, height=bar_h, color=fc,
                 edgecolor=ec, linewidth=0.45, label=name, zorder=3)
        for yv, v in zip(y1, vals):
            ax1.text(v + 0.006, yv + off, f"{v:.3f}", va="center", ha="left",
                     fontsize=7.3, color="#222222")

    ax1.set_yticks(y1)
    ax1.set_yticklabels(["BERT-base", "DistilBERT"], fontsize=8.5)
    ax1.set_ylim(-0.58, 1.58)
    ax1.set_xlim(0, 0.32)
    ax1.set_xticks([0, 0.1, 0.2, 0.3])
    ax1.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    ax1.set_xlabel("F1（越高越好）", fontsize=8.2, labelpad=2)
    ax1.set_title("(a) 端到端 F1", fontsize=9.3, loc="left", pad=5)

    means = {}
    for strat in ("BM25", "IG-Graph"):
        rs = [r for r in rows if r["strategy"] == strat]
        means[strat] = {
            "aic": statistics.mean(r["aic"] for r in rs),
            "sic": statistics.mean(r["sic"] for r in rs),
        }
    y2 = [1.0, 0.0]
    metrics = [("答案在上下文率", "aic"), ("证据补齐率", "sic")]
    bar_h2 = 0.27
    for strat, fc, ec, off in (
        ("BM25", "white", "#222222", 0.17),
        ("IG-Graph", "#454545", "black", -0.17),
    ):
        vals = [means[strat][k] for _, k in metrics]
        ax2.barh([y + off for y in y2], vals, height=bar_h2, color=fc,
                 edgecolor=ec, linewidth=0.45, zorder=3)
        for yv, v in zip(y2, vals):
            ax2.text(v + 0.018, yv + off, f"{v:.3f}", va="center", ha="left",
                     fontsize=7.6, color="#222222")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([m[0] for m in metrics], fontsize=8.3)
    ax2.set_ylim(-0.62, 1.62)
    ax2.set_xlim(0, 0.82)
    ax2.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax2.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
    ax2.set_xlabel("题比例（越高越好）", fontsize=8.2, labelpad=2)
    ax2.set_title("(b) 三段预算诊断", fontsize=9.3, loc="left", pad=5)

    for ax in (ax1, ax2):
        ax.tick_params(axis="x", labelsize=8.0, length=2.4, pad=1.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#E5E5E5", lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        ax.spines["bottom"].set_linewidth(0.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=8.1, handletextpad=0.35, columnspacing=1.2,
               bbox_to_anchor=(0.5, 1.015))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.80, bottom=0.20, wspace=0.55)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    setup_fonts()
    res = json.load(open(RES, encoding="utf-8"))
    boot = json.load(open(BOOT, encoding="utf-8"))
    e2e = json.load(open(E2E, encoding="utf-8"))
    rows = [json.loads(l) for l in open(E2E_ROWS, encoding="utf-8") if l.strip()]
    main_figure(res, os.path.join(OUT, "fig_main_cn.png"))
    ablation_figure(res, boot, os.path.join(OUT, "fig_ablation_cn.png"))
    e2e_diag_figure(e2e, rows, os.path.join(OUT, "fig_e2e_cn.png"))
    print("ok")


if __name__ == "__main__":
    main()