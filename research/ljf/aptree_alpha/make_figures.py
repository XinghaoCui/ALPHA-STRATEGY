"""答辩用图：(1) 一棵示例树（深度 3）并标出被 SDF 选中的节点；(2) 选中权重最大的节点条形图。
另外输出文字版树结构 out/tree_text.txt 和选中节点精简表 out/top_nodes_for_slides.csv。"""
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
SURF, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#f0efec"
BLUE, RED = "#2a78d6", "#e34948"
CFG = "d3_scaled"
ZH = {"size": ("小市值", "大市值"), "mom": ("低动量", "高动量"), "rev": ("上月跌", "上月涨"),
      "bm": ("低BM", "高BM"), "gp": ("低毛利", "高毛利"), "ag": ("低资产增长", "高资产增长")}

sel = pd.read_csv(OUT / f"selected_nodes_{CFG}.csv")


def pick_order(group, ver, trips):
    """在组内各三元组、三个特征各用一次的 6 种顺序中，挑选中节点权重（绝对值，不含根节点）覆盖最多的那棵树。"""
    s = sel[(sel.group == group) & (sel.version == ver)].set_index("key")["weight_share"]
    best = None
    for trip in trips:
        for order in itertools.permutations(trip):
            keys = []
            for d in range(4):
                for sides in itertools.product("LH", repeat=d):
                    keys.append(">".join(f"{c}_{x}" for c, x in zip(order[:d], sides)) or "root")
            sub = s.reindex([k for k in keys if k != "root"]).dropna()
            cover = (len(sub), sub.abs().sum())
            if best is None or cover > best[0]:
                best = (cover, order, trip)
    return best[2], best[1], s, best[0][0]


def draw_tree(ax, order, s, title):
    ax.set_facecolor(SURF)
    pos = {}
    for d in range(4):
        n = 2 ** d
        for i, sides in enumerate(itertools.product("LH", repeat=d)):
            key = ">".join(f"{c}_{x}" for c, x in zip(order[:d], sides)) or "root"
            pos[key] = ((i + 0.5) / n, 1 - d / 3.4, d, sides)
    for key, (x, y, d, sides) in pos.items():
        if d > 0:
            parent = ">".join(key.split(">")[:-1]) or "root"
            px, py = pos[parent][:2]
            ax.plot([px, x], [py - 0.04, y + 0.04], color=INK2, lw=1, zorder=1)
    for key, (x, y, d, sides) in pos.items():
        w = s.get(key, np.nan)
        on = np.isfinite(w)
        face = (BLUE if w > 0 else RED) if on else MUTED
        txt = "全部股票" if d == 0 else ZH[order[d - 1]][0 if sides[-1] == "L" else 1]
        if on:
            txt += f"\n权重 {w:+.1%}"
        ax.text(x, y, txt, ha="center", va="center", fontsize=8 if d < 3 else 7,
                color="white" if on else INK,
                bbox=dict(boxstyle="round,pad=0.3", fc=face, ec=SURF, lw=2), zorder=2)
    for d in range(1, 4):
        ax.text(-0.02, 1 - d / 3.4, f"第{d}层按\n{order[d-1]}切", ha="right", va="center", fontsize=8, color=INK2)
    ax.set_xlim(-0.12, 1.02); ax.set_ylim(0.0, 1.08); ax.axis("off")
    ax.set_title(title, fontsize=10, color=INK, loc="left")


def main():
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), facecolor=SURF)
    G = {"MOM": [("size", "bm", "mom"), ("size", "mom", "rev"), ("size", "gp", "mom")],
         "NOMOM": [("size", "bm", "gp"), ("size", "gp", "ag"), ("size", "bm", "rev")]}
    for ax, grp in zip(axes, ["MOM", "NOMOM"]):
        trip, order, s, nsel = pick_order(grp, "A", G[grp])
        draw_tree(ax, order, s,
                  f"示例树：三元组 {'/'.join(trip)}，分裂顺序 {' → '.join(order)}（本组 {len(G[grp])} 个三元组 × 27 种顺序之一；"
                  f"这里挑的是含选中节点最多的一棵，含 {nsel} 个非根选中节点）\n"
                  f"着色 = 被 {grp} 组版本 A 的 SDF 选中（蓝=做多，红=做空，权重为占 |w| 总和的比例），灰 = 未选中")
    fig.tight_layout()
    fig.savefig(OUT / "fig_tree_example.png", dpi=150, facecolor=SURF)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=SURF)
    rows = []
    for ax, grp in zip(axes, ["MOM", "NOMOM"]):
        x = sel[(sel.group == grp) & (sel.version == "A")].head(12).iloc[::-1]
        ax.set_facecolor(SURF)
        ax.barh(range(len(x)), x["weight_share"], color=[BLUE if v > 0 else RED for v in x["weight_share"]],
                height=0.6, edgecolor=SURF, linewidth=2)
        ax.set_yticks(range(len(x))); ax.set_yticklabels(x["desc"], fontsize=8, color=INK)
        for i, v in enumerate(x["weight_share"]):
            ax.text(v + (0.005 if v > 0 else -0.005), i, f"{v:+.1%}", va="center",
                    ha="left" if v > 0 else "right", fontsize=8, color=INK2)
        ax.axvline(0, color=INK2, lw=0.8)
        lim = x["weight_share"].abs().max() * 1.35
        ax.set_xlim(-lim, lim)
        for sp in ["top", "right", "left"]:
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        ax.set_title(f"{grp} 组 SDF（版本 A）权重最大的 12 个节点", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("权重 / 全部选中节点 |权重| 之和", fontsize=8, color=INK2)
        rows.append(sel[(sel.group == grp) & (sel.version == "A")].head(10))
    fig.tight_layout()
    fig.savefig(OUT / "fig_top_nodes.png", dpi=150, facecolor=SURF)
    plt.close(fig)
    pd.concat(rows)[["group", "version", "key", "depth", "weight_share", "desc",
                     "node_mean_ann_pct_est", "node_sr_est"]].round(4).to_csv(
        OUT / "top_nodes_for_slides.csv", index=False)

    # 文字版树
    lines = ["文字版：三元组 (size, bm, mom)，分裂顺序 size → mom → bm 的一棵深度 3 树",
             "（每个方框在当月、在上一层组内按该特征中位数对半切；L=低于中位数，H=高于）", ""]

    def rec(path, order, depth, indent):
        name = "全部股票" if not path else " / ".join(f"{c}{'低' if x == 'L' else '高'}" for c, x in path)
        lines.append("    " * indent + f"[{name}]")
        if depth == 3:
            return
        c = order[depth]
        for x in "LH":
            rec(path + [(c, x)], order, depth + 1, indent + 1)

    rec([], ("size", "mom", "bm"), 0, 0)
    lines += ["", "这一棵树有 1+2+4+8 = 15 个节点。三个特征每层任选其一，共 3^3 = 27 种顺序，",
              "去掉不同树之间重复的节点后，每个三元组有 1+6+36+216 = 259 个不同节点；",
              "多个三元组再合并去重（例如只按 size 切出来的节点各三元组共有）。"]
    (OUT / "tree_text.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
