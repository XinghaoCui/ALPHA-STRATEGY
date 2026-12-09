"""事后敏感性（不属于协议，不改变判定）：小盘隔夜反转的主要指标 t=2.0003，恰在门槛上。
看差值序列的 FF6 alpha t 对 Newey-West 滞后阶数的敏感程度。协议规定的是滞后 4。
另给只给其中一个部分加缓冲时的整体策略（同样是事后描述）。
输入：buffer_monthly.csv；输出：posthoc_lags.csv、posthoc_total_sc_only.csv
"""
from __future__ import annotations
import pandas as pd

import bc_common as BC
from bc_common import OUT


def main():
    M = pd.read_csv(OUT / "buffer_monthly.csv", index_col=0, parse_dates=True)
    rows = []
    for comp, lab in [("core", "动量组合"), ("sc", "小盘隔夜反转")]:
        for nm in ["net_iii", "net_ii"]:
            dd = (M[f"{comp}_buf__{nm}"] - M[f"{comp}_nobuf__{nm}"]).dropna()
            for w in ["全样本", "2010+"]:
                y = BC.win(dd, w)
                for L in [0, 2, 3, 4, 5, 6, 12]:
                    f = BC.ff6(y, lags=L)
                    rows.append(dict(部分=lab, 口径=nm, 窗口=w, NW滞后=L, alpha_pct=f["alpha年化%"], t=f["t(alpha)"]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "posthoc_lags.csv", index=False)
    print(T.pivot_table(index=["部分", "口径", "窗口"], columns="NW滞后", values="t").round(3).to_string())


def pick(z):
    return dict(N月=z["N月"], 夏普=z["夏普"], FF6_alpha_pct=z["FF6_alpha%"], t=z["t(alpha)"])


def mixed_total():
    """事后描述（不属于协议）：只给其中一个部分加缓冲时的整体策略 2010+（两种读法："只换小盘"、"只换动量"）。"""
    M = pd.read_csv(OUT / "buffer_monthly.csv", index_col=0, parse_dates=True)
    ref = pd.read_csv(BC.COMPONENTS, index_col=0, parse_dates=True)
    rows = []
    for nm in ["net_i", "net_iii"]:
        base = BC.combine_total(M[f"core_nobuf__{nm}"], M[f"sc_nobuf__{nm}"], ref)
        rows.append(dict(口径=nm, 组合="动量原版+小盘原版", **pick(BC.stats_row(base))))
        for lab, cc, ss in [("动量原版+小盘加缓冲", "nobuf", "buf"), ("动量加缓冲+小盘原版", "buf", "nobuf")]:
            mix = BC.combine_total(M[f"core_{cc}__{nm}"], M[f"sc_{ss}__{nm}"], ref)
            rows.append(dict(口径=nm, 组合=lab, **pick(BC.stats_row(mix))))
            f = BC.ff6(mix - base)
            rows.append(dict(口径=nm, 组合=f"差值：{lab} − 原版", N月=len(mix), 夏普=float("nan"),
                             FF6_alpha_pct=f["alpha年化%"], t=f["t(alpha)"]))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "posthoc_total_sc_only.csv", index=False)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    mixed_total()
