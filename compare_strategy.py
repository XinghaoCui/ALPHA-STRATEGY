"""Build the seven assigned presentation sections from an audited V0/V10 experiment."""
from pathlib import Path
import argparse
import hashlib
import json
import tempfile
import numpy as np
import pandas as pd
from scipy.stats import norm
import report_ibes_h9_scoring as ff
from results.corrected_research_20261215 import audit as audit
from strategy_current import BASELINE, WEIGHTS

ROOT = Path(__file__).resolve().parent
TERMS = ["alpha", *ff.FF6]
LEGACY_WEIGHTS = [*WEIGHTS[:2], "weight_wq40Q", *WEIGHTS[2:]]
PORTS = ["v10", "v0"]
ROLES = ["old", "new", "delta"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(case):
    out = case.parent / "out"
    config = json.loads(case.read_text(encoding="utf-8-sig"))
    config.setdefault("old", BASELINE)
    if config["old"] == BASELINE:
        config.setdefault("old_label", "四腿重配")
    config.setdefault("sleeves", ["Core V2", "IBES6", "净发行", "OLS + IPCA"])
    check(isinstance(config["sleeves"], list) and len(config["sleeves"]) in (4, 5),
          "预算标签需要四项，含历史 WQ40 对照时为五项")
    for key in ("old", "new", "old_label", "new_label", "title", "idea", "rules", "mechanism", "limits", "appendix"):
        check(isinstance(config.get(key), str) and config[key].strip(), "缺少文字或标识：" + key)
    check(config["old"] != config["new"], "两个版本标识相同")
    manifest = json.loads((out/"manifest.json").read_bytes())
    stamp = json.loads((out/"audit.json").read_bytes())
    check(stamp["status"] == "PASS" and stamp["manifest_hash"] == sha(out/"manifest.json"),
          "月账未通过独立审计")
    files = ["monthly.csv", "summary.csv", "attribution.csv", "pairs.csv"]
    for f in files:
        check(sha(out/f) == manifest["outputs"][f], f + " 已变更")
    for f in (ff.FF6_PATH, ff.RF_PATH, Path(audit.__file__).resolve()):
        check(sha(f) == manifest["sources"][f.relative_to(ROOT).as_posix()], "因子或复算代码版本变更")
    frames = [pd.read_csv(out/f, float_precision="round_trip") for f in files]
    return config, *frames


def aligned(monthly, cfg):
    data = {}
    for mode in ("fixed", "stress"):
        for role in ("old", "new"):
            x = monthly.loc[(monthly.spec == cfg[role]) & (monthly["mode"] == mode)].copy()
            x.index = pd.PeriodIndex(x.month, freq="M")
            x = x.sort_index()
            check(x.index.equals(audit.MONTHS), "需要完整且唯一的 130 个共同实现月")
            check((pd.DatetimeIndex(x.formation_date).to_period("M")+1).equals(x.index), "月份错位")
            if cfg[role] == BASELINE or len(cfg["sleeves"]) == 4:
                check("weight_wq40Q" not in x or x.weight_wq40Q.eq(0).all(),
                      "四腿组合出现 WQ40 预算")
            if cfg[role] == BASELINE:
                w = x[list(WEIGHTS)]
                check((w > 0).all().all() and np.allclose(w.sum(axis=1), 1., atol=1e-12, rtol=0.),
                      "four_iv 必须把全部资金分配给四条腿")
            cols = [*PORTS, "mkt", "rf", *budget_columns(cfg), "trade_cost", "borrow_fee", "turnover"]
            check(np.isfinite(x[cols]).all().all() and (x[PORTS + ["mkt","rf"]] > -1).all().all(),
                  "月度收益或费用无效")
            audit.compare("市场混合", x.v10, .9*x.v0+.1*x.mkt)
            data[mode, role] = x
    daily = pd.read_parquet(ff.RF_PATH, columns=["date","rf","mkt"])
    d = daily.set_index(pd.DatetimeIndex(daily.date))[["rf","mkt"]].sort_index()
    check(d.index.is_unique and not d.index.hasnans and np.isfinite(d.values).all(), "日基准无效")
    rates = (1+d).groupby(d.index.to_period("M")).prod().loc[audit.MONTHS]-1
    for x in data.values():
        audit.compare("实现月基准", x[["rf","mkt"]], rates)
    return data


def ff_rows(data, attr, cfg):
    x = ff.factors_monthly().loc[audit.MONTHS, ff.FF6]
    X = np.column_stack((np.ones(len(x)), x.to_numpy()))
    check(np.linalg.matrix_rank(X) == 7, "六因子矩阵退化")
    rows = []
    for pf in PORTS:
        old, new = (data["fixed", role] for role in ROLES[:2])
        series = [old[pf]-old.rf, new[pf]-new.rf, new[pf]-old[pf]]
        for role, y in zip(ROLES, series):
            coeff = np.linalg.lstsq(X, y.to_numpy(), rcond=None)[0]
            resid = y.to_numpy()-X@coeff
            # Degenerate spreads have a point estimate but no valid t statistic.
            exact = np.max(np.abs(resid)) < 1e-14
            fits = {} if exact else {row["lag"]: row for row in ff.fit_ff6(y, x)}
            for lag in (3, 4, 5):
                rec = fits.get(lag, {})
                for j, term in enumerate(TERMS):
                    b = coeff[j]
                    if not exact:
                        audit.compare("回归系数", np.array([b]), rec["beta_"+term if j else "alpha_monthly"])
                    sd = rec.get("se_"+term if j else "alpha_se_monthly", np.nan)
                    t = b/sd if sd > 0 else np.nan
                    scale = 1 if j else 12
                    rows.append(dict(portfolio=pf, role=role, term=term, lag=lag, n=len(y),
                                     estimate=b*scale, se=sd*scale, t=t, p=2*norm.sf(abs(t)),
                                     lo=(b-1.96*sd)*scale, hi=(b+1.96*sd)*scale,
                                     r2=rec.get("r2", np.nan)))
            if role != "delta":
                ref = attr[(attr.spec==cfg[role]) & (attr.portfolio==pf.upper()) &
                           (attr.model=="FF6") & (attr.lag==5) & (attr["mode"]=="fixed")]
                audit.compare("原审计归因", ref[["alpha_ann","lo","hi","market_beta","umd"]],
                              np.array([[rows[-7][k] for k in ("estimate","lo","hi")] + [coeff[1],coeff[-1]]]))
    tab = pd.DataFrame(rows)
    wide = tab.pivot(index=["portfolio","lag","term"], columns="role", values="estimate")
    audit.compare("增量系数", wide.delta, wide.new-wide.old)
    return tab


def metrics(data, stats, cfg):

    rows, bands = [], []
    for mode in ("fixed", "stress"):
        old, new = (data[mode, role] for role in ROLES[:2])
        rf = old.rf.to_numpy()
        for pf in PORTS:
            for role, x in zip(ROLES, (old,new)):
                r = x[pf].to_numpy()
                nav = np.cumprod(np.r_[1., 1+r])
                val = dict(sharpe=audit.sharpe(r-rf), cagr=audit.cagr(r),
                           mdd=(nav/np.maximum.accumulate(nav)-1).min(),
                           vol=r.std(ddof=1)*np.sqrt(12), excess_ann=12*(r-rf).mean(),
                           **{k:audit.PORTS[pf]*x[k].mean() for k in audit.FEES})
                sel = stats[(stats.spec==cfg[role]) & (stats["mode"]==mode) &
                            (stats.portfolio==pf) & (stats.period=="full")]
                audit.compare("复算收益", sel[list(val)], np.array([list(val.values())]))
                rows.append(dict(mode=mode, portfolio=pf, role=role, terminal=nav[-1],
                                 beta=np.cov(r-rf, x.mkt-rf)[0,1]/np.var(x.mkt-rf, ddof=1), **val))
            for block in (6, 12, 18):
                i = audit.draw_months(len(rf), block)
                b, c = old[pf].to_numpy()[i], new[pf].to_numpy()[i]
                ds = audit.sharpe(c-rf[i])-audit.sharpe(b-rf[i])
                dc = audit.cagr(c)-audit.cagr(b)
                bands.append(dict(mode=mode, portfolio=pf, block=block,
                    ds=rows[-1]["sharpe"]-rows[-2]["sharpe"], dc=rows[-1]["cagr"]-rows[-2]["cagr"],
                    ds_lo=np.quantile(ds,.025), ds_hi=np.quantile(ds,.975),
                    dc_lo=np.quantile(dc,.025), dc_hi=np.quantile(dc,.975)))
    return pd.DataFrame(rows).set_index(["mode","portfolio","role"]), pd.DataFrame(bands)


def nav_chart(data, cfg, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    old, new = data["fixed","old"], data["fixed","new"]
    ret = pd.DataFrame(dict(rf=old.rf, market=old.mkt, mix=.9*old.rf+.1*old.mkt,
                            old_v10=old.v10, new_v10=new.v10, old_v0=old.v0, new_v0=new.v0))
    nav = (1+ret).cumprod()
    nav.loc[nav.index[0]-1] = 1.
    nav = nav.sort_index()
    audit.compare("净值复原", nav.pct_change().iloc[1:], ret)
    nav.to_csv(dest/"wealth.csv", index_label="month")
    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False, "font.size":10})
    fig, axes = plt.subplots(1,2,figsize=(13,5.5), constrained_layout=True)
    dates = nav.index.to_timestamp("M")
    for ax, pf in zip(axes, PORTS):
        series = [(role+"_"+pf,cfg[role+"_label"],color,"-") for role,color in
                  zip(ROLES, ("#315580","#cf562b"))]
        if pf=="v10":
            series += [("mix","90% 现金 + 10% 市场","#098375","--"),("market","美国市场","#939eae",":")]
        else:
            series += [("rf","现金","#098375","--")]
        for key, label, color, style in series:
            v = nav[key]-1
            ax.plot(dates,v,lw=2 if style=="-" else 1.7,ls=style,color=color,
                    label=f"{label}  {v.iloc[-1]:.1%}")
        ax.set_title("V10  含一成市场" if pf=="v10" else "V0  纯多空账户",loc="left",pad=13)
        ax.grid(axis="y", color="#e0e7ee")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.legend(loc="upper left",frameon=False,fontsize=9)
    fig.suptitle("扣费后累计收益    2015.02 — 2025.11", fontsize=15)
    fig.savefig(dest/"wealth.png",dpi=155)
    plt.close(fig)
    return nav.iloc[-1]-1


def budget_columns(cfg):
    return LEGACY_WEIGHTS if len(cfg["sleeves"]) == 5 else WEIGHTS


def report(cfg, data, scores, bands, coefs, wealth):
    left, right = cfg["old_label"], cfg["new_label"]
    perf = ["| 账户及版本 | 累计收益 | 复合年化 | 超额夏普 | 年化波动 | 月末最大回撤 | 市场 β | 月均换手 | 20bp 夏普 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pf in PORTS:
        for role, label in zip(ROLES, (left, right)):
            r = scores.loc["fixed", pf, role]
            stress = scores.loc["stress", pf, role]
            perf.append(f"| {pf.upper()} {label} | {r.terminal-1:.2%} | {r.cagr:.3%} | {r.sharpe:.3f} | "
                        f"{r.vol:.3%} | {r.mdd:.3%} | {r.beta:+.3f} | {r.turnover:.2%} | {stress.sharpe:.3f} |")
    budget = ["| V0 平均资本比例 | " + left + " | " + right + " |", "|---|---:|---:|"]
    for col, label in zip(budget_columns(cfg), cfg["sleeves"], strict=True):
        a, b = [data["fixed",role][col].mean() for role in ROLES[:2]]
        budget.append(f"| {label} | {a:.2%} | {b:.2%} |")
    reg = coefs.set_index(["portfolio","lag","term","role"])
    tab = [f"| V10，NW5 | {left} | {right} | 新减旧 | 增量 p 值 |", "|---|---:|---:|---:|---:|"]
    for term, label in zip(TERMS, ["年化 α","市场 MKT","规模 SMB","价值 HML","盈利 RMW",
                                   "投资 CMA","动量 UMD"]):
        cells = []
        for role in ROLES:
            z = reg.loc["v10",5,term,role]
            estimate = f"{z.estimate:+.3%}" if term=="alpha" else f"{z.estimate:+.4f}"
            t = f"{z.t:+.2f}" if np.isfinite(z.t) else "不可估"
            cells.append(f"{estimate} ({t})" + ("★" if z.p<.05 else ""))
        p = f"{z.p:.4f}" if np.isfinite(z.p) else "不可估"
        tab.append("| " + " | ".join([label,*cells,p]) + " |")
    delta = reg.loc["v10",5,"alpha","delta"]
    row = bands.set_index(["mode","portfolio","block"]).loc["fixed","v10",12]
    u, v = [scores.loc["fixed","v10",r] for r in ROLES[:2]]
    cost = lambda s: (s.trade_cost+s.borrow_fee)*12
    nl = "\n"

    return f"""# {cfg['title']}

**{left} → {right}**　2015 年 2 月至 2025 年 11 月，130 个共同实现月。主读数为 V10 扣费表现。差值方向均为新减旧。

## 1. 投资思路

{cfg['idea']}

## 3. 策略定义

{cfg['rules']}

{nl.join(budget)}

各月目标比例等权平均。V10 每月回到 90% V0 与 10% 美国市场总回报。V0 为多空账户的总资本收益，已计现金、融资、借券及合约费用。

## 4. 累计收益及基准

![同一本金的累计收益](wealth.png)

{nl.join(perf)}

同期累计收益：现金 {wealth.rf:.2%}，每月配 90% 现金和 10% 市场 {wealth.mix:.2%}，美国市场 {wealth.market:.2%}。市场为项目美国市场总收益序列。该被动组合用于隔离相同的市场配置，不精确匹配事后 β。年化波动按总收益计算，夏普按月度净收益减同期 RF 计算。

## 5. FF 六因子检验

{nl.join(tab)}

括号内为 Newey–West t 值，星号表示双侧正态近似 p < 0.05，逐项未校正。截距乘 12，载荷不年化。旧、新分别对净收益减 RF 回归；增量直接回归同期新减旧，无须再减 RF。统计显著不能证明因果。

[完整回归表](ff6.csv)含 V0 与 V10、旧版与新版及其差，逐项列出 NW3、NW4、NW5 的系数、标准误、t、p 和 95% 区间。主表统一使用 NW5。

## 7. 机制与理论

{cfg['mechanism']}

**成本渠道。** V10 交易费和可借空头借券费年化合计从 {cost(u):.3%} 到 {cost(v):.3%}，对年化算术超额变化的贡献为 {(cost(u)-cost(v))*10000:+.1f} 基点。其余损益与费用合计贡献 {(v.excess_ann-u.excess_ann+cost(v)-cost(u))*10000:+.1f} 基点。两项不能直接拆解复合年化。

## 9. 结论与局限

V10 超额夏普差 **{row.ds:+.3f}**，95% 区间 [{row.ds_lo:+.3f}, {row.ds_hi:+.3f}]；复合年化差 **{row.dc*100:+.3f} 个百分点**，95% 区间 [{row.dc_lo*100:+.3f}, {row.dc_hi*100:+.3f}] 个百分点。FF6 年化 α 差 {delta.estimate*100:+.3f} 个百分点，NW5 的 95% 区间为 {f'[{delta.lo*100:+.3f}, {delta.hi*100:+.3f}] 个百分点' if np.isfinite(delta.lo) else '不可估'}。

{cfg['limits']}

## 10. 答辩附录

{cfg['appendix']}

- 单边交易费 10bp，压力情景为 20bp。月均换手按净订单绝对金额的一半除以资本，V10 按多空账户的 90% 折算；市场复制工具未另计成本。回撤从初始净值 1 起算，只观察月末。
- 夏普 = √12 × 月均超额 ÷ 超额样本标准差；复合年化按实际实现月复利。两个版本同月配对，连续 12 个月循环块重抽 5,000 次，取 2.5% 和 97.5% 分位，另查 6、18 个月。历史曾反复查看，不能用来选参；区间跨零不能证明两个版本等价。
- [净值数据](wealth.csv) · [收益与成本](metrics.csv) · [配对区间](intervals.csv) · [六因子明细](ff6.csv) · [底层月账](../out/monthly.csv) · [独立复核](../out/audit.json) · [预登记](../PREREG.md)
"""


def main(case, test=False):
    cfg, monthly, stats, attr, pairs = inputs(case)
    data = aligned(monthly, cfg)
    if test:
        for bad in (monthly.loc[~((monthly.spec == cfg["old"]) &
                       monthly.month.eq("2016-01"))], pd.concat([monthly, monthly[monthly.spec==cfg["new"]]])):
            try:
                aligned(bad, cfg)
            except ValueError:
                continue
            raise AssertionError("未拦截错月或重复")
        print("Monthly alignment guards: PASS")
        return
    dest = case.parent / case.stem
    check(not dest.exists(), "输出已存在，请为新比较另取配置文件名")
    scores, bands = metrics(data, stats, cfg)
    reference = pairs[(pairs.spec==cfg["new"]) & (pairs.ref==cfg["old"]) & (pairs.period=="full")]
    keys = ["mode", "portfolio", "block"]
    indexed = bands.set_index(keys)
    ref = audit.align(reference, indexed.index, "原配对结果")
    audit.compare("配对差及置信区间", indexed, ref[indexed.columns])
    models = ff_rows(data, attr, cfg)
    with tempfile.TemporaryDirectory(dir=case.parent) as temp:
        stage = Path(temp)/"report"
        stage.mkdir()
        scores.to_csv(stage/"metrics.csv")
        bands.to_csv(stage/"intervals.csv", index=False)
        models.to_csv(stage/"ff6.csv", index=False)
        wealth = nav_chart(data, cfg, stage)
        (stage/"REPORT.md").write_text(report(cfg, data, scores, bands, models, wealth), encoding="utf8")
        meta = {"case":sha(case), "runner":sha(Path(__file__)), "ff6":sha(Path(ff.__file__)),
                "audit":sha(case.parent/"out/audit.json"), "manifest":sha(case.parent/"out/manifest.json"),
                "outputs":{p.name:sha(p) for p in stage.iterdir()}}
        (stage/"sources.json").write_text(json.dumps(meta,indent=2), encoding="utf8")
        stage.rename(dest)
    print(dest/"REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--test", action="store_true")
    opts = parser.parse_args()
    main(opts.case.resolve(), opts.test)
