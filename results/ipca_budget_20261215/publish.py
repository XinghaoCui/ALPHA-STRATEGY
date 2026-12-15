"""从通过独立复核的聚合月账生成 SCORING.md 和一套共享图表。

同窗 V0/V10 实验可复用 read_audited、compare_accounts、wealth_table、
factor_table、draw_comparisons 和配对展示函数。预算诊断与本轮叙述单独生成。
"""
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import compare_strategy as cs
import strategy_current as current
from results.ipca_channels_20261215 import publish as scoring

a = cs.audit
BASE, MAIN = "four_iv_k6", "cap50"
CASES = {
    BASE: ("正式逆波动", "四腿按最近 36 月净交易损益的样本波动率倒数归一，全部分配。"),
    MAIN: ("上限 50%", "每腿最多占 V0 一半，超额按其余腿原比例迭代重分至满配。主方案。"),
    "cap40": ("上限 40%", "同法重分，上限收紧到 40%，检验更强约束的代价。"),
    "cap60": ("上限 60%", "同法重分，上限放宽到 60%，观察较少干预的结果。"),
    "half_nav": ("V10 上限 50%", "同法按 5/9 封顶，乘 V10 的 90% 后单腿至多占总本金一半。"),
    "cash50": ("截断留账", "只把 IPCA6 截在 V0 的 50%，其余三腿沿用原额，余额留账。"),
    "match50": ("限额缩放", "四腿按上限 50% 重分后，同乘正式与重分方案的事前波动率之比，乘数至多为 1，余款留账。"),
    "power00": ("四腿等权", "波动率的零次幂归一，每腿 25%。"),
    "power25": ("指数 0.25", "波动率的 −0.25 次幂归一，降低低波动腿的配权优势。"),
    "power50": ("指数 0.50", "波动率的 −0.50 次幂归一。"),
    "power75": ("指数 0.75", "波动率的 −0.75 次幂归一。"),
    "blend50": ("各半混合", "四腿等权与正式逆波动的预算向量各取一半。"),
    "erc36": ("等风险贡献", "按最近 36 月样本协方差分配，使各腿事前风险贡献各占四分之一。"),
}
LABELS = {key: item[0] for key, item in CASES.items()}
EDGES = [(BASE, s) for s in CASES if s != BASE]
LEGS = list(current.LEGS)
RC = ["rc_" + leg for leg in LEGS]
PRIMARY = ("fixed", "v10", "full", 12)
TERMS = dict(zip(cs.TERMS, ("年化 α", "市场", "规模", "价值", "盈利", "投资", "动量"), strict=True))


def signatures(folder, edges, files):
    """核验本次使用的表和小型依赖，不打开原始证券面板。"""
    out = folder / "out"
    manifest = json.loads((out / "manifest.json").read_bytes())
    stamp = json.loads((out / "audit.json").read_bytes())
    digest = cs.sha(out / "manifest.json")
    cs.check(stamp["status"] == "PASS" and stamp["manifest_hash"] == digest,
             "须先独立复核当前清单并通过")
    registered = manifest["contrasts"]
    cs.check(registered == [list(edge) for edge in edges], "预登记的旧、新配对或次序有误")
    for name in files:
        cs.check(manifest["outputs"].get(name) == cs.sha(out / name), f"{name} 与复核清单不符")
    required = [folder / "PREREG.md", Path(cs.__file__), Path(a.__file__),
                cs.ff.FF6_PATH, cs.ff.RF_PATH]
    helpers = [Path(scoring.__file__), Path(cs.ff.__file__), Path(current.__file__),
               folder / "run.py", folder / "verify.py"]
    hashes = {}
    for path in required + helpers:
        key = path.resolve().relative_to(ROOT).as_posix()
        if path in helpers and key not in manifest["sources"] and not path.exists():
            continue
        hashes[key] = cs.sha(path)
        if path in required or key in manifest["sources"]:
            cs.check(hashes[key] == manifest["sources"].get(key), f"{key} 与回放版本不符")
    # 回放会把目录内所有 .py 记入清单。单独记录回放时与实际出报时的展示代码版本。
    runner = Path(__file__).resolve()
    return dict(manifest=digest, audit=cs.sha(out / "audit.json"), dependencies=hashes,
                publisher=cs.sha(runner),
                publisher_at_replay=manifest["sources"].get(runner.relative_to(ROOT).as_posix()))


def read_audited(folder, edges, extra=()):
    files = {name: name + ".csv" for name in (*a.FILES, *extra)}
    sources = signatures(folder, edges, files.values())
    tables = {k: a.read(folder / "out" / name) for k, name in files.items()}
    return tables, sources


def checked_contrasts(tables, edges, stats):
    """清单每项是 (旧, 新)，收益差及所有重抽始终取新减旧。"""
    pairs = scoring.checked_pairs(tables["pairs"], edges)
    years = {p: a.MONTHS[sl].year.unique() for p, sl in a.PERIODS.items()}
    keys = ["ref", "spec", "mode", "portfolio", "period", "year"]
    index = pd.MultiIndex.from_tuples(
        [(old, new, mode, pf, period, year)
         for (old, new), mode, pf, period in product(edges, a.BPS, cs.PORTS, a.PERIODS)
         for year in years[period]], names=keys)
    deleted = a.align(tables["leave_year"], index, "逐年剔除")
    cs.check(np.isfinite(deleted[["ds", "dc"]]).all().all(), "删年结果缺失")
    for (old, new), mode, pf, period in product(edges, a.BPS, cs.PORTS, a.PERIODS):
        key = old, new, mode, pf, period
        group = pairs.xs(key, level=keys[:-1])
        loo = deleted.xs(key, level=keys[:-1])
        left, right = (stats.loc[s, mode, pf, period] for s in (old, new))
        a.compare("同窗夏普差", group.ds, right.sharpe - left.sharpe)
        a.compare("同窗复合年化差", group.dc, right.cagr - left.cagr)
        a.compare("删年次数", group.loo_count, len(loo))
        a.compare("删年正差", group.loo_positive, (loo.ds > a.EPS).sum())
    return pairs, deleted


def compare_accounts(tables, edges):
    """共用一套账户和基准，逐对核对原始月、全期绩效及三个块长的区间。"""
    specs = list(dict.fromkeys(s for edge in edges for s in edge))
    ids = pd.MultiIndex.from_product([specs, list(a.BPS), a.CALENDAR],
                                     names=["spec", "mode", "month"])
    monthly = a.align(tables["monthly"], ids, "账户月账")
    checks = a.align(tables["checks"], ids, "成交核对")
    a.compare("受阻交易", checks.blocked_trade, 0.)
    a.compare("结算后库存", checks.settled_inventory, 0.)
    cs.check(checks.max_abs.between(0., a.TOL).all() and
             monthly.margin_violation.isin([False, 0]).all(), "成交或保证金核对失败")
    grid = pd.MultiIndex.from_product([specs, list(a.BPS), cs.PORTS, list(a.PERIODS)],
                                      names=["spec", "mode", "portfolio", "period"])
    stats = a.align(tables["summary"], grid, "账户汇总")
    for period, sl in a.PERIODS.items():
        cs.check(stats.xs(period, level="period").n.eq(len(a.MONTHS[sl])).all(), "分段月数不符")
    pairs, deleted = checked_contrasts(tables, edges, stats)
    paths, scores = {}, {}
    for old, new in edges:
        cfg = dict(old=old, new=new, sleeves=LEGS)
        data = cs.aligned(tables["monthly"], cfg)
        values, bands = cs.metrics(data, tables["summary"], cfg)
        bands = bands.set_index(["mode", "portfolio", "block"], verify_integrity=True)
        ref = pairs.xs((old, new, "full"), level=["ref", "spec", "period"])
        a.compare("三种块长的配对区间", bands, ref.loc[bands.index, bands.columns])
        for (mode, role), x in data.items():
            spec = cfg[role]
            if (spec, mode) in paths:
                continue
            paths[spec, mode] = x
            for pf in cs.PORTS:
                scores[spec, mode, pf] = values.loc[mode, pf, role]
    return paths, scores, pairs, deleted


def factor_table(paths, attribution, edges):
    """同一份日因子只聚合一次。每个账户水平和每条配对差各拟合一次。"""
    factors = cs.ff.factors_monthly().loc[a.MONTHS, cs.ff.FF6]
    design = np.column_stack([np.ones(len(factors)), factors.to_numpy()])
    cs.check(np.linalg.matrix_rank(design) == len(TERMS), "六因子矩阵不满秩")
    saved = attribution.loc[(attribution.model == "FF6") & (attribution.lag == 5)].set_index(
        ["mode", "portfolio", "spec"], verify_integrity=True)
    refs = {new: old for old, new in edges}
    cs.check(len(refs) == len(edges), "每个候选需要唯一的对照")
    rows = []
    for (spec, mode), frame in paths.items():
        for pf in cs.PORTS:
            series = {"level": frame[pf] - frame.rf}
            if spec in refs:
                series["delta"] = frame[pf] - paths[refs[spec], mode][pf]
            for role, y in series.items():
                cs.check(y.index.equals(a.MONTHS) and np.isfinite(y).all(), "回归月份不符")
                coef = np.linalg.lstsq(design, y.to_numpy(), rcond=None)[0]
                exact = np.max(np.abs(y.to_numpy() - design @ coef)) < 1e-14
                fits = {} if exact else {r["lag"]: r for r in cs.ff.fit_ff6(y, factors)}
                for lag in (3, 4, 5):
                    fit = {} if exact else fits[lag]
                    for j, term in enumerate(TERMS):
                        scale = 1 if j else 12
                        b = coef[j]
                        if not exact:
                            a.compare("六因子系数", b, fit["beta_" + term if j else "alpha_monthly"])
                        se = fit.get("se_" + term if j else "alpha_se_monthly", np.nan)
                        t = b / se if se > 0 else np.nan
                        rows.append(dict(mode=mode, portfolio=pf, spec=spec, role=role,
                                         ref=refs[spec] if role == "delta" else "",
                                         lag=lag, term=term, n=len(y), estimate=b*scale, se=se*scale,
                                         t=t, p=2*cs.norm.sf(abs(t)), lo=(b-1.96*se)*scale,
                                         hi=(b+1.96*se)*scale, r2=fit.get("r2", np.nan)))
    result = pd.DataFrame(rows).set_index(
        ["mode", "portfolio", "spec", "role", "lag", "term"], verify_integrity=True)
    for spec, mode in paths:
        for pf in cs.PORTS:
            key = mode, pf, spec
            level = result.xs((*key, "level"), level=[0, 1, 2, 3])
            if mode == "fixed" or (mode, pf.upper(), spec) in saved.index:
                source = saved.loc[mode, pf.upper(), spec]
                alpha = level.loc[(5, "alpha"), :]
                a.compare("原审计 NW5", [alpha.estimate, alpha.lo, alpha.hi,
                                       level.at[(5, "mktrf"), "estimate"], level.at[(5, "umd"), "estimate"]],
                          source[["alpha_ann", "lo", "hi", "market_beta", "umd"]])
            if spec in refs:
                old = result.xs((mode, pf, refs[spec], "level"), level=[0, 1, 2, 3])
                delta = result.xs((*key, "delta"), level=[0, 1, 2, 3])
                a.compare("配对回归系数", delta.estimate, level.estimate - old.estimate)
    return result


def nav_key(spec, mode, pf):
    return f"{mode}_{pf}_{spec}"


def wealth_table(paths):
    """全组共用三个基准和同一行期初净值。"""
    first = next(iter(paths.values()))
    ret = pd.DataFrame(dict(rf=first.rf, market=first.mkt, mix=.9*first.rf + .1*first.mkt))
    for (spec, mode), x in paths.items():
        for pf in cs.PORTS:
            ret[nav_key(spec, mode, pf)] = x[pf]
    nav = (1 + ret).cumprod()
    nav.loc[a.MONTHS[0] - 1] = 1.
    nav = nav.sort_index()
    a.compare("净值逐月还原", nav.pct_change(fill_method=None).iloc[1:], ret)
    return nav


def account_table(paths, scores, nav):
    """PB 费用记正数，单列现金和抵押利息。各项已按账户本金折算。"""
    rows = []
    for (spec, mode), x in paths.items():
        interest = x.cash_interest + x.proceeds_interest + x.short_margin_interest + x.futures_margin_interest
        other = x.unborrowable_cost + x.futures_basis_roll_cost + x.violation_spread_cost
        a.compare("自由现金利息", x.cash_interest, x.free_cash * x.rf)
        a.compare("PB 只计一次利息", x.v0, x.ls_net + interest - x.financing_cost - x.borrow_fee - other)
        a.compare("成交费", x.trade_cost, 2*x.turnover*a.BPS[mode]/10000)
        for pf, scale in a.PORTS.items():
            z = scores[spec, mode, pf]
            wealth = nav[nav_key(spec, mode, pf)]
            a.compare("期末净值", wealth.iloc[-1], z.terminal)
            rel = wealth / nav.market
            underwater = rel < rel.cummax()
            longest = underwater.groupby((~underwater).cumsum()).sum().max()
            active = (x[pf] - x.mkt).to_numpy()
            fees = 12*scale*(x.trade_cost + x.borrow_fee + other + x.financing_cost).mean()
            gross = 12*scale*(x.ls_net + x.trade_cost).mean()
            carry = 12*scale*interest.mean()
            a.compare("年化超额拆分", z.excess_ann,
                      gross + carry - fees + 12*((1-scale)*x.mkt - x.rf).mean())
            rows.append(dict(spec=spec, mode=mode, portfolio=pf, **z.to_dict(),
                             geo_rf=z.cagr-a.cagr(x.rf.to_numpy()),
                             geo_market=z.cagr-a.cagr(x.mkt.to_numpy()),
                             ir=a.sharpe(active), te=active.std(ddof=1)*np.sqrt(12),
                             win36=(rel.iloc[36:].to_numpy() > rel.iloc[:-36].to_numpy()).mean(),
                             underwater_months=int(longest), gross_ann=gross, interest_ann=carry,
                             financing_ann=12*scale*x.financing_cost.mean(),
                             other_ann=12*scale*other.mean(), fees_ann=fees,
                             free_cash=scale*x.free_cash.mean(), borrowing=scale*x.borrowing.mean(),
                             stock_gross=scale*x.gross_exposure.mean(), futures=scale*x.futures_notional.mean(),
                             margin=scale*x.margin_required.mean(), unfilled=scale*x.unfilled_abs.mean()))
    return pd.DataFrame(rows).set_index(["spec", "mode", "portfolio"], verify_integrity=True)


def reconcile_official(paths, legs):
    """选用现行 K6 发布物。历史回放同名的 ipca 列曾指 K9。"""
    cs.check(current.BASELINE == BASE and current.IPCA_K == 6, "正式版本已变，请复审报告")
    dates = pd.DatetimeIndex(legs.formation_date)
    cs.check(dates.to_period("M").equals(a.FORM) and "pit" in legs, "风险史形成月或占位列不符")
    history = current.risk_history()
    cs.check((dates.to_period("M") + 1).equals(history.index), "风险史实现月错位")
    pnl = legs[list(current.SOURCES)].to_numpy(float)
    errors = {"risk": a.compare("四腿 190 月风险史", pnl, history)}
    for mode, name in (("fixed", "current_monthly.csv"), ("stress", "stress_monthly.csv")):
        ref = current._read(name)  # 同时核验正式发布物的审计记录与文件签名
        ref = a.align(ref, a.CALENDAR, "正式月账")
        frame = paths[BASE, mode]
        cs.check(ref.spec.eq(BASE).all() and ref["mode"].eq(mode).all()
                 and pd.DatetimeIndex(ref.formation_date).equals(pd.DatetimeIndex(frame.formation_date)),
                 "正式账户版本或形成日期有误")
        cols = ref.columns.difference(["mode", "spec", "formation_date"])
        errors[mode] = a.compare(f"正式 {mode} 账户", frame[cols], ref[cols])
    for frame in paths.values():
        cs.check(pd.DatetimeIndex(frame.formation_date).equals(dates[60:]), "决策日与风险历史不符")
    return pnl, errors


def budget_table(raw, paths, pnl):
    """按 V0 本金报告绝对预算，按实际分配的四腿合计计算集中度。"""
    idx = pd.MultiIndex.from_product([list(CASES), a.CALENDAR], names=["spec", "month"])
    budgets = a.align(raw, idx, "逐月预算")
    numbers = [*LEGS, *RC, "reserve", "vol", "gross_before", "gross_after"]
    cs.check(np.isfinite(budgets[numbers]).all().all() and (budgets[LEGS] >= 0).all().all()
             and budgets.reserve.between(-a.EPS, 1, inclusive="left").all()
             and budgets.vol.gt(0).all() and budgets.gross_after.ge(0).all()
             and (budgets.gross_after <= budgets.gross_before + a.TOL).all(), "预算、风险或股票毛名义无效")
    a.compare("四腿与留账合计", budgets[LEGS].sum(axis=1) + budgets.reserve, 1.)
    a.compare("带符号风险份额", budgets[RC].sum(axis=1), 1.)
    base, cap = budgets.loc[BASE], budgets.loc[MAIN]
    rows = []
    for spec in CASES:
        b = budgets.loc[spec]
        w = b[LEGS]
        for mode in a.BPS:
            a.compare("两档共用目标预算", paths[spec, mode][list(current.WEIGHTS)], w)
        if spec not in ("cash50", "match50"):
            a.compare("满配预算", b.reserve, 0.)
        if spec in (MAIN, "cap40", "cap60", "half_nav"):
            limit = {MAIN: .5, "cap40": .4, "cap60": .6, "half_nav": 5/9}[spec]
            cs.check((w <= limit + a.TOL).all().all(), f"{spec} 超过政策上限")
        if spec == "cash50":
            a.compare("只截断 IPCA6", w, base[LEGS].assign(ipca=base.ipca.clip(upper=.5)))
        # 只用上次决策前已实现的 36 行。风险贡献允许负值，不对其取绝对值。
        for i in range(0, len(b), 6):
            sample = pnl[60+i-36:60+i]
            block = w.iloc[i:i+6].to_numpy()
            a.compare("半年内预算", block, np.tile(block[0], (len(block), 1)))
            weighted = sample * block[0]
            total = weighted.sum(axis=1)
            centered = total - total.mean()
            rc = (weighted - weighted.mean(axis=0)).T @ centered / (centered @ centered)
            a.compare("持有期风险份额", b[RC].iloc[i:i+6], np.tile(rc, (len(block), 1)))
            a.compare("持有期事前年化波动", b.vol.iloc[i:i+6], total.std(ddof=1)*np.sqrt(12))
            if spec == "match50":
                scale = min(1., base.vol.iloc[i]/cap.vol.iloc[i])
                a.compare("单向匹配风险", block[0], cap[LEGS].iloc[i]*scale)
        shares = w.div(w.sum(axis=1), axis=0)
        hhi = shares.pow(2).sum(axis=1)
        largest = w.max(axis=1)
        rows.append(dict(spec=spec, **b[numbers].mean().to_dict(),
                         ipca_peak=b.ipca.max(), ipca_allocated=shares.ipca.mean(),
                         rc_ipca_min=b.rc_ipca.min(), rc_ipca_max=b.rc_ipca.max(),
                         any_negative_rc=int((b[RC] < -a.EPS).any(axis=1).sum()),
                         ipca_majority=int((b.ipca > .5+a.EPS).sum()),
                         v10_ipca=.9*b.ipca.mean(), v10_ipca_peak=.9*b.ipca.max(),
                         v10_majority=int((.9*b.ipca > .5+a.EPS).sum()),
                         peak=largest.max(), v10_peak=.9*largest.max(),
                         hhi=hhi.mean(), effective=(1/hhi).mean(), reserve_peak=b.reserve.max(),
                         reserve_months=int((b.reserve > a.EPS).sum()),
                         offset=(b.gross_before-b.gross_after).mean()))
    return budgets, pd.DataFrame(rows).set_index("spec")


def plot_tools():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


STYLE = {"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
         "axes.unicode_minus": False, "font.size": 10, "axes.titleweight": "bold",
         "axes.titlecolor": "#17334b", "text.color": "#17334b", "axes.edgecolor": "#c8d3dd",
         "xtick.color": "#495c6d", "ytick.color": "#495c6d"}
BLUE, RED, GREEN = "#235780", "#c74b22", "#087e74"


def format_time(ax, decimals=0):
    from matplotlib.dates import DateFormatter, YearLocator
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_locator(YearLocator(2))
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.yaxis.set_major_formatter(PercentFormatter(1., decimals=decimals))
    ax.margins(x=.015)
    ax.grid(axis="y", color="#e4ebf1")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.tick_params(length=0)


def draw_primary(nav, budgets, dest):
    plt = plot_tools()
    dates = nav.index.to_timestamp("M")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        fig.suptitle("主方案与正式四腿  ·  单边 10 基点  ·  2015 年 2 月至 2025 年 11 月", fontsize=16)
        for ax, pf in zip(axes[0], cs.PORTS, strict=True):
            for spec, color in ((BASE, BLUE), (MAIN, RED)):
                k = nav_key(spec, "fixed", pf)
                ax.plot(dates, nav[k]-1, color=color, lw=2, label=f"{LABELS[spec]}  {nav[k].iloc[-1]-1:.1%}")
            for k, label, color, ls in (("rf", "现金", "#7361a2", ":"),
                                        ("mix", "九成现金加一成市场", GREEN, "--"),
                                        ("market", "美国市场", "#8997a5", "-.")):
                ax.plot(dates, nav[k]-1, color=color, ls=ls, lw=1.3, label=f"{label}  {nav[k].iloc[-1]-1:.1%}")
            ax.set_title(f"{pf.upper()}  每元本金的累计净收益", loc="left")
        exposure, drawdown = axes[1]
        exposure.set_title("IPCA6 占 V0 预算和事前风险的比例", loc="left")
        drawdown.set_title("V10 从此前净值高点的回撤", loc="left")
        exposure.axhline(.5, color="#9ca9b2", lw=.8)
        for spec, color in ((BASE, BLUE), (MAIN, RED)):
            b = budgets.loc[spec]
            for field, title, ls in (("ipca", "预算", "-"), ("rc_ipca", "风险份额", "--")):
                exposure.step(dates, np.r_[b[field].iloc[0], b[field]], where="pre",
                              color=color, ls=ls, lw=1.8, label=f"{LABELS[spec]} · {title}")
            path = nav[nav_key(spec, "fixed", "v10")]
            drawdown.plot(dates, path/path.cummax()-1, color=color, lw=1.6, label=LABELS[spec])
        for ax in axes.flat:
            format_time(ax, 1 if ax is drawdown else 0)
            ax.legend(loc="upper left", bbox_to_anchor=(0, -.08), frameon=False,
                      ncol=2, fontsize=9, columnspacing=1.2)
        fig.savefig(dest, dpi=155, bbox_inches="tight")
        plt.close(fig)


def draw_comparisons(nav, base, groups, labels, dest):
    """按经济规则分组，同列同账户费率。每组至多四个候选，复用一条对照。"""
    plt = plot_tools()
    dates = nav.index.to_timestamp("M")
    columns = list(product(a.BPS, cs.PORTS))
    colors = (RED, GREEN, "#8055a2", "#b68513")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(groups), len(columns), squeeze=False, sharex=True, sharey=True,
                                 figsize=(16, 3.15*len(groups)+.7), layout="constrained")
        fig.suptitle("同一本金的累计净收益  ·  按登记分组  ·  蓝色虚线为" + labels[base], fontsize=16)
        for i, (row, group) in enumerate(zip(axes, groups, strict=True)):
            cs.check(1 <= len(group) <= len(colors), "每组应含一至四条候选曲线")
            for ax, (mode, pf) in zip(row, columns, strict=True):
                for spec, color in zip(group, colors):
                    ax.plot(dates, nav[nav_key(spec, mode, pf)]-1, color=color,
                            label=labels[spec], lw=1.6)
                ax.plot(dates, nav[nav_key(base, mode, pf)]-1, color=BLUE, ls="--", lw=1.8)
                format_time(ax)
                if i == 0:
                    ax.set_title(f"{pf.upper()}  ·  单边 {a.BPS[mode]} 基点")
            row[0].legend(loc="upper left", frameon=False, fontsize=9)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)


def draw_intervals(pairs, edges, labels, dest):
    plt = plot_tools()
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, .44*len(edges)+1.6), sharey=True, layout="constrained")
        fig.suptitle("V10 候选减对照  ·  单边 10 基点  ·  12 月块配对 95% 区间", fontsize=15)
        for ax, metric, title, scale in zip(axes, ("ds", "dc"), ("超额夏普差", "复合年化差（百分点）"),
                                             (1, 100), strict=True):
            ax.set_title(title, loc="left")
            ax.axvline(0., color="#738494", lw=1, ls="--")
            for i, edge in enumerate(edges):
                r = pairs.loc[(*edge, *PRIMARY)]
                color = RED if i == 0 else BLUE
                ax.hlines(i, r[metric+"_lo"]*scale, r[metric+"_hi"]*scale, color=color, lw=2)
                ax.scatter(r[metric]*scale, i, s=38, color=color, zorder=3)
            ax.set_yticks(range(len(edges)), [labels[new] for _, new in edges])
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e4ebf1")
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
        axes[0].invert_yaxis()
        fig.savefig(dest, dpi=150, bbox_inches="tight")
        plt.close(fig)


def md_table(headers, rows):
    def line(fields):
        return "| " + " | ".join(map(str, fields)) + " |"
    return "\n".join([line(headers), line(["---"] + ["---:"]*(len(headers)-1)),
                      *(line(row) for row in rows)])


def performance_tables(metrics, labels):
    """每个数字对依次对应常规费率和压力费率。"""
    tables = []
    for pf in cs.PORTS:
        rows = []
        for spec, label in labels.items():
            both = [metrics.loc[spec, m, pf] for m in ("fixed", "stress")]
            rows.append([label, *[" / ".join(format(z[k]*mul, fmt) for z in both)
                                  for k, mul, fmt in (("terminal", 1, ".3f"), ("cagr", 1, ".2%"),
                                                      ("sharpe", 1, ".3f"), ("vol", 1, ".2%"),
                                                      ("mdd", 1, ".2%"), ("turnover", 1, ".2%"),
                                                      ("fees_ann", 10000, ".1f"))]])
        tables.append(md_table([pf.upper(), "期末净值", "复合年化", "超额夏普", "年化波动",
                                "最大回撤", "月均换手", "年化费用（基点）"], rows))
    return "\n\n".join(tables)


def paired_tables(pairs, deleted, edges, labels):
    first, checks = [], []
    for old, new in edges:
        primary = pairs.loc[(old, new, *PRIMARY)]
        first.append([labels[new], scoring.interval(primary), f"{primary.p:.5f}",
                      f"{primary.holm:.5f}", scoring.interval(primary, "dc")])
        loo = deleted.xs((old, new, "fixed", "v10", "full"), level=[0, 1, 2, 3, 4]).ds
        scenarios = [("fixed", "v10", "early", 12), ("fixed", "v10", "late", 12),
                     ("fixed", "v0", "full", 12), ("stress", "v10", "full", 12),
                     ("stress", "v0", "full", 12)]
        cells = [f"{pairs.at[(old, new, *key), 'ds']:+.3f}" for key in scenarios]
        checks.append([labels[new], *cells, f"{int(primary.loo_positive)}/{len(loo)}",
                       f"{loo.min():+.3f} 至 {loo.max():+.3f}"])
    return "\n\n".join([
        md_table(["V10 候选", "夏普差及 95% 区间", "原始 p", "Holm p",
                  "复合年化差及 95% 区间（百分点）"], first),
        "下表均为超额夏普差。前 60 月和后 70 月按 V10 单边 10 基点计算，删年按实现年逐一剔除。",
        md_table(["候选", "前 60 月", "后 70 月", "V0 低费", "V10 高费", "V0 高费",
                  "删年正差次数", "删年范围"], checks)])


def exposure_tables(fits, base, main, labels):
    def number(value, fmt):
        return format(value, fmt) if np.isfinite(value) else "不可估"

    def cell(row, term):
        return number(row.estimate, "+.3%" if term == "alpha" else "+.4f") + (
            " (" + number(row.t, "+.2f") + ")")

    rows = []
    for term, name in TERMS.items():
        levels = [fits.loc["fixed", "v10", s, role, 5, term]
                  for s, role in ((base, "level"), (main, "level"), (main, "delta"))]
        ps = [number(fits.at[("fixed", "v10", main, "delta", lag, term), "p"], ".4g")
              for lag in (3, 4, 5)]
        rows.append([name, *(cell(r, term) for r in levels), " / ".join(ps)])
    detail = []
    for spec, label in labels.items():
        key = ("fixed", "v10", spec, "level" if spec == base else "delta", 5)
        alpha = fits.loc[(*key, "alpha")]
        detail.append([label if spec == base else label+" 减正式", number(alpha.estimate, "+.3%"),
                       number(alpha.p, ".4g"), *(number(fits.at[(*key, term), "estimate"], "+.4f")
                                                for term in cs.ff.FF6)])
    return "\n\n".join([
        md_table(["V10 单边 10 基点", labels[base], labels[main], "新减旧", "增量 p（NW3 / 4 / 5）"], rows),
        "上表括号内为 NW5 的 t 值。下表首行给出正式账户水平，其余各行给出相对正式账户的变化。",
        md_table(["同窗 V10", "年化 α", "NW5 的 α 检验 p", *list(TERMS.values())[1:]], detail)])


def concentration_tables(capital, metrics):
    allocation, risk, cash = [], [], []
    for spec, label in LABELS.items():
        b = capital.loc[spec]
        z = metrics.loc[spec, "fixed", "v0"]
        allocation.append([label, *(f"{b[k]:.1%}" for k in [*LEGS, "reserve"]),
                           f"{b.v10_ipca:.1%}", f"{b.v10_peak:.1%}",
                           f"{b.ipca_majority:.0f} / {b.v10_majority:.0f}", f"{b.effective:.2f}"])
        risk.append([label, *(f"{b[k]:.1%}" for k in RC), f"{b.any_negative_rc:.0f}",
                     f"{b.vol:.2%}", f"{z.vol:.2%}"])
        cash.append([label, f"{b.gross_before:.1%}", f"{b.gross_after:.1%}", f"{b.offset:.1%}",
                     f"{z.stock_gross:.1%}", f"{b.reserve:.1%}", f"{z.free_cash:.1%}",
                     f"{z.borrowing:.2%}", f"{z.interest_ann:.3%}"])
    return "\n\n".join([
        "### 资金集中在哪条腿",
        "四腿和留账列为 V0 预算的月均值。V10 另持一成市场。峰值取任一交易腿占 V10 总本金的最高比例，"
        "过半月数按 IPCA6 严格超过各自总本金的 50% 统计，刚好一半不计。",
        md_table(["方案", "核心", "预测修正", "净发行", "IPCA6", "留账", "V10 的 IPCA6",
                  "V10 峰值", "过半月数 V0 / V10", "有效腿数"], allocation),
        "每月先把已分配的四个比例归一，再求平方和（HHI），其倒数为有效腿数，最后按月平均。"
        "四腿均分得到 4。把四条腿同时缩小一半，留账增加，已分配部分的集中度保持原值。",
        "### 谁承担了风险",
        "风险份额是每腿加权损益与组合损益的协方差除以组合方差，合计 100%。"
        "负值表示该腿在估计窗内提供对冲。负值月统计任一腿为负的月份。"
        "事前波动由四腿交易损益估计，实际波动取单边 10 基点的 V0 总资本净收益。",
        md_table(["方案", "核心", "预测修正", "净发行", "IPCA6", "负值月", "事前年化", "实际年化"], risk),
        "### 从目标到实际现金",
        "下表按 V0 单边 10 基点列示。合并前后为股票目标绝对名义之和，抵销量为二者之差。"
        "实际毛敞口取成交后的多头加空头绝对名义。三者均不含核心市场合约。受阻旧仓会使实际值偏离目标。"
        "目标抵销量不能直接当成节约的交易额。利息收入包含自由现金、卖空所得和保证金利息，借款利息列入费用。",
        md_table(["方案", "合并前", "合并后", "抵销量", "实际毛敞口", "留账", "自由现金", "借款",
                  "年化利息收入"], cash)])


def primary_summary(metrics, capital):
    rows = []
    for pf, s in product(cs.PORTS, (BASE, MAIN)):
        z = metrics.loc[s, "fixed", pf]
        b = capital.loc[s]
        rows.append([pf.upper()+" "+LABELS[s], f"{a.PORTS[pf]*b.ipca:.1%}", f"{z.cagr:.3%}",
                     f"{100*z.geo_rf:+.3f}", f"{100*z.geo_market:+.3f}", f"{z.sharpe:.3f}",
                     f"{z.mdd:.2%}", f"{metrics.at[(s, 'stress', pf), 'sharpe']:.3f}"])
    return md_table(["账户", "IPCA6 预算", "复合年化", "减现金（百分点）", "减市场（百分点）",
                     "超额夏普", "最大回撤", "20 基点夏普"], rows)


def mechanism(metrics, capital):
    u, v = (metrics.loc[s, "fixed", "v10"] for s in (BASE, MAIN))
    b, c, cash, match, erc = (capital.loc[s] for s in (BASE, MAIN, "cash50", "match50", "erc36"))
    gross = v.gross_ann - u.gross_ann
    carry = v.interest_ann - u.interest_ann
    trade = 12*(u.trade_cost - v.trade_cost)
    borrow = 12*(u.borrow_fee - v.borrow_fee)
    other = u.financing_ann + u.other_ann - v.financing_ann - v.other_ann
    a.compare("年化算术增量", gross + carry + trade + borrow + other, v.excess_ann-u.excess_ann)
    kept = metrics.loc["cash50", "fixed", "v10"]
    scaled = metrics.loc["match50", "fixed", "v10"]
    return f"""George 与 Hwang（2004）把过去高点视为投资者的价格锚。若投资者迟迟不愿在高位追认好消息，接近高点的股票仍可能继续上涨。Kelly、Pruitt 与 Su（2019）用公司特征解释共同风险。高点、盈利修正和模型持仓可能同时押注同一批赢家，分散资金未必分散损失。参见[四腿说明的参考文献 1、4](../../四腿交易策略完整说明.md)。

**资本与风险。** IPCA6 在 V0 的平均预算从 {b.ipca:.2%} 变为 {c.ipca:.2%}，风险份额从 {b.rc_ipca:.2%} 变为 {c.rc_ipca:.2%}。等风险贡献方案下，IPCA6 平均承担 {erc.rc_ipca:.2%} 的事前风险，获得 {erc.ipca:.2%} 的资金，在 V10 仍有 {int(erc.v10_majority)} 个月占总本金过半。风险平价约束各腿与组合的协动，单腿资金上限需要另行约定。

**资金去了哪里。** IPCA6 的股票目标绝对权重合计归一到 1，另三腿原始多空两侧各为 1，核心还有缩放和对冲。重分后，平均合并股票目标从 {b.gross_after:.2%} 变为 {c.gross_after:.2%}。只截断 IPCA6 时平均留账 {cash.reserve:.2%}，V0 平均自由现金为 {metrics.at[('cash50', 'fixed', 'v0'), 'free_cash']:.2%}。对全组合单向缩小时平均留账 {match.reserve:.2%}，事前波动为 {match.vol:.2%}，正式为 {b.vol:.2%}，满额重分为 {c.vol:.2%}。该缩放只限制四腿的估计波动，无法锁定 PB 结算后或加市场后的实际波动。

**留账如何改变分母。** 截断留账时，IPCA6 平均占 V0 总本金 {cash.ipca:.2%}，占已分给四腿的资金 {cash.ipca_allocated:.2%}。在单边 10 基点的 V10 中，满额重分、截断留账和限额缩放的超额夏普依次为 {v.sharpe:.3f}、{kept.sharpe:.3f}、{scaled.sharpe:.3f}，实际年化波动依次为 {v.vol:.2%}、{kept.vol:.2%}、{scaled.vol:.2%}。三者都对正式逆波动做配对检验，相互之间只并列展示。

**费用能解释多少变化。** 10 基点 V10 年化算术超额从 {u.excess_ann:.3%} 变为 {v.excess_ann:.3%}。新减旧共 {(v.excess_ann-u.excess_ann)*10000:+.1f} 基点，其中费前交易损益贡献 {gross*10000:+.1f}，利息收入 {carry*10000:+.1f}，交易费 {trade*10000:+.1f}，可借部分借券费 {borrow*10000:+.1f}，融资、不可借惩罚与合约费用合计 {other*10000:+.1f}。正值增加净收益。这些贡献可以相加解释算术差，复合年化还取决于收益路径。"""


def conclusion(metrics, pairs, fits):
    pair = pairs.xs((BASE, MAIN), level=["ref", "spec"])
    test = pair.loc[PRIMARY]
    u, v = (metrics.loc[s, "fixed", "v10"] for s in (BASE, MAIN))
    alpha = fits.loc["fixed", "v10", MAIN, "delta", 5, "alpha"]
    ci = f"[{alpha.lo*100:+.3f}, {alpha.hi*100:+.3f}]" if np.isfinite(alpha.se) else "不可估"
    evidence = ("在全族 5% 水平下未检出明确差异" if test.holm >= .05 else
                "在全族 5% 水平下检出正差" if test.ds > 0 else "在全族 5% 水平下检出负差")
    return f"""**主方案的取舍。** 四腿各限一半后，单腿最多占 V10 总本金的 45%。单边 10 基点下，V10 超额夏普差为 {scoring.interval(test)}，{evidence}。复合年化差为 {scoring.interval(test, 'dc')} 个百分点。年化波动变化 {100*(v.vol-u.vol):+.3f} 个百分点，月末回撤变化 {100*(v.mdd-u.mdd):+.3f} 个百分点（正值表示变浅），年化费用变化 {10000*(v.fees_ann-u.fees_ann):+.1f} 基点。FF6 年化 α 差为 {alpha.estimate*100:+.3f} 个百分点，NW5 的 95% 区间为 {ci} 个百分点。

{scoring.conclusion(pair, len(EDGES))}

主方案相对全额持有美国市场的复合年化差为 {v.geo_market*100:+.3f} 个百分点，单市场 β 为 {v.beta:+.3f}，跟踪误差 {v.te:.2%}，信息比率 {v.ir:+.3f}。滚动 36 月累计跑赢比例为 {v.win36:.1%}，相对市场财富连续低于前高最长 {int(v.underwater_months)} 个月。区间含零不能证明等价。若未来独立样本中受限时的共同亏损或交易费用增加，即使资金更分散，也会削弱限额改善收益风险取舍的解释。"""


def report(metrics, capital, pairs, deleted, fits, nav, errors):
    design = md_table(["方案", "清单标识", "预算规则及用途"],
                      [(label, spec, description) for spec, (label, description) in CASES.items()])
    primary = pairs.loc[(BASE, MAIN, *PRIMARY)]
    b, c = capital.loc[BASE], capital.loc[MAIN]
    end = nav.iloc[-1]
    return f"""# 四腿组合给 IPCA6 多少资金

## 1. 投资思路

投资者可能低估连续上修盈利、接近高点或减少股本的公司，也可能高估持续下修、走势偏弱或扩大股本的公司。四条腿交易这些相对差异。若一个低波动模型长期拿到多数资金，财报重述或模型失效就可能同时影响大量仓位。给每腿设一半的上限，预期会减少这种依赖。反例是其余三腿交易更贵或在同一时期亏损，限额反而增加波动。

**预登记主方案 cap50 对正式 four_iv_k6。** 在 2015 年 2 月至 2025 年 11 月的 130 个共同实现月中，IPCA6 占 V10 总本金的平均预算从 {b.v10_ipca:.2%} 变为 {c.v10_ipca:.2%}。单边 10 基点 V10 的净超额夏普差为 **{scoring.interval(primary)}**，12 项 Holm 校正后 p = {primary.holm:.5f}。下表除末列外使用单边 10 基点，年化差按两条复合年化收益相减。

{primary_summary(metrics, capital)}

![主方案与正式版两套账户的累计收益、资金与风险占比、回撤](scoring/primary.png)

## 3. 策略定义

每个交易月末按 CRSP 永久证券编号选股。交易所代码限 1、2、3，原始股价绝对值至少 5 美元，复权收盘价及滞后市值有效，按滞后市值取前 3,000 只。所有方案共用四腿及成交规则，差异仅在外层预算。

| 资金腿 | 信号、方向和交易周期 |
|---|---|
| 核心动量 Core V2 | 月末合成跳过近 21 日的 105 日日内动量和 52 周高点接近度，内部逆波动权重各限 40% 至 60%。多最高十分组，空最低十分组，各侧等权。按 126 日波动向 12% 缩放，最高 1.5 倍，按 36 月市场 β 对冲 |
| 盈利预测 IBES6 | 仅取形成日前可用的当月季度预测快照。上修减下修人数除以预测人数，近六月至少三月有效且含本月。月末按平均广度严格高于 80 分位做多、低于 20 分位做空，各侧等权 |
| 季度净发行 | 每季末按 252 个交易日内拆股调整股数对数变化的负值排序。多最高十分组，空最低十分组，各侧等权，季中延续漂移持仓 |
| 冻结 OLS18 与 IPCA6 | 月末按截面缩尾和标准化后的 18 项特征，用训练期各月截面斜率的均值预测相对收益。以条件协方差逆矩阵调整预测，正权重做多、负权重做空，目标绝对权重之和归一至 1 |

共同风险史从 2010 年 2 月实现，预热 60 月。首次于 2015 年 1 月 30 日取 2012 年 2 月至 2015 年 1 月已实现的 36 行独立腿净交易损益，每半年重估一次，含首次共 22 次。风险史只扣单边 10 基点交易费，未加入 PB 现金、融资和借券。两档共用预算，分别按单边 10、20 基点执行。

{design}

**执行与现金。** 按证券合并四腿目标，与漂移库存求净订单，下一交易日收盘成交。无有效报价时保留旧仓，不收未成交费用。计入含股息和退市的总收益，退市当天只结算一次。等待成交期间的旧仓损益归到实际发生月。借券按合并后的空头市值分档估算。PB 按成交后的多空和合约名义计算保证金、现金和借款。自由现金、卖空所得和保证金分别计息，借款按 RF 加年化 50 基点计费。**未分配预算只减少交易目标，账户不再按留账额追加 RF。** V0 是含上述收支的总资本净收益。V10 每月回到 90% V0 加 10% 美国市场总收益，市场复制未另扣费。

## 4. 累计收益和同窗对照

初始本金 1 元。同期现金到 {end.rf:.4f} 元，每月九成现金加一成市场到 {end.mix:.4f} 元，项目美国市场总收益到 {end.market:.4f} 元。混合基准匹配 V10 的市场配置，实际 β 会受四腿影响。首图列出三条基准，下图按预算规则分组，各列使用同一纵轴。

![全部候选在 V0、V10 及两档费率下的累计净收益](scoring/wealth.png)

每格依次为 **单边 10 基点 / 20 基点**。波动按净总收益计算，回撤从期初净值 1 起按月末观察。换手为实际净成交名义的一半除以资本。费用含交易、借券、不可借惩罚、融资和合约成本，按月均乘 12，V10 按九成折算。

{performance_tables(metrics, LABELS)}

### 候选减正式版的配对差

![12 项主比较同月配对区间](scoring/intervals.png)

{paired_tables(pairs, deleted, EDGES, LABELS)}

低费和高费分别指 10 和 20 基点。仅对全期低费 V10、12 月块的 12 个夏普差检验统一校正。图表为逐项区间。[全部配对](out/pairs.csv)列出两账户、两费率、全期及两段历史的 6、12、18 月块区间和重抽胜率。

## 5. FF6 归因

正式版和候选分别用总资本净收益减当月 RF。配对回归直接用同月新减旧，RF 已抵销。日因子分别复利到实现月。截距和相应标准误乘 12，六个暴露及其标准误保留原量纲。显著性采用 Newey–West 协方差和双侧正态近似，主读 5 阶，对照 3、4 阶。

{exposure_tables(fits, BASE, MAIN, LABELS)}

[完整六因子结果](scoring/ff6.csv)包含两档费率、两套账户、每个版本及每组差值的全部系数、标准误、t、双侧 p、95% 区间和拟合优度。逐项 p 未做家族校正。残差退化时不可估的统计量留空。[原审计归因](out/attribution.csv)给出 10 基点单市场与六因子模型的 NW5 结果。IPCA 的六个潜在风险方向与这里的六个可观测风格因子定义不同。

## 7. 机制与理论

{mechanism(metrics, capital)}

{concentration_tables(capital, metrics)}

## 9. 结论与局限

{conclusion(metrics, pairs, fits)}

50% 是限制单一模型取得多数预算的政策选择。登记前已查看正式路径和部分事前风险诊断，2015 年前没有满足原预热要求的四腿评价窗。2015 年以来的表现仅描述开发历史，本轮不重选 K、上限、指数或窗口，也不据此升级正式策略。统计区间未覆盖模型筛选、财报修订、真实借券供给、冲击与容量误差。

## 10. 答辩附录

**月末能知道什么？** 月末可用截至当日的自然月交易损益。形成月的完整持有标签须等到再下月首个交易日收盘结算。OLS 的 65 个训练形成月从 2001 年 7 月至 2006 年 11 月，最后标签在 2007 年 1 月 3 日结算。35 个验证形成月从 2007 年 1 月至 2009 年 11 月，最后标签在 2010 年 1 月 4 日结算，早于 1 月 29 日部署。K6 沿用[冻结选择](../k6_adoption_20261215/README.md)。首次账户形成后的 2015 年 2 月 2 日收盘建仓，2 月 3 日才有新仓首笔收盘间收益。

**财报和缺值如何处理？** 年报取报告期末加六个月、有效 pdate 与 fdate 中最晚一天再加一天，核对报告日链接，排除歧义和超过 549 天的记录。研发缺失按零，其余财务特征取截面中位数，价格特征不补。重述数据不能还原全部首次披露值，缺逐条申报映射，仅部分复建 S2。历史渠道实验取 selected，本轮风险史中 ipca 已是 K6，pit 只占位，WQ40 权重恒为零。

**夏普与区间如何复算？** 用项目日 RF 按自然月复利。净总收益减 RF 后，均值乘 12 得年化算术超额，均值除以样本标准差再乘 √12 得标准夏普。循环区块同月抽取新、旧和现金，重复 5,000 次，取 2.5% 和 97.5% 分位。双侧 p 用中心化重抽分布。删年只移除对应实现月，保留已生成的仓位路径。

**核对到哪一步？** 独立复核通过后，报告再核对 190 月四腿风险史与两档正式版各 130 月账户，最大绝对误差分别为 {errors['risk']:.2e}、{errors['fixed']:.2e}、{errors['stress']:.2e}。还原 3,380 行账户记录对应的净值、配对区间和常规费率 NW5 归因。成交证据来自聚合检查表，无法从这些表独立重建每笔订单。

- [研究登记](PREREG.md) · [四腿定义](../../四腿交易策略完整说明.md) · [输入版本](out/manifest.json) · [独立复核](out/audit.json) · [报告版本](scoring/sources.json)
- [风险史](out/legs.csv) · [逐月预算](out/budget.csv) · [资金与风险集中度](scoring/capital.csv) · [账户月账](out/monthly.csv) · [成交核对](out/checks.csv)
- [净值](scoring/wealth.csv) · [绩效与费用](scoring/metrics.csv) · [全期及分段汇总](out/summary.csv) · [删年明细](out/leave_year.csv) · [FF6 明细](scoring/ff6.csv)
"""


def shared_results(tables, edges):
    """同一笔本金、同一 V10 配置及同一 130 月窗口的研究可直接复用。"""
    paths, scores, pairs, deleted = compare_accounts(tables, edges)
    nav = wealth_table(paths)
    metrics = account_table(paths, scores, nav)
    fits = factor_table(paths, tables["attribution"], edges)
    return paths, metrics, pairs, deleted, fits, nav


def write_shared(dest, metrics, pairs, fits, nav, edges, labels, groups):
    """共用四组账户费率组合的净值、绩效和回归，不复制已签名的配对表。"""
    base = edges[0][0]
    cs.check(all(old == base for old, _ in edges) and
             [s for group in groups for s in group] == [new for _, new in edges],
             "绘图需要同一个对照，并按登记次序覆盖全部候选")
    nav.to_csv(dest / "wealth.csv", index_label="month")
    metrics.to_csv(dest / "metrics.csv")
    fits.to_csv(dest / "ff6.csv")
    draw_comparisons(nav, base, groups, labels, dest / "wealth.png")
    draw_intervals(pairs, edges, labels, dest / "intervals.png")


def main():
    target, assets = HERE / "SCORING.md", HERE / "scoring"
    cs.check(not target.exists() and not assets.exists(), "已有评分报告或附件，拒绝覆盖")
    tables, sources = read_audited(HERE, EDGES, extra=("budget",))
    paths, metrics, pairs, deleted, fits, nav = shared_results(tables, EDGES)
    pnl, errors = reconcile_official(paths, tables["legs"])
    budgets, capital = budget_table(tables["budget"], paths, pnl)
    text = report(metrics, capital, pairs, deleted, fits, nav, errors)
    groups = [(MAIN, "cap40", "cap60", "half_nav"), ("cash50", "match50"),
              ("power00", "power25", "power50", "power75"), ("blend50", "erc36")]
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        stage = Path(tmp)
        package = stage / assets.name
        package.mkdir()
        write_shared(package, metrics, pairs, fits, nav, EDGES, LABELS, groups)
        capital.to_csv(package / "capital.csv")
        draw_primary(nav, budgets, package / "primary.png")
        document = stage / target.name
        document.write_text(text, encoding="utf-8")
        cs.check(signatures(HERE, EDGES, [k + ".csv" for k in tables]) == sources,
                 "出报期间输入发生变化")
        sources["outputs"] = {p.relative_to(stage).as_posix(): cs.sha(p)
                              for p in [document, *sorted(package.iterdir())]}
        (package / "sources.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False,
                                                        allow_nan=False) + "\n", encoding="utf-8")
        package.rename(assets)
        try:
            document.rename(target)
        except OSError:
            assets.rename(package)
            raise
    print(target)


if __name__ == "__main__":
    main()
