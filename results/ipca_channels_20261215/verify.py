"""从落盘月账、冻结对照和日因子独立验收 IPCA 渠道实验。

单位腿风险史为已扣交易费的 ls_net。选 K 和配对夏普用 PB 总收益减实现月 RF。
逐证券执行依赖 checks.csv 的日度复核记录，不加载证券面板或调用回测入口。
"""
import hashlib
import json
from itertools import product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.quote_settlement_20261215 import verify as v

a, erc = v.a, v.erc
need, compare = a.require, a.compare
REF = v.HERE / "out"
PIN = "b561436c22b2346685b74e7a02515244a4722718b9b1bf6db1d9edb218059a92"
BASE = "four_iv"
NEW = ("financial", "dynamic", "once", "expanding", "rolling60", "selected",
       "no_price", "no_value", "no_profit", "no_invest", "no_issue")
SPECS = (BASE, *NEW)
GRID = tuple(f"k{k:02d}" for k in range(1, 19))
VALIDATION = pd.period_range("2007-01", "2009-11", freq="M")
PRE = pd.period_range("2010-01", "2014-10", freq="M")
FROZEN = {"fits.csv", "validation.csv", "grid.csv", "pre.csv", "pre_summary.csv",
          "financial.json", "groups.json", "selection.json"}
REQUIRED = FROZEN | {"freeze.json", "standalone.csv", "coverage.csv", "coefficients.csv",
                     *(f"{name}.csv" for name in a.FILES)}


def contrasts(edges):
    """清单按旧、新登记，独立统计和配对表按新、旧索引。"""
    need(isinstance(edges, list) and len(edges) == len(NEW) and
         all(isinstance(e, list) and len(e) == 2 and all(isinstance(s, str) for s in e)
             for e in edges), "预登记比较数量或格式不符")
    refs = {new: old for old, new in edges}
    need(edges[0] == [BASE, "financial"] and
         refs == {"financial": BASE, **dict.fromkeys(NEW[1:], "financial")},
         "每个候选须按预登记对照且只比较一次")
    return [(new, old) for old, new in edges]


def fingerprint():
    raw = (OUT / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    outputs, sources = manifest["outputs"], manifest["sources"]
    need(REQUIRED <= outputs.keys(), f"清单缺少 {sorted(REQUIRED - outputs.keys())}")
    need({p.name for p in OUT.glob("*.csv")} <= outputs.keys(), "存在未签名的 CSV")
    for name, digest in outputs.items():
        path = OUT / name
        need(path.name == name and path.resolve().parent == OUT and path.is_file()
             and a.digest(path) == digest, f"{name} 缺失或签名不符")
    frozen = json.loads((OUT / "freeze.json").read_bytes())
    need(FROZEN <= frozen.keys() and frozen.items() <= outputs.items(), "预验证冻结清单与输出不符")

    # 只重读本次依赖的脚本、归档聚合表和两份小因子文件。
    archived = (REF / "manifest.json").read_bytes()
    need(hashlib.sha256(archived).hexdigest() == PIN, "成交修复版清单已变化")
    ref = json.loads(archived)
    need(ref["sources"].items() <= sources.items(), "继承的来源记录不符")
    for name in ("legs.csv", "monthly.csv"):
        need(a.digest(REF / name) == ref["outputs"][name], f"冻结 {name} 签名不符")
    for path in (REF / "manifest.json", HERE / "PREREG.md", HERE / "run.py", HERE / "model.py",
                 HERE / "financial.py", HERE / "publish.py", Path(__file__), ROOT / "strategy_current.py",
                 ROOT / "compare_strategy.py", Path(v.__file__), Path(a.__file__), Path(erc.__file__),
                 Path(v.prior.__file__), erc.FF, a.FF6, HERE.parent / "ipca_four_review_20261215/run.py",
                 ROOT / "ipca_full.py", ROOT / "ipca_kselect.py", ROOT / "ipca_portfolio.py",
                 ROOT / "characteristics.py", ROOT / "factor_eval.py", ROOT / "walkforward_protocol.py"):
        key = path.resolve().relative_to(ROOT).as_posix()
        need(sources.get(key) == a.digest(path), f"{key} 缺少签名或版本不符")
    return hashlib.sha256(raw).hexdigest(), manifest


def calendar(report):
    daily = pd.read_parquet(erc.FF, columns=["date", "rf", "mkt", "mktrf"])
    daily.index = pd.DatetimeIndex(daily.pop("date"))
    need(daily.index.is_unique and not daily.index.hasnans and
         np.isfinite(daily.values).all() and (daily.values > -1).all(), "日基准无效")
    report["daily_market_max_error"] = compare("日市场收益", daily.mkt, daily.mktrf + daily.rf)
    month = daily.index.to_period("M")
    days = daily.index.to_series().groupby(month)
    rates = np.expm1(np.log1p(daily[["rf", "mkt"]]).groupby(month).sum())
    # 形成月 t 的资金盈亏记入 t+1，完整标签至 t+2 的首个交易日才结算。
    return days.max(), days.min(), rates


def model_records(closes, opens, report):
    """核对落盘的训练支持、决策时钟和删组约束，不重拟合模型。"""
    groups = json.loads((OUT / "groups.json").read_bytes())
    expected = dict(price=["size", "mom", "rev"], value=["bm", "ep"],
                    profit=["gp", "accr", "roe", "roa", "cfo_at", "ato", "pm", "accr_bs"],
                    invest=["ag", "capx_at", "rd_at"], issue=["issuance", "lev"])
    need(set(groups) == set(expected) and
         all(sorted(groups[g]) == sorted(cols) for g, cols in expected.items()), "18 项特征分组不符")
    features = [c for cols in expected.values() for c in cols]
    info = json.loads((OUT / "financial.json").read_bytes())
    need(info["original_target_n"] > 0 and 0 <= info["original_target_max_error"] < 1e-9
         and info["train_z_rows"] > 0 and info["scope"].strip(), "原始目标复现或修正记录无效")
    fits = a.align(a.read(OUT / "fits.csv"), pd.Index([BASE, *GRID], name="spec"), "fits")
    compare("各模型 K", fits.k, [9, *range(1, 19)], 0.)
    need(fits.n.eq(183127).all() and fits.months.eq(65).all() and fits.securities.eq(4778).all(),
         "训练支持不符")
    failed = fits["error"].notna() if "error" in fits else pd.Series(False,index=fits.index)
    fitted = fits.loc[~failed]
    need(BASE in fitted.index and "k09" in fitted.index and len(fitted)>=3
         and np.isfinite(fitted[["median", "iterations", "last_update", "condition"]]).all().all()
         and fitted.iterations.ge(2).all() and fitted.last_update.ge(0).all()
         and fitted.drop(index=BASE).rank_deficient_months.eq(0).all(), "拟合或迭代记录不符")
    report["failed"] = fits.index[failed].tolist()

    dates = closes.loc[a.FORM].dt.strftime("%Y-%m-%d")
    index = pd.MultiIndex.from_product([NEW, dates], names=["spec", "date"])
    coverage = a.align(a.read(OUT / "coverage.csv"), index, "coverage")
    january = dates.iloc[::12]
    annual = np.repeat(january.to_numpy(), 12)[:len(dates)]
    need(np.array_equal(coverage.decision, np.tile(annual, len(NEW))) and
         np.array_equal(pd.DatetimeIndex(coverage.latest), np.tile(opens.loc[a.FORM], len(NEW))),
         "逐月覆盖表的决策或最新结算日不符")
    bounds = coverage[["gross_fallback", "covered_original", "quote_masked_gross", "hhi"]]
    need(bounds.ge(0.).all().all() and bounds.le(1. + a.TOL).all().all()
         and coverage.hhi.gt(0).all() and coverage.loc["financial"].l1_to_fixed.eq(0).all(),
         "风险覆盖、报价剔除或集中度无效")

    ids = pd.MultiIndex.from_product([NEW, january], names=["spec", "decision"])
    coef = a.align(a.read(OUT / "coefficients.csv"), ids, "coefficients")
    need(np.isfinite(coef[features].to_numpy(float)).all(), "OLS 系数无效")
    start = pd.Period("2001-07", freq="M")
    for spec in NEW:
        table = coef.loc[spec]
        # 决策月 t 刚刚结算 t-2 形成的标签，滚动 60 期的首月为 t-61。
        for t, date in january.items():
            row = table.loc[date]
            first = t - 61 if spec == "rolling60" else start
            if spec in ("expanding", "rolling60"):
                last = t - 2
            else:
                last = start + (100 if spec == "once" else 64)
            need(row.months == last.ordinal - first.ordinal + 1 and
                 pd.Timestamp(row["first"]) == closes.loc[first] and
                 pd.Timestamp(row.settled) == opens.loc[last + 2] <= closes.loc[t],
                 f"{spec} {date} 训练窗或结算日不符")
        if spec not in ("expanding", "rolling60"):
            need(table[features].nunique().eq(1).all(), f"{spec} 冻结系数发生变化")
        if spec.startswith("no_"):
            need(table[groups[spec[3:]]].eq(0.).all().all(), f"{spec} 被删除的系数非零")
        if spec in ("selected", "dynamic"):
            compare(f"{spec} 冻结均值", table[features], coef.loc["financial"][features], a.EPS)
    report.update(fits_rows=len(fits), coefficients_rows=len(coef), coverage_rows=len(coverage))


def budgets(closes, report):
    legs = a.read(OUT / "legs.csv")
    frozen = a.read(REF / "legs.csv")
    prefix = ["formation_date", *a.BASE]
    need(list(legs)[:len(prefix)] == prefix and set(legs) == {*prefix, *NEW},
         "单位腿字段或原始五列顺序错误")
    need(legs.formation_date.equals(frozen.formation_date) and
         np.array_equal(pd.DatetimeIndex(legs.formation_date), closes.loc[a.FORM].to_numpy()) and
         (a.FORM[60:] + 1).equals(a.MONTHS), "190 个形成日或暖机窗口错误")
    report["risk_history_error"] = compare("冻结五腿风险史", legs[list(a.BASE)],
                                           frozen[list(a.BASE)], a.EPS)
    pnl = legs.drop(columns="formation_date").astype(float).set_axis(a.FORM + 1)
    need(np.isfinite(pnl.values).all() and (pnl.values > -1).all(), "单位腿收益无效")
    decisions = (a.MONTHS - 1)[::6]
    weights = {}
    for spec in SPECS:
        names = ["ih", "ibes", "neissQ", "ipca" if spec == BASE else spec]
        # 首个决策月 2015-01，只取 2012-02 至 2015-01 的已实现收益。
        sd = np.stack([pnl.loc[t-35:t, names].to_numpy().std(axis=0, ddof=1)
                       for t in decisions])
        need(np.isfinite(sd).all() and (sd > 0).all(), f"{spec} 风险窗口波动退化")
        inv = 1. / sd
        four = inv / inv.sum(axis=1, keepdims=True)
        w = np.insert(four, a.BASE.index("pit"), 0., axis=1)
        weights[spec] = np.repeat(w, 6, axis=0)[:len(a.MONTHS)]
    report.update(legs_rows=len(legs), rebalances=len(decisions))
    return pnl, weights


def accounts(closes, rates, weights, report):
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR],
                                       names=["spec", "mode", "month"])
    df = a.align(a.read(OUT / "monthly.csv"), index, "monthly")
    count = len(SPECS) * len(a.BPS)
    need(np.array_equal(pd.DatetimeIndex(df.formation_date),
                        np.tile(closes.loc[a.MONTHS - 1].to_numpy(), count)), "组合形成日错位")
    expected = np.vstack([weights[s] for s, _ in product(SPECS, a.BPS)])
    active = [c for c in a.WEIGHTS if c != "weight_wq40Q"]
    need(df.weight_wq40Q.eq(0).all() and df[active].gt(0).all().all(), "四腿预算无效或 WQ40 非零")
    compare("四腿预算合计", df[active].sum(axis=1), 1., a.EPS)
    report["weight_max_error"] = compare("独立风险史逐月预算", df[a.WEIGHTS], expected, a.EPS)
    report["weight_mode_max_error"] = compare(
        "两档预算", df.xs("fixed", level="mode")[a.WEIGHTS],
        df.xs("stress", level="mode")[a.WEIGHTS], a.EPS)
    benchmarks = np.tile(rates.loc[a.MONTHS].to_numpy(), (count, 1))
    report["benchmark_max_error"] = compare("组合实现月基准", df[["rf", "mkt"]], benchmarks)
    v.execution_checks(index, report)
    v.ledger(df, benchmarks, report)

    original = a.read(REF / "monthly.csv")
    base = df.loc[df.index.get_level_values("spec") == BASE]
    ref = a.align(original.loc[original.spec.eq(BASE)], base.index, "冻结四腿")
    need(set(df) == set(ref) and base.formation_date.equals(ref.formation_date),
         "组合字段或基准形成日不符")
    fields = ref.columns.drop("formation_date")
    report["baseline_max_error"] = compare("两档 four_iv 全账", base[fields], ref[fields], 1e-11)
    report.update(paths=count, monthly_rows=len(df))
    return {key: frame.droplevel(["spec", "mode"])
            for key, frame in df.groupby(level=["spec", "mode"], sort=False)}


def single(name, specs, forms, calendar_data, report):
    """复用独立 PB 核算。单腿均从空仓启动，10bp，按各自日历验首月成交。"""
    closes, opens, rates = calendar_data
    months = (forms + 1).astype(str)
    index = pd.MultiIndex.from_product([specs, months], names=["spec", "month"])
    df = a.align(a.read(OUT / f"{name}.csv"), index, name)
    need("mode" not in df and df.date.equals(df.formation_date), f"{name} 形成日或费率字段错误")
    need({"settled", "settled_count", "blocked", "blocked_trade", "settled_inventory",
          "max_abs", "unfilled_abs"} <= set(df), f"{name} 缺少结算或成交检查字段")
    for col, expected in (("date", closes.loc[forms]), ("settled", opens.loc[forms + 2])):
        need(np.array_equal(pd.DatetimeIndex(df[col]), np.tile(expected.to_numpy(), len(specs))),
             f"{name} {col} 不符")
    benchmarks = np.tile(rates.loc[forms + 1].to_numpy(), (len(specs), 1))
    err = compare(f"{name} 实现月基准", df[["rf", "mkt"]], benchmarks)
    compare(f"{name} 单腿预算", df[a.WEIGHTS], np.tile([0., 0., 0., 0., 1.], (len(df), 1)), 0.)
    compare(f"{name} 期货名义", df.futures_notional, 0., 0.)
    ledger = df.assign(mode="fixed").set_index("mode", append=True)
    pb = {}
    with patch.object(a, "CALENDAR", months):
        v.ledger(ledger, benchmarks, pb)
    for col in ("blocked_trade", "settled_inventory"):
        compare(f"{name} {col}", df[col], 0., 0.)
    need(df.max_abs.between(0., a.TOL).all(), f"{name} 日度对账超限")
    for col in ("blocked", "settled_count"):
        counts = df[col].to_numpy(float)
        need(np.isfinite(counts).all() and (counts >= 0).all() and
             (counts == np.floor(counts)).all(), f"{name} {col} 非有效计数")
    need(df.blocked.gt(0).equals(df.unfilled_abs.gt(0)), f"{name} 受阻笔数与未成交名义不符")
    report[name + "_rows"] = len(df)
    report[name + "_max_pb_error"] = pb["max_pb_error"]
    report[name + "_benchmark_max_error"] = err
    report[name + "_native_max_error"] = float(df.max_abs.max())
    return df


def diagnostics(name, df, forms, reference, report):
    """用独立账户的 V0 和 RF 复算选参及预验证摘要。删年按形成年。"""
    # 按名称排序使同分时较小 K 在前，预验证的并列也遵循原表列序。
    specs = sorted(df.index.unique("spec"))
    months = (forms + 1).astype(str)
    r = df.v0.unstack("spec").loc[months, specs].to_numpy(float).T
    excess = r - df.rf.unstack("spec").loc[months, specs].to_numpy(float).T
    score = a.sharpe(excess)
    base = specs.index(reference)
    stats = pd.DataFrame(dict(spec=specs, sharpe=score, delta=score-score[base], cagr=a.cagr(r)))
    # 独立账户的两个区块长度顺序使用同一随机流，主组合另用审计模块的种子。
    rng = np.random.default_rng(20261215)
    n = len(forms)
    for block in (6, 12):
        groups, offset = np.divmod(np.arange(n), block)
        starts = rng.integers(n, size=(5000, (n + block - 1) // block))
        idx = (starts[:, groups] + offset) % n
        draws = np.stack([a.sharpe(x[idx]) for x in excess])
        lo, hi = np.percentile(draws - draws[base], [2.5, 97.5], axis=1)
        stats[f"lo{block}"], stats[f"hi{block}"] = lo, hi
        stats[f"wins{block}"] = np.bincount(draws.argmax(axis=0), minlength=len(specs)) / len(idx)
    for year in forms.year.unique():
        stats[f"omit{year}"] = a.sharpe(excess[:, forms.year != year])
    a.reconcile(name, stats, ["spec"], report)
    return specs[int(score.argmax())]


def single_accounts(calendar_data, pnl, outputs, report):
    valid = tuple(s for s in GRID if s not in report["failed"])
    validation = single("validation", valid, VALIDATION, calendar_data, report)
    winner = diagnostics("grid", validation, VALIDATION, "k09", report)
    selected = json.loads((OUT / "selection.json").read_bytes())
    need(selected["validation_sha256"] == outputs["validation.csv"] and
         selected["grid_sha256"] == outputs["grid.csv"], "选参表签名不符")
    need(selected["last_settlement"] == "2010-01-04" and
         pd.Timestamp(validation.settled.max()) == pd.Timestamp("2010-01-04"), "选参结算边界不符")
    need(selected["winner"] == winner, f"按验证 V0 超额夏普应选 {winner}")
    report.update(winner=winner, validation_months=len(VALIDATION), validation_specs=len(valid))
    fits = a.read(OUT/"fits.csv").set_index("spec").loc[list(valid)]
    extended = ["long_"+s for s in valid if not fits.at[s,"converged"]]
    long_fits = a.align(a.read(OUT/"tolerance_fits.csv"),pd.Index(extended,name="spec"),"tolerance")
    need(long_fits.converged.all() and long_fits.last_update.le(1e-5).all()
         and long_fits.n.eq(183127).all(),"sensitivity convergence")
    longer = single("tolerance",extended,VALIDATION,calendar_data,report)
    def score(frame,s):
        return float(a.sharpe((frame.loc[s,"v0"]-frame.loc[s,"rf"]).to_numpy()))
    scores = {s:score(longer,"long_"+s) if "long_"+s in extended else score(validation,s) for s in valid}
    report.update(converged_winner=max(scores,key=scores.get),converged_scores=scores)

    pre = single("pre", SPECS, PRE, calendar_data, report)
    need(pd.Timestamp(pre.settled.max()) == pd.Timestamp("2014-12-01"), "预验证结算边界不符")
    diagnostics("pre_summary", pre, PRE, "financial", report)
    full = single("standalone", SPECS, a.FORM, calendar_data, report)
    need(set(full) == set(pre) == set(validation) and pre.equals(full.loc[pre.index, pre.columns]),
         "预验证前 58 个月与完整单腿账户不一致")
    # 月账的 ls_net 已含单边 10bp，预算输入不再加现金利息或扣借券费。
    history = full.ls_net.unstack("spec").loc[(a.FORM + 1).astype(str), list(SPECS)]
    report["standalone_leg_max_error"] = compare(
        "190 月独立腿损益", history, pnl[["ipca", *NEW]], a.EPS)
    if winner == "k09":
        fields = full.columns.drop(["date", "formation_date", "settled"])
        compare("K9 同模型单腿", full.loc["selected"][fields], full.loc["financial"][fields], a.EPS)


def paired(paths, edges, report):
    keys = ["leg", "mode", "portfolio", "period", "spec", "ref"]
    rows, deleted = [], []
    for period, window in a.PERIODS.items():
        years = a.MONTHS[window].year.to_numpy()
        samples = {b: a.draw_months(len(years), b) for b in a.BLOCKS}
        for mode, pf in product(a.BPS, a.PORTS):
            r = {s: paths[s, mode][pf].to_numpy()[window] for s in SPECS}
            rf = paths[BASE, mode].rf.to_numpy()[window]
            point = erc.contrasts(r, rf, slice(None))
            loo = {y: erc.contrasts(r, rf, years != y) for y in np.unique(years)}
            draws = {b: erc.contrasts(r, rf, idx) for b, idx in samples.items()}
            for edge in edges:
                ds, dc = point[edge]
                info = dict(leg="study", mode=mode, portfolio=pf, period=period,
                            spec=edge[0], ref=edge[1])
                for year, scores in loo.items():
                    sy, cy = scores[edge]
                    deleted.append(dict(**info, year=year, ds=sy, dc=cy))
                positive = sum(scores[edge][0] > a.EPS for scores in loo.values())
                for block, scores in draws.items():
                    bs, bc = scores[edge]
                    (sl, cl), (su, cu) = np.percentile(scores[edge], [2.5, 97.5], axis=1)
                    tails = np.count_nonzero(abs(bs - ds) >= abs(ds) - a.EPS)
                    p = 1. if abs(ds) < a.EPS else (1 + tails) / (a.DRAWS + 1)
                    ws, wc = bs > a.EPS, bc > a.EPS
                    rows.append(dict(**info, block=block, ds=ds, dc=dc, ds_lo=sl, ds_hi=su,
                                     dc_lo=cl, dc_hi=cu, sh_win=ws.mean(), cagr_win=wc.mean(),
                                     both_win=(ws & wc).mean(), loo_count=len(loo),
                                     loo_positive=positive, p=p, holm=np.nan))

    # 即便两条路径完全一致也保留该检验，p=1，检验族大小不变。
    family = [x for x in rows if (x["mode"], x["portfolio"], x["period"], x["block"])
              == ("fixed", "v10", "full", 12)]
    need(len(family) == len(edges), "Holm 主比较数不符")
    adjusted = 0.
    for rank, row in enumerate(sorted(family, key=lambda x: x["p"])):
        adjusted = min(1., max(adjusted, (len(family) - rank) * row["p"]))
        row["holm"] = adjusted
    report["holm_count"] = len(family)
    a.reconcile("pairs", rows, [*keys, "block"], report)
    a.reconcile("leave_year", deleted, [*keys, "year"], report)


def main():
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 复核失败不能沿用上一轮 PASS。
    signature, manifest = fingerprint()
    edges = contrasts(manifest["contrasts"])
    report = dict(manifest_hash=signature, outputs_checked=len(manifest["outputs"]))
    dates = calendar(report)
    closes, opens, rates = dates
    model_records(closes, opens, report)
    pnl, weights = budgets(closes, report)
    with (patch.object(v, "OUT", OUT), patch.object(a, "OUT", OUT),
          patch.object(a, "BOOKS", dict.fromkeys(SPECS, a.BASE)), patch.object(erc, "PAIRS", edges)):
        single_accounts(dates, pnl, manifest["outputs"], report)
        paths = accounts(closes, rates, weights, report)
        if report["winner"] == "k09":
            for mode in a.BPS:
                fields = paths["financial", mode].columns.drop("formation_date")
                compare(f"K9 同模型组合 {mode}", paths["selected", mode][fields],
                        paths["financial", mode][fields], a.EPS)
        a.summaries(paths, report)
        paired(paths, edges, report)
        # 旧归因器只从 base 取市场和 RF，收益列由 BOOKS 决定。
        a.attribution({**paths, ("base", "fixed"): paths[BASE, "fixed"]}, report)
    for name in ("summary", "pairs", "leave_year", "attribution", "grid", "pre_summary"):
        report[name + "_max_error"] = max(report.pop(name + "_max_errors").values())
    need(fingerprint()[0] == signature, "复核期间输出或来源版本发生变化")
    result = json.dumps(dict(status="PASS", **report), indent=2, allow_nan=False)
    target.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
