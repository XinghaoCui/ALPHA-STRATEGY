"""从 R1 早期聚合表和 FF 日基准独立复核 K6。只读，不调用拟合或回放。

月表能核对训练支持、秩与迭代记录的内部一致性，以及 PB 资金和库存守恒。
没有逐券训练矩阵、风险掩码或订单，不能据此重估系数、秩和逐券覆盖。
"""
from pathlib import Path

import numpy as np
import pandas as pd

from results.current_audit_20261216 import verify as audit
from results.k6_adoption_20261215 import verify as k6


a, need, document = audit.a, audit.need, audit.prior.document
GRID = k6.GRID
PAIR = ("k06", "k09")
TRAIN = pd.period_range("2001-07", "2006-11", freq="M")
VALID = pd.period_range("2007-01", "2009-11", freq="M")
PRE = pd.period_range("2010-01", "2014-10", freq="M")
FEATURES = "size mom rev bm gp ag accr lev ep roe roa cfo_at ato pm capx_at issuance accr_bs rd_at".split()
FILES = ("raw_coverage.csv", "events.csv", "financial.json", "training.csv",
         "coefficients.csv", "fits.csv", "coverage.csv", "validation.csv", "pre.csv",
         "gate.json", "early_intervals.csv")


def _evidence(out):
    # 本地 prepare 有 freeze，发布目录只复制聚合表，另有 manifest。
    # 只对固定文件名验摘要，不沿清单读取证券数据。
    # 若主门槛未过，prepare 会在写出 coverage.csv 之前终止，先核实其余证据。
    hashes = {name: a.digest(out / name) for name in FILES
              if name != "coverage.csv" or (out / name).is_file()}
    for name in ("freeze.json", "manifest.json"):
        if (out / name).is_file():
            need(hashes.items() <= document(out / name)["outputs"].items(), f"{name} 早期文件摘要")

    reference = audit.prior.ARCHIVE / "financial.json"
    need(a.digest(reference) == "7c95d0b56eb5ddf9fba8f994869a271821c6669a4f68e14c69ae08e0f64e365a",
         "财报修订依据已改变")
    expected = document(reference)
    for key in ("original_target_n", "original_target_max_error", "train_z_rows", "post_z_rows"):
        del expected[key]  # 旧实验追加的对照统计不属于 corrected 的输出
    need(document(out / "financial.json") == expected and expected["s2_reproduction_verified"] is False,
         "财报修订记录或 S2 范围不符")
    return hashes


def _calendar():
    path = audit.prior.erc.FF
    need(a.digest(path) == "88f99bb0be283670e584445d715485ff9a9006132b0b90e9c9ac5da60b7024a7",
         "FF 日基准版本不符")
    ff = pd.read_parquet(path, columns=["date", "rf", "mkt", "mktrf"])
    ff.index = pd.DatetimeIndex(ff.pop("date"))
    ff = ff.sort_index().loc["2000":"2025"].astype(float)
    days = ff.index
    need(len(days) == 6539 and days.is_unique and days.equals(days.normalize())
         and np.isfinite(ff.values).all() and (ff.values > -1).all(), "FF 日历或收益异常")
    a.compare("日市场收益", ff.mkt, ff.mktrf + ff.rf)
    month = days.to_period("M")
    sessions = days.to_series().groupby(month)
    clock = pd.DataFrame(dict(first=sessions.min(), last=sessions.max(), days=sessions.size()))
    need(clock.index.equals(pd.period_range("2000-01", "2025-12", freq="M")), "FF 缺月")
    rates = np.expm1(np.log1p(ff[["rf", "mkt"]]).groupby(month).sum())
    for forms, last, next_form in ((TRAIN, "2007-01-03", VALID[0]),
                                   (VALID, "2010-01-04", PRE[0]),
                                   (PRE, "2014-12-01", pd.Period("2015-01", freq="M"))):
        need(clock.at[forms[-1] + 2, "first"] == pd.Timestamp(last) < clock.at[next_form, "last"],
             f"{forms[-1]} 末笔结算越界")
    return days, clock, rates


def _counts(df, fields, limit, label):
    for col in fields.split():
        need(pd.api.types.is_integer_dtype(df[col]) and df[col].between(0, limit).all(),
             f"{label} {col} 计数异常")


def _coverage(out, days, clock):
    raw = a.read(out / "raw_coverage.csv")
    need(raw.month.tolist() == clock.index.astype(str).tolist(), "CIZ 月分区错位")
    _counts(raw, "ordinary embedded unknown priced", 10663 * 31, "CIZ")
    sessions = clock.days.to_numpy()
    need(raw.unknown.eq(0).all() and (raw.ordinary + raw.embedded <= 10663 * sessions).all()
         and (raw.priced >= sessions).all() and (raw.priced <= raw.ordinary).all()
         and (raw.priced > .9 * raw.ordinary).all(), "CIZ 标志或普通收益覆盖")

    events = a.read(out / "events.csv")
    need(events.date.tolist() == days.strftime("%Y-%m-%d").tolist(), "事件日历不符")
    _counts(events, "old current both unpriced", 10663, "退市事件")
    need(events.old.sum() == 6984 and events.current.sum() > 0
         and (events.both <= events.old).all() and (events.both <= events.current).all()
         and (events.unpriced <= events.current).all(), "退出事件交集或未定价数")

    coverage = a.read(out / "coverage.csv")
    dates = clock.loc[a.FORM, "last"].dt.strftime("%Y-%m-%d")
    weight = coverage.fallback
    need(coverage.date.tolist() == dates.tolist() and len(weight) == 190
         and pd.api.types.is_numeric_dtype(weight) and not pd.api.types.is_bool_dtype(weight)
         and weight.between(0., 1. + a.TOL).all(), "K6 特异方差回填权重或形成日")
    return dict(months=len(raw), min_priced=float((raw.priced / raw.ordinary).min()),
                embedded=int(raw.embedded.sum()), days=len(events),
                events={c: int(events[c].sum()) for c in ("old", "current", "both", "unpriced")},
                fallback_months=len(weight), fallback_mean=float(weight.mean()),
                fallback_max=float(weight.max()), fallback_last=float(weight.iloc[-1]))


def _training(out, clock):
    train = a.read(out / "training.csv")
    need(train.date.tolist() == clock.loc[TRAIN, "last"].dt.strftime("%Y-%m-%d").tolist()
         and train.settled.tolist() == clock.loc[TRAIN + 2, "first"].dt.strftime("%Y-%m-%d").tolist(),
         "训练截面或标签结算日不符")
    _counts(train, "universe no_entry no_returns n rank feature_rank unpriced_exit", 3000, "训练")
    need((train.n + train.no_entry + train.no_returns == train.universe).all()
         and (train.unpriced_exit <= train.n).all(), "训练样本分解不符")
    # 2001-07 五列为常数。含截距的 OLS 单独剔除此月，IPCA 仍可识别 K1–13。
    rank = train["rank"]
    need(train.feature_rank.tolist() == [13] + [18] * (len(TRAIN) - 1)
         and rank.eq(train.feature_rank + 1).all() and rank.le(train.n).all(), "逐月特征或设计秩")
    use = rank.eq(19) & train.n.ge(50)
    need(pd.api.types.is_bool_dtype(train.ols) and train.ols.equals(use) and use.sum() == 64,
         "OLS 满秩月筛选不符")
    beta = a.read(out / "coefficients.csv")
    need(len(beta) == 1 and set(beta) == set(FEATURES) and not beta.select_dtypes("bool").size
         and np.isfinite(beta.to_numpy(float)).all() and beta.to_numpy(float).any(), "冻结 OLS 系数")
    totals = {c: int(train[c].sum()) for c in ("universe", "no_entry", "no_returns", "n", "unpriced_exit")}
    return train, dict(**totals, ipca_months=len(train), ols_months=int(use.sum()),
                       ols_excluded=train.date[~use].tolist(), min_rank=int(rank.min()),
                       min_feature_rank=int(train.feature_rank.min()), last_settlement=train.settled.iloc[-1])


def _fits(out, train):
    fits = a.read(out / "fits.csv").set_index("spec", verify_integrity=True)
    _counts(fits, "k n months securities iterations", int(train.n.sum()), "IPCA")
    need(set(GRID) <= set(fits.index) and fits.n.eq(train.n.sum()).all()
         and fits.months.eq(len(train)).all() and fits.securities.nunique() == 1
         and fits.securities.between(train.n.max(), 10663).all(), "IPCA 训练支持或基础网格")
    need(np.isfinite(fits[["median", "condition", "last_update"]].to_numpy(float)).all()
         and fits["median"].gt(0).all() and fits.condition.between(1., 1e10).all()
         and pd.api.types.is_bool_dtype(fits.ridge) and not fits.ridge.any(), "特异方差或协方差状态")
    converged = fits.last_update.le(1e-5)
    need(fits.last_update.ge(0).all() and pd.api.types.is_bool_dtype(fits.converged)
         and fits.converged.equals(converged) and converged.at["k06"], "收敛标记或 K6 未收敛")
    # 由本轮迭代残差确定重跑集合。原模型的 max_iter=100 对应最多 101 次 ALS 更新。
    extended = {tag: "long_" + tag for tag in GRID if not converged.at[tag]}
    need(set(fits.index) == set(GRID).union(extended.values()), "延长迭代集合不符")
    for k, tag in enumerate(GRID, 1):
        row = fits.loc[tag]
        need(row.k == k <= train.feature_rank.min() and 2 <= row.iterations <= 101
             and (converged.at[tag] or row.iterations == 101), f"{tag} 维数或迭代次数")
        if tag in extended:
            extra = fits.loc[extended[tag]]
            need(extra.k == k and 101 < extra.iterations <= 1001 and converged.at[extended[tag]],
                 f"{tag} 延长迭代未正确完成")
    return extended, dict(rows=len(fits), securities=int(fits.securities.iloc[0]),
                          extended=list(extended), k6_converged=bool(converged.at["k06"]),
                          k6_iterations=int(fits.at["k06", "iterations"]),
                          k6_last_update=float(fits.at["k06", "last_update"]))


def _accounts(out, name, forms, specs, clock, rates):
    """两个样本各从零仓位开始。每个规格单独核对上期库存与首日应计。"""
    rows = k6.ledger({name: (out / name).read_bytes()}, name)
    by_key = k6.index_by(rows, "spec", "month")
    months = (forms + 1).astype(str).tolist()
    need(set(by_key) == {(s, m) for s in specs for m in months}, f"{name} 规格或实现月不完整")
    excess = {}
    pb_error = bridge_error = 0.
    for spec in specs:
        path = [by_key[spec, m] for m in months]
        for t, row in zip(forms, path, strict=True):
            label = f"{name} {spec} {t}"
            date = clock.at[t, "last"].date().isoformat()
            settled = clock.at[t + 2, "first"].date().isoformat()
            k6.compare(row, dict(date=date, formation_date=date, settled=settled,
                                 rf=rates.at[t + 1, "rf"], mkt=rates.at[t + 1, "mkt"],
                                 core_weight=0, weight_ibes=0, weight_wq40Q=0, weight_neissQ=0,
                                 weight_ipca=1, futures_notional=0), label)
            # 从实持名义、借券分档和净交易损益重算所有 PB 分项及两种资本收益。
            v0, v10 = k6.account(row, 10)
            pb_error = max(pb_error, abs(v0 - row["v0"]), abs(v10 - row["v10"]))
            need(row["ls_net"] > -1 and min(row[c] for c in
                 ("held", "previous", "end", "outgoing", "unfilled_abs")) >= 0, f"{label} 库存或净值")
            # 目标毛名义为 1。成交与受阻的差额分属不同证券，合计为目标对旧仓的 L1 距离。
            held, old, missed = row["held"], row["previous"], row["unfilled_abs"]
            volume = 2 * row["turnover"]
            need(volume <= held + old + a.TOL and abs(held - 1) <= missed + a.TOL
                 and abs(1 - old) - a.TOL <= volume + missed <= 1 + old + a.TOL,
                 f"{label} 成交或未成交名义不符")
        # full=True 用 1+V0 同时归一结转库存和首日损益，首月两项均从零起算。
        bridge_error = max(bridge_error, audit.reconcile(pd.DataFrame(path), full=True))
        excess[spec] = [r["v0"] - r["rf"] for r in path]
    return pd.DataFrame(excess, index=months), dict(
        rows=len(rows), months=len(forms), last_settlement=path[-1]["settled"],
        max_pb_return_error=pb_error, max_bridge_error=bridge_error)


def _pre_intervals(x, point):
    # R1 早期仅保留 K6 与原迭代 K9，落盘时对照名为 ref，没有网格排名或同时带。
    for block in (3, 6, 12):
        samples = k6.resample(x, block)
        delta = samples[:, 0] - samples[:, 1]
        lo, hi = np.quantile(delta, [.025, .975])
        yield dict(sample="pre", block=str(block), new="k06", old="ref",
                   delta=point[0] - point[1], lo=lo, hi=hi, positive=np.mean(delta > 0),
                   win="", top3="", sim_lo="", sim_hi="", p_family="")


def _decision(out, validation, pre, extended, fits):
    gate = document(out / "gate.json")
    raw = validation.loc[:, list(GRID)]
    converged = raw.copy()
    for tag, longer in extended.items():
        converged[tag] = validation[longer]
    samples = {"grid": raw, "converged": converged, "direction": pre}
    need(gate["sharpe"].keys() == samples.keys() and k6.DRAWS == 20_000, "样本或重抽次数")
    scores, winners, wins, intervals = {}, {}, {}, []
    for name, table in samples.items():
        names = tuple(table.columns)
        x = table.to_numpy(float)
        point = k6.sharpe(x)
        scores[name] = dict(zip(names, point.tolist(), strict=True))
        saved = gate["sharpe"][name]
        need(saved.keys() == scores[name].keys(), f"{name} 夏普规格不符")
        k6.compare(saved, scores[name], name)
        if name == "direction":
            intervals.extend(_pre_intervals(x, point))
            continue
        # 列按 K 升序排列，夏普并列时取较小 K。删窗只删除实现月，保留原路径。
        winners[name] = names[int(point.argmax())]
        deleted = list(k6.omit_windows(name, names, table.index, x))
        need(len(deleted) == 30, f"{name} 删窗数量")
        wins[name] = sum(int(r["delta"] > 0) for r in deleted)
        intervals.extend(k6.intervals(name, names, x, point))

    need(gate["omit_wins"] == wins, "连续六个月删窗胜数不符")
    direction = scores["direction"]["k06"] - scores["direction"]["k09"]
    checks = dict(k6_converged=fits["k6_converged"], direction=direction > 0)
    for name in ("grid", "converged"):
        checks[name + "_winner"] = winners[name] == "k06"
        checks[name + "_omit"] = wins[name] > 15
    eligible = all(checks.values())
    need(gate["eligible"] is eligible, "落盘 K6 决定与复算不符")

    filename = "early_intervals.csv"
    k6.compare_table({filename: (out / filename).read_bytes()}, filename, intervals,
                     keys=("sample", "block", "new", "old"))
    fields = ("delta", "lo", "hi", "positive", "win", "top3", "sim_lo", "sim_hi", "p_family")
    main = {r["sample"]: {k: float(r[k]) for k in fields if r[k] != ""}
            for r in intervals if r["block"] == "12" and r["new"] == "k06" and r["old"] in ("k09", "ref")}
    failed = [key for key, ok in checks.items() if not ok]
    need(eligible, f"K6 未通过 {failed}，两网格首位 {winners}，删窗胜数 {wins}，58 月差 {direction}")
    return dict(eligible=eligible, checks=checks, sharpe=scores, winners=winners, omit_wins=wins,
                direction_delta=direction, interval_rows=len(intervals), draws=k6.DRAWS,
                k6_vs_k9_block12=main)


def check(out: Path) -> dict:
    """核对 prepare 落盘的早期证据。失败抛出异常，成功返回可序列化的复算结果。"""
    hashes = _evidence(out)
    days, clock, rates = _calendar()
    train, training = _training(out, clock)
    extended, fits = _fits(out, train)
    validation, valid_report = _accounts(out, "validation.csv", VALID, (*GRID, *extended.values()),
                                         clock, rates)
    pre, pre_report = _accounts(out, "pre.csv", PRE, PAIR, clock, rates)
    result = _decision(out, validation, pre, extended, fits)
    need("coverage.csv" in hashes, "K6 已过门槛但缺少覆盖表")
    coverage = _coverage(out, days, clock)
    need(hashes == {name: a.digest(out / name) for name in FILES}, "复核期间早期文件已改变")
    return dict(training=training, fits=fits, coverage=coverage,
                validation=valid_report, pre=pre_report, **result)
