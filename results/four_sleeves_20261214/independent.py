"""只读同级 out 中的清单、训练锁、月账、配对、归因等衍生表，写 independent.json。

从月度名义、借券分档和已扣交易费的 ls_net 重建 PB。形成日、rf、mkt
核对到各路径共同的实现月。月表不足以重做逐股交易或外部行情。
不导入研究代码。直接按抽到的月份取值，独立于生产端的加权矩算法。
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "out"
SEED, DRAWS, BLOCKS = 20261214, 5000, (6, 12, 18)
EPS = 1e-12
MODES = {"solo", "fixed", "stress", "adaptive", "clean"}
SOLO_REF = {"core": "mih", "ibes": "base", "wq40Q": "pit", "neissQ": "base"}
COMBO_REF = {**SOLO_REF, "wq40Q": "legacy", "joint": "all15"}
MONTHS = pd.period_range("2005-01", "2025-11", freq="M").astype(str)
FULL = pd.period_range("2015-02", "2025-11", freq="M").astype(str)
WINDOWS = {"full": FULL, "early": FULL[:60], "late": FULL[60:]}
# 2015-01 只在独立腿月账中核算，不能并入两个相邻的统计窗口。
HISTORY = {"train": MONTHS[:60], "validation": MONTHS[60:120]}
PATH = ["leg", "mode", "spec"]
MONTH_KEY = [*PATH, "month"]
SUMMARY_KEY = [*PATH, "portfolio", "period"]
PAIR_KEY = [*PATH, "ref", "portfolio", "period", "block"]
NOTIONAL = ["long_notional", "short_notional", "futures_notional"]
MIX = ["mix_large", "mix_mid", "mix_small"]
CREDITS = ["cash_interest", "proceeds_interest", "short_margin_interest",
           "futures_margin_interest"]
DEBITS = ["financing_cost", "violation_spread_cost", "borrow_fee",
          "unborrowable_cost", "futures_basis_roll_cost"]
FLOWS = ["turnover", "trade_cost", "ls_net", *NOTIONAL, *CREDITS, *DEBITS]
BALANCES = ["gross_exposure", "net_exposure", "borrowing", "free_cash",
            "margin_required", "margin_actual", "resid_margin_req",
            "resid_identity", "resid_equity", "resid_cash"]
NUMERIC = ["v0", "v10", "rf", "mkt", "core_weight", "margin_violation",
           *FLOWS, *MIX, *BALANCES]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_table(name, keys):
    """保留原始字符串键和空单元格，禁止自动改名、吞列和重复记录。"""
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = next(rows, [])
        require(header and len(set(header)) == len(header) and
                all(c and c.strip() == c for c in header), f"{name} 列名为空、重复或带空格")
        require(set(keys) <= set(header), f"{name} 缺键列 {set(keys) - set(header)}")

        def records():
            for row in rows:
                require(len(row) == len(header), f"{name} 第 {rows.line_num} 行列数错误")
                yield row

        table = pd.DataFrame.from_records(records(), columns=header)
    require(len(table) > 0, f"{name} 空表")
    for key in keys:
        col = table[key]
        require((col.ne("") & col.eq(col.str.strip())).all(), f"{name} {key} 空键或带空格")
    if "block" in keys:
        blocks = table["block"].astype(float)
        require(blocks.isin(BLOCKS).all(), "pairs 非法区块长度")
        table["block"] = blocks.astype(int)
    duplicate = table.duplicated(keys)
    if duplicate.any():
        raise ValueError(f"{name} 重复键 {table.loc[duplicate, keys].iloc[0].to_dict()}")
    return table.set_index(keys).sort_index()


def compare(errors, field, saved, expected, tol=1e-10):
    """按已对齐的键检查绝对误差。只允许显式的标量对照。"""
    actual = saved.to_numpy(dtype=float)
    target = np.asarray(expected, dtype=float)
    require(actual.size and target.shape in ((), actual.shape), f"{field} 空比较或尺寸不一致")
    delta = np.abs(actual - target)
    if not np.isfinite(delta).all() or delta.max() > tol:
        i = int(np.argmax(delta))
        value = target[i] if target.ndim else target.item()
        raise ValueError(f"{field} {saved.index[i]} 落盘 {actual[i]}，复算 {value}")
    errors[field] = max(errors.get(field, 0.), float(delta.max()))


def same_keys(name, actual, expected):
    missing = expected.difference(actual, sort=False)
    extra = actual.difference(expected, sort=False)
    require(not len(missing) and not len(extra),
            f"{name} 缺少 {list(missing[:3])}，多出 {list(extra[:3])}")


def registered_paths():
    """本轮固定的信号和实验清单，防止三张表同时漏掉整条路径。"""
    variants = {
        "core": "mih mi mh ih m i h rank freq3 tail5 tail20",
        "ibes": ("base m1 m3 m9 m12 skip old near_pair old_pair accel cover5 full6 "
                 "front back disp agree continuous freq3 tail10 tail25"),
        "neissQ": ("base n63 n126 n504 skip old accel persistent smooth skip63 "
                   "common63 common126 common252 common504 exact252 freq1 tail5 tail20"),
        "wq40Q": ("legacy pit original raw weighted pit5 pit21 pit42 formation hrank vrank "
                  "hrank_w vrank_w pit_full original_full level relative pit_flip original_flip "
                  "original5 original21 original42 price volume lag1 pit_monthly original_monthly "
                  "raw_monthly weighted_monthly tail5 tail20"),
    }
    common = "industry size sqrt buffer delay freq6 shift1 shift2 only_long only_short".split()
    overlay = "hedge vol8_1 vol8_15 vol12_1 vol12_15 both".split()
    solo = {(leg, s) for leg, specs in variants.items()
            for s in specs.split() + common + ([] if leg == "core" else overlay)}
    combo = solo | {(leg, s) for leg in SOLO_REF for s in ("half", "cash")}
    combo |= {("joint", f"all{i}") for i in range(16)}
    combo |= {("joint", s) for s in ("locked", "three", "dual")}
    return pd.MultiIndex.from_tuples(sorted(
        (leg, mode, spec) for mode in MODES for leg, spec in (solo if mode == "solo" else combo)
    ), names=PATH)


def read_monthly(report):
    table = read_table("monthly", MONTH_KEY)
    missing = set([*NUMERIC, "formation_date"]) - set(table)
    require(not missing, f"monthly 缺列 {sorted(missing)}")
    table["margin_violation"] = table["margin_violation"].replace({"False": "0", "True": "1"})
    for col in NUMERIC:
        table[col] = table[col].astype(float)
        bad = ~np.isfinite(table[col].to_numpy())
        if bad.any():
            raise ValueError(f"monthly {col} 非有限值 {table.index[bad][0]}")

    paths = registered_paths()
    same_keys("各模式路径", table.index.droplevel("month").unique(), paths)
    expected = pd.MultiIndex.from_tuples(
        [(*path, m) for path in paths for m in (MONTHS if path[1] == "solo" else FULL)],
        names=MONTH_KEY)
    same_keys("monthly", table.index, expected)
    dates = pd.to_datetime(table["formation_date"], errors="raise")
    months = table.index.get_level_values("month")
    require(dates.notna().all() and np.array_equal((dates.dt.to_period("M") + 1).astype(str), months),
            "形成月与实现月没有相隔一个月")
    calendar = table[["rf", "mkt"]].assign(formation_date=dates, month=months).drop_duplicates()
    require(len(calendar) == len(MONTHS), "同一实现月的形成日、rf 或 mkt 不一致")
    require((table[["rf", "mkt", "v0", "v10", "ls_net"]] > -1).all().all(), "月度净值非正")
    require(table["core_weight"].between(0, 1 + 1e-10).all(), "core_weight 越界")
    report.update(monthly_rows=len(table), paths=len(paths), benchmark_months=len(calendar),
                  paths_by_mode={k: int(v) for k, v in paths.get_level_values("mode").value_counts().items()})
    extra_audit(table,report)
    return table[NUMERIC]


def audit_pb(t, report):
    errors = report["pb_max_errors"] = {}
    mode = t.index.get_level_values("mode")
    long, short, future = (t[k] for k in NOTIONAL)
    rf = t["rf"]
    require((t[[*NOTIONAL, *MIX, "turnover", "trade_cost", "borrow_fee"]] >= 0).all().all(),
            "名义、换手、费用或借券比例为负")
    compare(errors, "mix_sum", t[MIX].sum(axis=1), 1., EPS)
    no_short = short.eq(0)
    if no_short.any():
        compare(errors, "no_short_mix_large", t.loc[no_short, "mix_large"], 1., EPS)
    first = ~t.index.droplevel("month").duplicated()
    compare(errors, "initial_volume", 2 * t.loc[first, "turnover"],
            (long + short + future)[first], 1e-11)

    # PB 股票保证金 15%，期货 10%。先按权益缺口拆分自由现金与贷款。
    collateral = .15 * short + .10 * future
    available = 1 - long - collateral
    cash, loan = available.clip(lower=0), (-available).clip(lower=0)
    required = .15 * long + collateral
    require((required <= 1 + EPS).all() and t["margin_violation"].eq(0).all(), "保证金违规")
    rate = .005 * t["mix_large"] + .015 * t["mix_mid"] + .035 * t["mix_small"]
    expected = dict(
        gross_exposure=long + short, net_exposure=long - short,
        borrowing=loan, free_cash=cash, margin_required=required, margin_actual=1 - cash,
        resid_margin_req=1 - cash - required, resid_identity=0., resid_cash=0., resid_equity=0.,
        cash_interest=rf * cash, proceeds_interest=rf * short,
        short_margin_interest=rf * .15 * short, futures_margin_interest=rf * .10 * future,
        financing_cost=loan * (rf + .005 / 12), violation_spread_cost=0.,
        borrow_fee=.98 * short * rate / 12, unborrowable_cost=.02 * short * .02 / 12,
        futures_basis_roll_cost=future * .002 / 12,
        trade_cost=2 * t["turnover"] * np.where(mode == "stress", .002, .001),
    )
    # 交易费已经在 ls_net 内。所有抵押均计息，扣除借款后的 rf 基数为 1-L+S。
    net = (t["ls_net"] + rf * (1 - long + short) - loan * .005 / 12
           - expected["borrow_fee"] - expected["unborrowable_cost"]
           - expected["futures_basis_roll_cost"])
    expected["v0"] = net
    expected["v10"] = np.where(mode == "solo", net, .9 * net + .1 * t["mkt"])
    for col, values in expected.items():
        compare(errors, col, t[col], values, 1e-11)
    components = t["ls_net"] + t[CREDITS].sum(axis=1) - t[DEBITS].sum(axis=1)
    compare(errors, "net_components", t["v0"], components, EPS)
    compare(errors, "blend", t["v10"], np.where(mode == "solo", t["v0"],
                                                .9 * t["v0"] + .1 * t["mkt"]), EPS)
    report["margin_violations"] = 0


def audit_controls(t, report):
    """原组合应由各腿的基准独立复现。压力费用会改变库存漂移，故不强求换手相同。"""
    errors = report["control_max_errors"] = {}
    solo = t.xs("solo", level="mode")
    compare(errors, "solo_core_weight", solo["core_weight"],
            .5 * (solo.index.get_level_values("leg") == "core"), EPS)
    for mode in sorted(MODES - {"solo"}):
        baseline = t.loc[("joint", mode, "all15")]
        controls = [(leg, COMBO_REF[leg]) for leg in SOLO_REF]
        if mode == "clean":
            controls.append(("wq40Q", "pit"))
        for leg, ref in controls:
            original = t.loc[(leg, mode, ref)]
            differences = {}
            for col in NUMERIC:
                compare(differences, f"{mode}/{leg}/{ref}/{col}", original[col], baseline[col])
            errors[f"{mode}/{leg}/{ref}"] = max(differences.values())
    fixed, stress = (t.xs(mode, level="mode") for mode in ("fixed", "stress"))
    require(fixed.index.equals(stress.index), "压力路径错位")
    for col in [*NOTIONAL, *MIX, "core_weight"]:
        compare(errors, f"stress/{col}", stress[col], fixed[col], 1e-11)


def sharpe(excess):
    sd = excess.std(axis=-1, ddof=1)
    require(np.all(np.ptp(excess, axis=-1) > 0) and np.all(sd > 0), "超额收益退化，夏普未定义")
    return np.sqrt(12.) * excess.mean(axis=-1) / sd


def cagr(returns):
    return np.expm1(12 * np.log1p(returns).mean(axis=-1))


def rolling(excess):
    return sharpe(np.lib.stride_tricks.sliding_window_view(excess, 36))


def summarize(frame, portfolio, reference_roll):
    """每条路径在本段从净值 1 起算，连续跑输和滚动窗口都在段首重置。"""
    r, rf, market = (frame[c].to_numpy() for c in (portfolio.lower(), "rf", "mkt"))
    excess, active = r - rf, r - market
    x = market - rf
    require(np.ptp(x) > 0, "市场超额收益恒定，beta 未定义")
    cov = np.cov(x, excess, ddof=1)
    wealth = np.r_[1., np.cumprod(1 + r)]
    te = np.sqrt(12.) * active.std(ddof=1)
    # 在不跑输的月份及两端加分隔点，最长间隔减一即为最长连续跑输月数。
    stops = np.r_[-1, np.flatnonzero(active >= 0), len(r)]
    scale = .9 if portfolio == "V10" else 1.
    growth = cagr(r)
    weight = frame["core_weight"].mean()
    return dict(
        n=len(r), sharpe=sharpe(excess), cagr=growth, vol=np.sqrt(12.) * r.std(ddof=1),
        mdd=(wealth / np.maximum.accumulate(wealth) - 1).min(),
        cvar05=r[r <= np.quantile(r, .05)].mean(), excess_ann=12 * excess.mean(),
        geo_rf=growth - cagr(rf), geo_market=growth - cagr(market), beta=cov[0, 1] / cov[0, 0],
        **{key: scale * frame[key].mean() for key in FLOWS},
        market_weight=1 - scale, market_contribution=(1 - scale) * market.mean(),
        margin_violations=frame["margin_violation"].sum(),
        core_weight=scale * weight, pb_core_weight=weight,
        roll36_sharpe_win=(rolling(excess) > reference_roll).mean(),
        ir=12 * active.mean() / te if te > 0 else np.nan,
        te=te, longest_under=np.diff(stops).max() - 1,
    )


@lru_cache(maxsize=6)
def draw_months(n, block):
    """每种样本长度、块长都从同一随机种子开始。末块只取所需前缀。"""
    generator = np.random.default_rng(SEED)
    starts = generator.integers(n, size=(DRAWS, (n + block - 1) // block))
    number, offset = np.divmod(np.arange(n), block)
    return (starts[:, number] + offset) % n


def path_scores(r, rf, years):
    excess = r - rf
    loo = np.array([sharpe(excess[years != year]) for year in np.unique(years)])
    return sharpe(excess), cagr(r), loo, [cagr(r[years!=year]) for year in np.unique(years)]


def resample(r, rf, indices):
    # 逐规格直接取 5000 个样本，不展开规格 × 抽样 × 月份的三维数组。
    return sharpe((r - rf)[indices]), np.expm1(12 * np.log1p(r)[indices].mean(axis=1))


def paired(scores, draws, spec, ref):
    s, g, loo, _ = scores[spec]
    s0, g0, loo0, _ = scores[ref]
    ds, dc = s - s0, g - g0
    bs = draws[spec][0] - draws[ref][0]
    bc = draws[spec][1] - draws[ref][1]
    sl, sh = np.quantile(bs, [.025, .975])
    cl, ch = np.quantile(bc, [.025, .975])
    win_s, win_c = bs > EPS, bc > EPS
    tails = np.count_nonzero(np.abs(bs - ds) >= abs(ds) - EPS)
    p = 1. if abs(ds) < EPS else (1 + tails) / (DRAWS + 1)
    return dict(ds=ds, ds_lo=sl, ds_hi=sh, dc=dc, dc_lo=cl, dc_hi=ch,
                sh_win=win_s.mean(), cagr_win=win_c.mean(), both_win=(win_s & win_c).mean(),
                loo_count=len(loo), loo_positive=np.count_nonzero(loo - loo0 > EPS), p=p)


def apply_holm(rows):
    """在全部腿的主比较上做一次 Holm，绝不使用落盘的 p 或已校正值。"""
    family = []
    for row in rows:
        row["holm"] = np.nan
        if (row["mode"], row["portfolio"], row["period"], row["block"]) == (
                "fixed", "V10", "full", 12):
            family.append(row)
    require(family, "缺少 fixed V10 full 12 月块主比较")
    previous = 0.
    for i, row in enumerate(sorted(family, key=lambda item: item["p"])):
        previous = min(1., max(previous, (len(family) - i) * row["p"]))
        row["holm"] = previous
    return len(family)


def reconcile(name, saved, expected, report):
    """双向核对整张表的键，逐列检查数值和允许留空的位置。"""
    require(expected.index.is_unique and len(expected), f"{name} 复算键为空或重复")
    same_keys(name, saved.index, expected.index)
    saved = saved.reindex(expected.index)
    missing = set(expected) - set(saved)
    require(not missing, f"{name} 缺少列 {sorted(missing)}")
    errors = report[name + "_max_errors"] = {}
    for col, values in expected.items():
        if col == "holm":
            valid = values.notna()
        elif col == "ir":
            valid = expected["te"].gt(0)
        else:
            valid = np.ones(len(values), dtype=bool)
        wrong = saved[col].ne("").to_numpy() != np.asarray(valid)
        if wrong.any():
            raise ValueError(f"{name} {col} 空值位置有误 {saved.index[wrong][0]}")
        if np.any(valid):
            compare(errors, col, saved.loc[valid, col], values[valid])
    report[name + "_rows"] = len(expected)


def expected_edges(leg, names, base):
    """从月表规格和登记方向生成应有比较，不从 pairs 反推比较或 Holm 检验族。"""
    edges = {(s, base) for s in names if s != base}
    if leg == "ibes":
        edges.update({("near_pair", "old_pair"), ("front", "back")})
    if leg == "wq40Q":
        edges.update((s, "pit") for s in names - {"pit", "legacy"})
        edges.update((s, "raw") for s in ("original", "hrank", "vrank"))
        edges.update((s, "original") for s in ("relative", "level", "weighted", "hrank_w", "vrank_w"))
        edges.update({("original_full", "pit_full"), ("original_monthly", "pit_monthly")})
        edges.update((s + "_monthly", s) for s in ("pit", "original", "raw", "weighted"))
    require(all({s, ref} <= names for s, ref in edges), f"{leg} 缺少预定的比较路径")
    return sorted(edges)


def audit_statistics(monthly, report):
    summary = read_table("summary", SUMMARY_KEY)
    pairs = read_table("pairs", PAIR_KEY)
    report["references"] = {"solo": SOLO_REF, "combined": COMBO_REF}
    summaries, comparisons, deletions = [], [], []
    for leg, mode in monthly.index.droplevel(["spec", "month"]).unique():
        base = (SOLO_REF if mode == "solo" else COMBO_REF)[leg]
        part = monthly.loc[(leg, mode)]
        paths = {name: frame.droplevel("spec") for name, frame in part.groupby(level="spec")}
        edges = expected_edges(leg, set(paths), base)
        windows = WINDOWS | HISTORY if mode == "solo" else WINDOWS
        portfolios = ("V0",) if mode == "solo" else ("V0", "V10")
        for period, months in windows.items():
            frames = {spec: path.loc[months] for spec, path in paths.items()}
            rf = frames[base]["rf"].to_numpy()
            years = pd.PeriodIndex(months, freq="M").year.to_numpy()
            for portfolio in portfolios:
                key = dict(leg=leg, mode=mode, portfolio=portfolio, period=period)
                returns = {spec: f[portfolio.lower()].to_numpy() for spec, f in frames.items()}
                ref_roll = rolling(returns[base] - rf)
                for spec, frame in frames.items():
                    summaries.append(dict(**key, spec=spec, **summarize(frame, portfolio, ref_roll)))
                if period in ("early", "late") or not edges:
                    continue
                scores = {s: path_scores(r, rf, years) for s, r in returns.items()}
                for a,b in edges:
                    for j,year in enumerate(np.unique(years)):
                        deletions.append(dict(**key,spec=a,ref=b,year=str(year),
                            ds=scores[a][2][j]-scores[b][2][j],dc=scores[a][3][j]-scores[b][3][j]))
                blocks = BLOCKS if (mode, portfolio, period) == ("fixed", "V10", "full") else (12,)
                for block in blocks:
                    take = draw_months(len(months), block)
                    draws = {s: resample(r, rf, take) for s, r in returns.items()}
                    for spec, ref in edges:
                        comparisons.append(dict(**key, spec=spec, ref=ref, block=block,
                                                **paired(scores, draws, spec, ref)))
    fields=SUMMARY_KEY+["ref","year"]
    reconcile("leave_year",read_table("leave_year",fields),pd.DataFrame(deletions).set_index(fields),report)
    report["holm_count"] = apply_holm(comparisons)
    expected_summary = pd.DataFrame(summaries).set_index(SUMMARY_KEY)
    expected_pairs = pd.DataFrame(comparisons).set_index(PAIR_KEY)
    reconcile("summary", summary, expected_summary, report)
    reconcile("pairs", pairs, expected_pairs, report)
    counts = expected_pairs.index.get_level_values("block").value_counts()
    report["pairs_by_block"] = {str(k): int(v) for k, v in counts.items()}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def extra_audit(t,report):
    manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
    require(sha(OUT/"lock.json")==manifest["lock_sha256"],"训练锁版本")
    lock=json.loads((OUT/"lock.json").read_text(encoding="utf8"))
    require(lock["through"]=="2009-12","训练越界")
    for f,h in {**manifest["outputs"],**lock["files"]}.items():
        require(sha(OUT/f)==h,"文件漂移 "+f)
    report["manifest_hash"]=sha(OUT/"manifest.json")
    cols=["core_weight","weight_ibes","weight_wq40Q","weight_neissQ","weight_ipca"]
    err=report["extended_errors"]={}
    refs={"core":"mih mi mh ih m i h","ibes":"base m3 m12 front",
          "wq40Q":"pit original raw weighted pit5 pit21 pit42","neissQ":"base n63 n126 n504 skip"}
    tr=read_table("training",MONTH_KEY)
    require(len(tr)==1380,"训练记录")
    for leg,variants in refs.items():
        score={}
        for key in variants.split():
            frame=tr.loc[(leg,"solo",key)]
            require(list(frame.index)==list(HISTORY["train"]),"训练月")
            for col in ["v0","rf","trade_cost"]:
                compare(err,"train-"+col,frame[col],t.loc[(leg,"solo",key),col].iloc[:60])
            score[key]=sharpe(frame.v0.to_numpy(float)-frame.rf.to_numpy(float))
        require(lock["chosen"][leg]==next(x for x,v in score.items() if v>=max(score.values())-EPS),"选择")
    wealth=read_table("wealth",["leg","spec","month"])
    fixed=t.xs("fixed",level="mode")
    same_keys("财富",fixed.index,wealth.index)
    for col in ["v0","v10","rf","mkt"]:
        compare(err,"wealth-"+col,wealth[col],(1+fixed[col]).groupby(level=[0,1]).cumprod())
    # 按四腿所有 24 种加入顺序直接相加，逐项核对交互和抽样。
    z=read_table("interactions",["metric","kind","leg"])
    require(len(z)==20,"交互数量")
    f=fixed.loc["joint"]
    data={}
    for mask in range(16):
        path=f.loc["all"+str(mask)]
        vals=path.v10.to_numpy()
        r=path.rf.to_numpy()
        s,g=resample(vals,r,draw_months(len(r),12))
        data[mask]=[np.r_[sharpe(vals-r),s],np.r_[cagr(vals),g]]
    for mode in MODES-{"solo"}:
        frame=t.xs(mode,level="mode")
        original=frame.loc[("joint","all15"),cols].to_numpy(float)
        for (leg,key),x in frame.groupby(level=[0,1]):
            expected=original.copy()
            if leg=="joint" and key.startswith("all"):
                for i in range(4):
                    if not int(key[3:]) & (1<<i):
                        expected[:,i]=0.
            elif key in ("cash","half"):
                expected[:,list(refs).index(leg)]*=.5 if key=="half" else 0.
            elif mode=="adaptive":
                continue
            compare(err,mode+"-budget",x[cols],expected)
    for j,label in enumerate(("sharpe","cagr")):
        def verify(kind,name,a):
            row=z.loc[(label,kind,name)]
            compare(err,label+"-"+kind,row[["delta","lo","hi","positive"]],
                    [a[0],*np.percentile(a[1:],[2.5,97.5]),np.mean(a[1:]>EPS)])
        contrib={i:[] for i in range(4)}
        for order in itertools.permutations(range(4)):
            mask=0
            for i in order:
                after=mask+2**i
                contrib[i].append(data[after][j]-data[mask][j])
                mask=after
        for i,name in enumerate(refs):
            verify("shapley",name,np.mean(contrib[i],axis=0))
        for a,b in itertools.combinations(range(4),2):
            mask=15-2**a-2**b
            verify("both_given_rest",list(refs)[a]+"+"+list(refs)[b],
                   data[15][j]+data[mask][j]-data[mask+2**a][j]-data[mask+2**b][j])


def run():
    report = dict(status="FAIL", seed=SEED, draws=DRAWS, block_months=list(BLOCKS))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            monthly = read_monthly(report)
            audit_pb(monthly, report)
            audit_controls(monthly, report)
            audit_statistics(monthly, report)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    OUT.mkdir(exist_ok=True)
    (OUT / "independent.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(run())
