"""独立复核 R1 子集实验。只读签名输入和落盘表，不导入研究引擎。

单位腿是交易净损益；组合跨月用 V0 权益。结算数按持仓窗口统计，
末期的次月首日只核对应计和库存，不计入最后一个月的收益。
"""
import ast
import hashlib
import json
from itertools import permutations, product
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT, OUT = HERE.parents[1], HERE / "out"
sys.path.insert(0, str(ROOT))
from results.current_audit_20261216 import verify as old

prior, a, v, k6 = old.prior, old.a, old.v, old.k6
need, eq, sha, document = a.require, a.compare, a.digest, prior.document
R1 = HERE.parent / "k6_repair_20261216"
RELEASE, ARCHIVE = R1 / "release", R1 / "out"
CACHE = ROOT / "output/k6_repair_20261216"
DECISION = "9e58f3630c370777d3f264adea42d2856039f61f05eb61069c0eface9172707a"
BASE = "four_iv_k6_r1"
LEGS = ["core", "ibes", "neissQ", "ipca"]
MASKS = {f"{policy}{mask:02d}": mask for policy in ("cash", "iv") for mask in range(1, 15)}
SPECS = (BASE, *MASKS)
EDGES = [(BASE, s) for s in SPECS[1:]]
FILES = {f"{name}.csv" for name in (*a.FILES, "bridge", "sides", "contribution", "concentration")}
TAPE = ("ordinary", "terminal", "events", "valid")
BRIDGE = "incoming pnl end due outgoing next_due previous held".split()
GROSS = ["long_gross", "short_gross", "future_gross"]
DUE = ["long_due", "short_due", "future_due"]
SIZE = ["large", "mid", "small"]
RANKS = ["top1", "bottom1", "top10", "bottom10", "positive", "negative"]
KEYS = ["spec", "mode", "month"]
TOL = 1e-11


def release_pins():
    """从现行发布决定追到原 R1 清单。旧 snapshot 的哈希不代表当前策略入口。"""
    strategy = ROOT / "strategy_current.py"
    tree = ast.parse(strategy.read_text(encoding="utf-8-sig"))
    names = {target.id: ast.literal_eval(node.value)
             for node in tree.body if isinstance(node, ast.Assign)
             for target in node.targets if isinstance(target, ast.Name)
             and target.id in ("BASELINE", "RELEASE_HASH")}
    need(names == {"BASELINE": BASE, "RELEASE_HASH": DECISION}, "当前入口不是指定的 R1")
    pins = {RELEASE / "decision.json": DECISION,
            Path(k6.__file__).resolve(): "45098824d997b8cca9a486bfc5905fb9013b442148956bef9e9e383fc7a9ca14",
            ROOT/"results/core_hedge_20261214/balance.py": "9125cd97187704c770d5dad30004f65cfb91ddc07d500bc5bc9770d0ccd4b74b",
            ROOT/"Data/Compustat/raw/crsp_secinfo.parquet": "cb1d432e7fcb92161a969bc548f17a75c35a1726e421c2ae5b0752e1556b19b4"}
    need(sha(RELEASE / "decision.json") == DECISION, "R1 发布决定签名")
    decision = document(RELEASE / "decision.json")
    need(decision["spec"] == BASE and tuple(decision["sources"]) == k6.LEGS
         and decision["primary"] == "v10" and decision["cost_bp"] == 10
         and decision["stress_bp"] == 20 and decision["ipca_k"] == 6
         and decision["ols_months"] == 64 and decision["ipca_months"] == 65, "R1 发布口径")
    for name in ("manifest", "audit"):
        path = ARCHIVE / (name + ".json")
        pins[path] = decision[name]
        need(sha(path) == pins[path], f"R1 {name} 签名")
    stamp = document(ARCHIVE / "audit.json")
    need(stamp["status"] == "PASS" and stamp["manifest_hash"] == decision["manifest"]
         and stamp["early"]["eligible"] is True, "R1 复核记录")
    archive = document(ARCHIVE / "manifest.json")
    for name in (*prior.ACCOUNTS.values(), "risk_history.csv"):
        pins[RELEASE / name] = decision["outputs"][name]
    for name in ("bridge.csv", "checks.csv"):
        pins[ARCHIVE / name] = archive["outputs"][name]
    for path in (prior.erc.FF, a.FF6, CACHE / "orders.json", CACHE / "freeze.json",
                 *(Path(mod.__file__).resolve() for mod in (old, prior, prior.channels, v, a, prior.erc))):
        pins[path] = archive["sources"][path.relative_to(ROOT).as_posix()]
    for name in ("orders.json", "freeze.json"):
        need(sha(CACHE / name) == pins[CACHE / name], "冻结记录 " + name)
    orders, frozen = document(CACHE / "orders.json"), document(CACHE / "freeze.json")
    need(orders["freeze"] == pins[CACHE / "freeze.json"]
         and orders["target"] == archive["local_cache_sha256"]
         and orders["script"] == archive["sources"]["results/k6_repair_20261216/orders.py"]
         and orders["quarter_continuations"] == 126 and orders["quarter_continuation_max_order"] == 0,
         "冻结订单与 R1 来源不一致")
    pins[CACHE / "orders.npz"] = orders["target"]
    for name in ("axes.npz", *(s + ".npy" for s in TAPE)):
        pins[CACHE / name] = frozen["outputs"][name]
    return pins


def signature():
    raw = (OUT / "manifest.json").read_bytes()
    doc = k6.document({"manifest.json": raw}, "manifest.json")
    sources, outputs = doc["sources"], doc["outputs"]
    need(doc["contrasts"] == [list(pair) for pair in EDGES], "对照必须按登记顺序为 R1 → 子集")
    need(isinstance(outputs, dict) and set(outputs) == FILES and isinstance(sources, dict),
         "清单字段或文件集合不符")
    need((OUT / "manifest.json").resolve() == OUT / "manifest.json"
         and {p.name for p in OUT.iterdir()} - {"audit.json"} == FILES | {"manifest.json"},
         "存在未登记输出或缺表")
    for name, digest in outputs.items():
        path = OUT / name
        need(path.is_file() and path.resolve() == path and sha(path) == digest, f"输出签名 {name}")

    # 所有列入本次清单的输入都要逐个哈希；另用正式签名约束可被同时替换的副本。
    signed = {}
    for key, digest in sources.items():
        rel = Path(key)
        need(not rel.anchor and ".." not in rel.parts, f"非仓库相对路径 {key}")
        path = (ROOT / rel).resolve(strict=True)
        need(path.is_relative_to(ROOT) and not path.is_relative_to(OUT) and path.is_file()
             and path not in signed and sha(path) == digest, f"来源签名或路径无效 {key}")
        signed[path] = digest
    required = {ROOT / "strategy_current.py", HERE / "verify.py", HERE / "run.py", HERE / "PREREG.md",
                ROOT/"results/k6_adoption_20261215/verify.py", ROOT/"results/core_hedge_20261214/balance.py",
                ROOT/"Data/Compustat/raw/crsp_secinfo.parquet",
                CACHE / "freeze.json", CACHE / "orders.json", CACHE / "orders.npz",
                CACHE / "axes.npz", *(CACHE / (s + ".npy") for s in TAPE)}
    need(required <= signed.keys(), f"缺少必要来源签名 {required - signed.keys()}")
    pins = release_pins()
    need(doc["local_cache_sha256"] == pins[CACHE / "orders.npz"], "本次订单非正式 R1")
    for path, digest in pins.items():
        actual = signed[path] if path in signed else sha(path)
        need(actual == digest, f"与 R1 冻结签名不符 {path.name}")
    return hashlib.sha256(raw).hexdigest(), len(sources)


def budgets(closes, report):
    """从已实现的四条独立腿重建 IV36。pit 是零占位，绝不参与求倒数。"""
    legs = a.read(OUT / "legs.csv")
    risk = a.read(RELEASE / "risk_history.csv")
    months = a.FORM + 1
    need(len(legs) == len(risk) == 190 and list(legs) == ["formation_date", *a.BASE]
         and list(risk) == ["month", *k6.LEGS] and legs.pit.eq(0).all()
         and np.array_equal(pd.DatetimeIndex(legs.formation_date), closes)
         and pd.Index(risk.month).equals(months.astype(str))
         and months[60:].equals(a.MONTHS) and len(a.MONTHS) == 130, "风险史字段、形成日或实现月")
    pnl = legs[list(k6.LEGS)].set_axis(months)
    report["risk_history_max_error"] = eq("R1 风险史", pnl, risk[list(k6.LEGS)], a.EPS)
    need(pnl.gt(-1).all().all() and pnl.ibes.iloc[:2].eq(0).all(), "单位腿损益或 IBES 预热")
    decisions = a.MONTHS[::6]
    # 首个实现月为 2015-02，只能用到 2015-01 月末。每六个月更新一次。
    windows = np.stack([pnl.loc[m-36:m-1].to_numpy(float) for m in decisions])
    sd = windows.std(axis=1, ddof=1)
    need(windows.shape == (22, 36, 4) and np.isfinite(sd).all() and (sd > 0).all(), "IV36 窗口")
    inv = 1. / sd
    full = inv / inv.sum(axis=1, keepdims=True)
    weights = {BASE: full}
    for spec, mask in MASKS.items():
        keep = (mask & np.array([1, 2, 4, 8])) != 0
        w = full * keep
        if spec.startswith("iv"):
            w = w / w.sum(axis=1, keepdims=True)
        weights[spec] = w
    report.update(legs_rows=len(legs), rebalances=len(decisions))
    return {s: np.repeat(w, 6, axis=0)[:len(a.MONTHS)] for s, w in weights.items()}


def baseline(df, bridge, checks, report):
    """两档正式月账逐字段核对；发布 CSV 没有 WQ 占位，日期可带零时分秒。"""
    errors = {}
    for mode, name in prior.ACCOUNTS.items():
        actual = df.xs((BASE, mode), level=["spec", "mode"], drop_level=False)
        ref = a.align(a.read(RELEASE / name), actual.index, name)
        need(set(actual) == {*ref, "weight_wq40Q"}
             and np.array_equal(pd.DatetimeIndex(actual.formation_date), pd.DatetimeIndex(ref.formation_date))
             and actual.margin_violation.equals(ref.margin_violation), f"R1 {mode} 字段、日期或保证金")
        fields = ref.columns.drop(["formation_date", "margin_violation"])
        errors[mode] = {c: eq(f"R1 {mode} {c}", actual[c], ref[c], TOL) for c in fields}
    report.update(baseline_errors=errors, baseline_max_error=max(max(x.values()) for x in errors.values()))
    for name, table, cols in (("bridge", bridge, BRIDGE), ("checks", checks, ["blocked"])):
        # R1 原发布的 settled 已移到自然月，不能和本次窗口级 settled 直接比较。
        actual = table.xs(BASE, level="spec", drop_level=False)
        raw = a.read(ARCHIVE / (name + ".csv"))
        ref = a.align(raw.loc[raw.spec.eq(BASE)], actual.index, name)
        report["baseline_" + name + "_max_error"] = eq(
            "R1 " + name, actual[cols], ref[cols], 0. if name == "checks" else TOL)


def accounts(report):
    closes, rates = v.benchmarks(report)
    weights = budgets(closes, report)
    index = pd.MultiIndex.from_product([SPECS, list(a.BPS), a.CALENDAR], names=KEYS)
    df, checks, bridge, sides = (a.align(a.read(OUT / f"{name}.csv"), index, name)
                                for name in ("monthly", "checks", "bridge", "sides"))
    # current_audit.step 的原始字典有八个金额字段，不含 R1 回放另加的缺价诊断。
    need(set(bridge) == set(BRIDGE) and set(sides) == set(GROSS + DUE), "桥接或方向字段")
    need(np.isfinite(bridge.to_numpy(float)).all() and np.isfinite(sides.to_numpy(float)).all()
         and bridge[["end", "outgoing", "previous", "held"]].ge(0).all().all(), "桥接及方向金额")
    groups = list(product(SPECS, a.BPS))
    need(np.array_equal(pd.DatetimeIndex(df.formation_date), np.tile(closes[60:], len(groups))),
         "组合形成日期错位")
    expected = np.vstack([weights[spec] for spec, mode in groups])
    actual = df[list(k6.WEIGHTS)]
    need(df.weight_wq40Q.eq(0).all() and np.array_equal(actual.to_numpy() == 0, expected == 0),
         "WQ 或被删除腿非零")
    report["weight_max_error"] = eq("两档 IV36 和子集预算", actual, expected, a.EPS)
    baseline(df, bridge, checks, report)
    benchmarks = np.tile(rates, (len(groups), 1))
    report["benchmark_max_error"] = eq("月度 RF 与市场", df[["rf", "mkt"]], benchmarks, TOL)
    v.ledger(df, benchmarks, report)
    with patch.object(v, "OUT", OUT):
        v.execution_checks(index, report)
    need(checks.blocked.gt(0).equals(df.unfilled_abs.gt(0)), "受阻笔数与未成交名义不一致")
    paths, errors = {}, []
    for key, frame in df.join(bridge).groupby(level=["spec", "mode"], sort=False):
        errors.append(old.reconcile(frame, full=True))
        paths[key] = df.xs(key, level=["spec", "mode"])
    report.update(rows=len(df), monthly_rows=len(df), paths=len(paths), specs=len(SPECS),
                  bridge_rows=len(bridge), bridge_max_error=max(errors), sides_rows=len(sides),
                  sides_due_max_error=eq("三项应计", sides[DUE].sum(axis=1), bridge.due, TOL),
                  sides_gross_max_error=eq("三项毛损益", sides[GROSS].sum(axis=1),
                                           df.ls_net + df.trade_cost, TOL))
    return paths, closes, df, checks, bridge, sides


def factors(tape, future, start, stop):
    """首日收盘后持有至下月首日。按证券复利到首次退市，和引擎的逐日加总交叉核对。"""
    ordinary, terminal, events, valid = tape
    sl = slice(start + 1, stop + 1)
    ev = events[sl]
    need(stop > start + 1 and not (valid[start] & events[start]).any(), "成交日或退市资格")
    # 缺少普通收益保留原估值；同日的普通和终止收益按复利合并，退市后不再收取收益。
    need(not np.isinf(ordinary[sl]).any() and not np.isinf(terminal[sl][ev]).any(), "非有限价格变动")
    returns = np.nan_to_num(ordinary[sl], nan=0.)
    returns[ev] = (1. + returns[ev]) * (1. + np.nan_to_num(terminal[sl][ev])) - 1.
    daily = np.column_stack((returns, future[sl]))
    need(np.isfinite(daily).all() and (daily >= -1.).all(), "日收益无效")
    retired = np.logical_or.accumulate(ev, axis=0)
    np.copyto(daily[1:, :-1], 0., where=retired[:-1])
    close = (1. + daily[:-1]).prod(axis=0)
    due = close * daily[-1]
    drift = close * (1. + daily[-1])
    np.copyto(drift[:-1], 0., where=retired[-1])
    return close - 1., due, drift, retired[-1]


def by_side(held, unit):
    # 按合单后实际持仓分类。期货按有符号仓位单列，不混入股票多空。
    stocks = held[:, :-1]
    return np.column_stack((np.einsum("ij,j->i", np.maximum(stocks, 0.), unit[:-1]),
                            np.einsum("ij,j->i", np.minimum(stocks, 0.), unit[:-1]),
                            held[:, -1] * unit[-1]))


def concentration(sides, sizes, ranks, report):
    """R1 10bp V0 股票毛损益。行业只验键及合计，规模和集中度逐桶复算。"""
    table = a.read(OUT / "concentration.csv")
    keys = ["month", "group", "bucket"]
    need(set(table) == {*keys, "gross"} and not table[keys].isna().any().any()
         and not table.duplicated(keys).any() and np.isfinite(table.gross.to_numpy(float)).all()
         and set(table["group"]) == {"industry", "size", "concentration"}, "集中度表键或金额")
    stock = sides.xs((BASE, "fixed"), level=["spec", "mode"])
    gross = stock.long_gross + stock.short_gross
    errors = {}
    for group in ("industry", "size", "concentration"):
        part = table.loc[table["group"].eq(group)]
        need(set(part.month) == set(a.CALENDAR), f"{group} 月份不完整")
        if group == "industry":
            need(part.bucket.str.fullmatch(r"(?:[0-9]{2}|unknown)", na=False).all(), "SIC2 行业编码")
            total = part.groupby("month").gross.sum().reindex(a.CALENDAR)
        else:
            buckets, expected = (SIZE, sizes) if group == "size" else (RANKS, ranks)
            index = pd.MultiIndex.from_product([a.CALENDAR, buckets], names=["month", "bucket"])
            values = a.align(part.drop(columns="group"), index, group).gross
            block = values.unstack("bucket").loc[a.CALENDAR, buckets]
            errors[group] = eq(f"{group} 逐桶股票贡献", block, np.asarray(expected), TOL)
            if group == "size":
                total = block.sum(axis=1)
            else:
                need(block[["top1", "top10", "positive"]].ge(0).all().all()
                     and block[["bottom1", "bottom10", "negative"]].le(0).all().all(),
                     "集中度两侧必须截零")
                # top/bottom 是各侧的子集，不能重复加到合计中。
                total = block.positive + block.negative
        errors[group + "_sum"] = eq(group + " 与股票多空毛损益", total, gross, TOL)
    report.update(concentration_rows=len(table), concentration_errors=errors,
                  concentration_max_error=max(errors.values()), industry_check="SIC2_keys_and_monthly_sum")


def positions(closes, df, checks, bridge, sides, report):
    """从冻结目标独立还原成交、方向和跨期队列。只读必要数组，逐窗口处理全部路径。"""
    with np.load(CACHE / "axes.npz", allow_pickle=False) as axes:
        days = pd.DatetimeIndex(axes["days"])
        dates = pd.DatetimeIndex(axes["dates"])
        ids = pd.Index(axes["cols"])
        future = axes["ff"][:, 2]
        cap, univ = axes["mcap"], axes["univ"]
    months = days.to_period("M")
    need(days.is_unique and days.is_monotonic_increasing and ids.is_unique
         and np.array_equal(dates, days[~months.duplicated(keep="last")])
         and np.array_equal(dates[-192:-2], closes) and cap.shape == univ.shape == (len(dates), len(ids))
         and univ.dtype == bool and len(future) == len(days), "冻结轴错位")
    first = np.flatnonzero(~months.duplicated())
    boundaries = months[first].get_indexer(a.MONTHS.append(a.MONTHS[-1:] + 1))
    need((boundaries >= 0).all(), "缺少执行日或期末应计日")
    fills = first[boundaries]
    need(np.array_equal(days[fills[:-1] - 1], closes[60:]), "成交日必须是形成日下一交易日")
    tape = tuple(np.load(CACHE / (s + ".npy"), mmap_mode="r", allow_pickle=False) for s in TAPE)
    need(all(x.shape == (len(days), len(ids)) for x in tape)
         and tape[2].dtype == tape[3].dtype == bool, "行情数组维度或事件标记")
    with np.load(CACHE / "orders.npz", allow_pickle=False) as orders:
        panel = orders["panel"]
    need(panel.shape == (190, 5, len(ids) + 1) and np.isfinite(panel).all()
         and not panel[:, 2].any() and not panel[:, 1:, -1].any(), "冻结订单形状、占位或期货来源")

    rows = len(SPECS) * len(a.BPS)
    previous = np.zeros((rows, panel.shape[-1]))
    incoming = np.zeros((rows, 3))
    stock_carry, size_carry = np.zeros(len(ids)), np.zeros(3)
    sizes, ranks = [], []
    errors = {}
    for j, month in enumerate(a.CALENDAR):
        acc, ck, br, side = (table.xs(month, level="month") for table in (df, checks, bridge, sides))
        start, stop = fills[j:j+2]
        current, due, drift, retired = factors(tape, future, start, stop)
        # 已逐行核过 IV36，使用落盘精度还原目标，以免零额订单产生浮点伪差。
        weights = np.ascontiguousarray(acc[a.WEIGHTS].to_numpy(float))
        target = weights @ panel[60+j]
        fixed = acc.index.get_loc((BASE, "fixed"))
        # 正式 R1 用单向量计算。先约束批量误差，再用原精度核对两档的离散成交和结算计数。
        for mode in a.BPS:
            row = acc.index.get_loc((BASE, mode))
            official = weights[row] @ panel[60+j]
            error = eq(f"{month} {mode} R1 订单", target[row], official, a.EPS)
            errors["R1_order"] = max(errors.get("R1_order", 0.), error)
            target[row] = official
        tradable = np.r_[tape[3][start], True]
        held = np.where(tradable, target, previous)
        blocked = np.count_nonzero((target != previous) & ~tradable, axis=1)
        settled = np.count_nonzero(held[:, :-1][:, retired], axis=1)
        eq(f"{month} 受阻和持有窗口结算笔数", ck[["blocked", "settled"]],
           np.column_stack((blocked, settled)), 0.)

        def check(label, saved, expected):
            err = eq(f"{month} {label}", saved, expected, TOL)
            errors[label] = max(errors.get(label, 0.), err)

        check("unfilled_abs", acc.unfilled_abs, np.abs(target - held).sum(axis=1))
        check("volume", 2 * acc.turnover, np.abs(held - previous).sum(axis=1))
        stocks = held[:, :-1]
        longs, shorts = np.maximum(stocks, 0.), np.maximum(-stocks, 0.)
        short = shorts.sum(axis=1)
        check("notional", acc[a.NOTIONAL],
              np.column_stack((longs.sum(axis=1), short, np.abs(held[:, -1]))))
        # 形成日股票池划定市值三档。空头按实际库存分档，池外缺市值归小盘。
        i = dates.get_loc(closes[60+j])
        mc = cap[i].astype(float)
        lo, hi = np.quantile(mc[univ[i] & np.isfinite(mc)], [1/3, 2/3])
        tier = np.where(~np.isfinite(mc) | (mc < lo), 2, np.where(mc < hi, 1, 0))
        mix = np.column_stack([shorts[:, tier == k].sum(axis=1) for k in range(3)])
        mix[short > 0] /= short[short > 0, None]
        mix[short == 0] = [1., 0., 0.]
        check("mix", acc[a.MIX], mix)

        pnl = by_side(held, current)
        pending = by_side(held, due)
        check("sides_gross", side[GROSS], incoming + pnl)
        check("sides_due", side[DUE], pending)
        check("incoming", br.incoming, incoming.sum(axis=1))
        check("pnl", br.pnl, pnl.sum(axis=1))
        end = held * drift
        check("end", br.end, np.abs(end).sum(axis=1))
        den = 1. + acc.v0.to_numpy(float)[:, None]
        previous, incoming = end / den, pending / den

        # 规模沿用各自形成日分档；排名则先合并同一 permno 的两笔损益，再拆正负。
        realized = stocks[fixed] * current[:-1]
        sizes.append(size_carry + np.bincount(tier, weights=realized, minlength=3))
        ordered = np.sort(stock_carry + realized)
        gains, losses = np.maximum(ordered, 0.), np.minimum(ordered, 0.)
        ranks.append([gains[-1], losses[0], gains[-10:].sum(), losses[:10].sum(),
                      gains.sum(), losses.sum()])
        stock_carry = stocks[fixed] * due[:-1] / den[fixed, 0]
        size_carry = np.bincount(tier, weights=stock_carry, minlength=3)
    concentration(sides, sizes, ranks, report)
    report.update(position_errors=errors, position_max_error=max(errors.values()),
                  settlement_clock="holding_window", position_rows=len(df))


def contribution(paths, report):
    """逐月、分费率枚举四腿的全部进入次序；不把重配路径混入固定预算博弈。"""
    index = pd.MultiIndex.from_product([list(a.BPS), a.CALENDAR], names=["mode", "month"])
    table = a.align(a.read(OUT / "contribution.csv"), index, "contribution")
    need(set(table) == set(LEGS) and np.isfinite(table.to_numpy(float)).all(), "贡献字段或数值")
    orders = tuple(permutations(range(4)))
    errors, totals = {}, {}
    for mode in a.BPS:
        full = paths[BASE, mode]
        values = [full.rf.to_numpy(float)]
        values.extend(paths[f"cash{mask:02d}", mode].v0.to_numpy(float) for mask in range(1, 15))
        values.append(full.v0.to_numpy(float))
        marginal = np.zeros((len(orders), len(full), 4))
        for k, order in enumerate(orders):
            mask = 0
            for leg in order:
                after = mask | (1 << leg)
                marginal[k, :, leg] = values[after] - values[mask]
                mask = after
        actual = table.xs(mode, level="mode")[LEGS]
        errors[mode] = eq(f"{mode} 逐腿 Shapley", actual, marginal.mean(axis=0), a.EPS)
        totals[mode] = eq(f"{mode} 贡献守恒", actual.sum(axis=1), full.v0 - full.rf, a.EPS)
    report.update(contribution_rows=len(table), shapley_permutations=len(orders),
                  shapley_max_error=max(errors.values()), shapley_sum_max_error=max(totals.values()))


def statistics(paths, report):
    # prior.statistics 内部再给 channels、erc、a 传递配置，FF6 自身仍读 prior 的三个全局量。
    pairs = [(new, ref) for ref, new in EDGES]
    with (patch.object(prior, "BASE", BASE), patch.object(prior, "SPECS", SPECS),
          patch.object(prior, "OUT", OUT)):
        prior.statistics(paths, pairs, report)
    # full、early、late 分别删 11、6、6 个实现年；12 月块仅固定费率全期 V10 入族。
    need(report["holm_count"] == len(pairs) == 28 and report["summary_rows"] == 29 * 2 * 2 * 3
         and report["pairs_rows"] == 28 * 2 * 2 * 3 * 3
         and report["leave_year_rows"] == 28 * 2 * 2 * (11 + 6 + 6)
         and report["attribution_rows"] == 29 * 2 * 2, "分段、配对、删年、归因或 Holm 族不完整")
    report.update(holm_family="fixed/v10/full/12", blocks=a.BLOCKS, draws=a.DRAWS, seed=a.SEED)


def main():
    need(OUT.is_dir() and OUT.resolve() == OUT, "无效输出目录")
    target = OUT / "audit.json"
    target.unlink(missing_ok=True)  # 中途失败时不能留下旧 PASS。
    digest, count = signature()
    report = dict(manifest_hash=digest, sources_checked=count, outputs_checked=len(FILES),
                  baseline=BASE, scope="research_only")
    paths, closes, df, checks, bridge, sides = accounts(report)
    positions(closes, df, checks, bridge, sides, report)
    contribution(paths, report)
    statistics(paths, report)
    need(signature() == (digest, count), "复核期间输入、清单或输出发生变化")
    payload = json.dumps(dict(status="PASS", **report), ensure_ascii=False, indent=2, allow_nan=False)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print("PASS", report["monthly_rows"], "rows,", report["holm_count"], "contrasts,", digest)


if __name__ == "__main__":
    main()
