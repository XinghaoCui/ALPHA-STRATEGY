"""从已封存的月账独立复核 K6 决策和发布文件。只在全部通过时签发 audit.json。"""

import csv
import hashlib
import io
import json
import math
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "ipca_channels_20261215" / "out"
LEGACY = HERE.parent / "four_iv_20261215" / "out"
MANIFEST = "e1774be0a4abfb56464868af511a97deae7f4834e815d4bb990b01fff44f0f62"
SOURCE_AUDIT = "7ae43181e71a90c8ca6ec611402ddd2ba41b72f5c7110e03ca44eb71452c5a67"
SPEC = "four_iv_k6"
GRID = tuple(f"k{k:02d}" for k in range(1, 14))
PRE = ("selected", "financial", "four_iv")
LEGS = ("ih", "ibes", "neissQ", "ipca")
WEIGHTS = ("core_weight", "weight_ibes", "weight_neissQ", "weight_ipca")
DRAWS = 20_000
ABS_TOL = 2e-12


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(folder):
    require(folder.is_dir() and not folder.is_symlink(), f"无效目录 {folder}")
    files = {}
    for path in sorted(folder.iterdir()):
        require(path.is_file() and not path.is_symlink(), f"非普通文件 {path}")
        files[path.name] = path.read_bytes()
    return files


def hashes(files, exclude=None):
    return {name: digest(raw) for name, raw in files.items() if name != exclude}


def number(value):
    require(not isinstance(value, bool), f"布尔值不能代替数值 {value!r}")
    x = float(value)
    require(math.isfinite(x), f"非有限数值 {value!r}")
    return x


def document(files, name):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"{name} 有重复键")
        return obj

    obj = json.loads(files[name], object_pairs_hook=unique, parse_constant=number,
                     parse_float=number)
    require(isinstance(obj, dict), f"{name} 须为 JSON 对象")
    return obj


def rows(files, name):
    stream = io.StringIO(files[name].decode("utf-8-sig"), newline="")
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    require(header and all(header) and len(header) == len(set(header)), f"{name} 表头")
    result = []
    for line in reader:
        require(len(line) == len(header), f"{name} 第 {reader.line_num} 行列数异常")
        result.append(dict(zip(header, line)))
    require(result, f"{name} 空表")
    return result


def ledger(files, name):
    labels = {"spec", "mode", "month", "formation_date", "date", "settled",
              "margin_violation", "period", "portfolio"}
    return [{k: v if k in labels else number(v) for k, v in row.items()}
            for row in rows(files, name)]


def index_by(records, *keys):
    result = {}
    for row in records:
        key = tuple(row[k] for k in keys)
        require(key not in result, f"重复记录 {keys} {key}")
        result[key] = row
    return result


def compare(actual, expected, label, *, atol=ABS_TOL):
    """按期望值的类型核验。未定义的统计量必须是空字段，不能填零或 NaN。"""
    for field, want in expected.items():
        got = actual[field]
        if isinstance(want, str):
            ok = got == want
        elif isinstance(want, int):
            ok = number(got) == want
        else:
            ok = abs(number(got) - number(want)) <= atol
        require(ok, f"{label} {field} 实际 {got!r}，应为 {want!r}")


def compare_table(files, name, expected, keys=(), *, atol=ABS_TOL):
    actual = rows(files, name)
    require(len(actual) == len(expected), f"{name} 行数不符")
    require(actual[0].keys() == expected[0].keys(), f"{name} 字段不符")
    if keys:
        by_key = index_by(actual, *keys)
        wanted = index_by(expected, *keys)
        require(by_key.keys() == wanted.keys(), f"{name} 记录集合不符")
        for key, row in wanted.items():
            compare(by_key[key], row, f"{name} {key}", atol=atol)
    else:
        for i, (got, want) in enumerate(zip(actual, expected, strict=True), 2):
            compare(got, want, f"{name} 第 {i} 行", atol=atol)


def source_files():
    # 不沿清单的 sources 打开原始数据，只验上轮封存的衍生表。
    manifest = (SOURCE / "manifest.json").read_bytes()
    audit = (SOURCE / "audit.json").read_bytes()
    require(digest(manifest) == MANIFEST and digest(audit) == SOURCE_AUDIT, "源清单或审计签名")
    review = json.loads(audit)
    require(review["status"] == "PASS" and review["manifest_hash"] == MANIFEST, "源审计状态")
    signed = json.loads(manifest)["outputs"]
    src = {name: (SOURCE / name).read_bytes() for name in signed}
    require(hashes(src) == signed, "源月表与封存清单不符")
    frozen = document(src, "freeze.json")
    require(frozen.items() <= signed.items(), "早期封存文件不符")
    choice = document(src, "selection.json")
    require(choice["winner"] == "k06" and choice["last_settlement"] == "2010-01-04"
            and choice["validation_sha256"] == frozen["validation.csv"]
            and choice["grid_sha256"] == frozen["grid.csv"], "上轮选参记录")
    return src


def check_fits(src):
    fits = index_by(rows(src, "fits.csv"), "spec")
    extra = index_by(rows(src, "tolerance_fits.csv"), "spec")
    require(set(fits) == {("four_iv",)} | {(f"k{k:02d}",) for k in range(1, 19)}, "拟合集合")
    require(set(extra) == {("long_k09",), ("long_k11",)}, "延长迭代集合")
    for k in range(1, 19):
        name = f"k{k:02d}"
        row = fits[name,]
        compare(row, dict(k=k, months=65, min_rank=13), name)
        if k > 13:
            require(row["error"] and number(row["rank_deficient_months"]) > 0, name)
        else:
            compare(row, dict(error="", rank_deficient_months=0), name)
    converged = {}
    for (name,), row in (fits | extra).items():
        if name not in GRID and (name,) not in extra:
            continue
        compare(row, dict(k=int(name[-2:]), months=65, ridge="False"), name)
        update = number(row["last_update"])
        require(update >= 0 and number(row["iterations"]) > 0, f"{name} 迭代记录")
        converged[name] = update <= 1e-5
        require(row["converged"] == str(converged[name]), f"{name} 收敛标志")
    require(all(converged["long_" + k] for k in ("k09", "k11")), "延长迭代未收敛")
    return converged["k06"]


def months(first, count):
    year, month = map(int, first.split("-"))
    start = year * 12 + month - 1
    return [f"{i // 12:04d}-{i % 12 + 1:02d}" for i in range(start, start + count)]


def account(row, bp):
    """从净交易损益和名义头寸重建 PB，各项利息与费用只记一次。"""
    label = f'{row["spec"]} {row["month"]} {bp}bp'
    long, short, future = (row[k + "_notional"] for k in ("long", "short", "futures"))
    mix = [row["mix_" + k] for k in ("large", "mid", "small")]
    require(min(long, short, future, row["turnover"], *mix) >= 0
            and abs(sum(mix) - 1) <= ABS_TOL, f"{label} 名义与分档")
    rf = row["rf"]
    collateral = .15 * short + .10 * future
    debt = max(long + collateral - 1, 0.)
    used = long + collateral - debt
    cash = 1 - used
    required = .15 * long + collateral
    require(debt <= .85 * long + ABS_TOL and cash >= -ABS_TOL, f"{label} 保证金")
    borrow = .98 * short * np.dot(mix, [.005, .015, .035]) / 12
    penalty = .02 * short * .02 / 12
    basis = future * .002 / 12
    # 将融资利息和现金利息中的 RF 部分抵销，独立于账本分项加总。
    v0 = row["ls_net"] + rf * (1 - long + short) - .005 * debt / 12 - borrow - penalty - basis
    v10 = .9 * v0 + .1 * row["mkt"]
    require(min(v0, v10, rf, row["mkt"]) > -1, f"{label} 资本耗尽")
    compare(row, dict(
        v0=v0, v10=v10, lev=1, gross_exposure=long + short, net_exposure=long - short,
        borrowing=debt, free_cash=cash, margin_required=required, margin_actual=used,
        margin_violation="False", resid_identity=0., resid_cash=0., resid_equity=0.,
        resid_margin_req=used - required, cash_interest=cash * rf, proceeds_interest=short * rf,
        short_margin_interest=.15 * short * rf, futures_margin_interest=.10 * future * rf,
        financing_cost=debt * (rf + .005 / 12), violation_spread_cost=0., borrow_fee=borrow,
        unborrowable_cost=penalty, futures_basis_roll_cost=basis,
        trade_cost=2 * row["turnover"] * bp / 10_000,
    ), label)
    return v0, v10


def single_sleeve(src, filename, names, calendar, last_settlement):
    data = ledger(src, filename)
    if filename == "pre.csv":
        data = [r for r in data if r["spec"] in names]
    lookup = index_by(data, "month", "spec")
    require(len(lookup) == len(names) * (len(calendar) - 2), f"{filename} 样本量")
    excess, clock = [], []
    for i, month in enumerate(calendar[1:-1], 1):
        group = [lookup[month, name] for name in names]
        first = group[0]
        formation = date.fromisoformat(first["formation_date"])
        settlement = date.fromisoformat(first["settled"])
        require(formation.strftime("%Y-%m") == calendar[i - 1]
                and settlement.strftime("%Y-%m") == calendar[i + 1], f"{filename} {month} 时点")
        clock.append((formation, settlement, first["rf"], first["mkt"]))
        for r in group:
            compare(r, dict(formation_date=str(formation), date=str(formation),
                            settled=str(settlement), rf=first["rf"], mkt=first["mkt"],
                            core_weight=0, weight_ibes=0, weight_wq40Q=0,
                            weight_neissQ=0, weight_ipca=1, futures_notional=0,
                            blocked_trade=0., settled_inventory=0., max_abs=0.), filename)
            account(r, 10)
        excess.append([r["v0"] - r["rf"] for r in group])
    require(clock[-1][1] == date.fromisoformat(last_settlement), f"{filename} 末笔结算")
    return np.array(excess), clock


def samples(src):
    validation = months("2007-01", 37)
    early = months("2010-01", 60)
    grid, clock = single_sleeve(src, "validation.csv", GRID, validation, "2010-01-04")
    extended, other = single_sleeve(src, "tolerance.csv", ("long_k09", "long_k11"),
                                   validation, "2010-01-04")
    pre, before = single_sleeve(src, "pre.csv", PRE, early, "2014-12-01")
    require(clock == other and clock[-1][1] < before[0][0], "验证时钟与部署边界")
    converged = grid.copy()
    converged[:, [GRID.index("k09"), GRID.index("k11")]] = extended
    return {
        "grid": (GRID, validation[1:-1], grid),
        "converged": (GRID, validation[1:-1], converged),
        "pre": (PRE, early[1:-1], pre),
    }


def sharpe(x):
    # 倒数第二维始终是实现月，最后一维是候选方案。
    sd = np.std(x, axis=-2, ddof=1)
    require(np.all(sd > 0) and np.isfinite(sd).all(), "超额波动无效")
    result = math.sqrt(12) * np.mean(x, axis=-2) / sd
    require(np.isfinite(result).all(), "夏普无效")
    return result


def resample(x, block):
    n, p = x.shape
    starts = np.random.default_rng(20261215 + block).integers(
        n, size=(DRAWS, math.ceil(n / block)))
    result = np.empty((DRAWS, p))
    # 起点一次性生成，分批展开，所有列使用同一批月份。
    for start in range(0, DRAWS, 500):
        batch = slice(start, start + 500)
        index = (starts[batch, :, None] + np.arange(block)) % n
        result[batch] = sharpe(x[index.reshape(len(index), -1)[:, :n]])
    return result


def intervals(sample, names, x, point):
    is_grid = sample != "pre"
    if is_grid:
        pairs = [("k06", old) for old in ("k05", "k07", "k08")]
        pairs.extend((new, "k09") for new in names if new != "k09")
    else:
        pairs = [("selected", old) for old in ("financial", "four_iv")]
    for block in (3, 6, 12):
        boot = resample(x, block)
        if is_grid:
            # 网格列按 K 递增，稳定降序保证同分时较小的 K 优先。
            leaders = np.argsort(-boot, axis=1, kind="stable")[:, :3]
            wins = np.bincount(leaders[:, 0], minlength=len(names)) / len(boot)
            top3 = np.bincount(leaders.ravel(), minlength=len(names)) / len(boot)
            base = names.index("k09")
            errors = boot - point
            others = np.arange(len(names)) != base
            maximum = np.abs(errors[:, others] - errors[:, [base]]).max(axis=1)
            radius = np.quantile(maximum, .95, method="linear")
        for new, old in pairs:
            i, j = names.index(new), names.index(old)
            delta = point[i] - point[j]
            diff = boot[:, i] - boot[:, j]
            lo, hi = np.quantile(diff, [.025, .975], method="linear")
            row = dict(sample=sample, block=str(block), new=new, old=old, delta=delta,
                       lo=lo, hi=hi, positive=np.mean(diff > 0),
                       win=wins[i] if is_grid else "", top3=top3[i] if is_grid else "",
                       sim_lo="", sim_hi="", p_family="")
            if is_grid and old == "k09":
                p = (1 + np.count_nonzero(maximum >= abs(delta))) / (DRAWS + 1)
                row.update(sim_lo=delta - radius, sim_hi=delta + radius, p_family=p)
            yield row


def omit_windows(sample, names, calendar, x):
    a, b = ("selected", "financial") if sample == "pre" else ("k06", "k09")
    i, j = names.index(a), names.index(b)
    for start in range(len(x) - 5):
        remaining = np.delete(x, np.s_[start:start + 6], axis=0)
        score = sharpe(remaining)
        order = sorted(range(len(names)), key=lambda col: (-score[col], col))
        yield dict(sample=sample, first=calendar[start], last=calendar[start + 5],
                   delta=score[i] - score[j], winner=names[order[0]], rank=order.index(i) + 1,
                   vs_legacy=score[i] - score[names.index("four_iv")] if sample == "pre" else "")


def check_evidence(src, evidence):
    gate = document(evidence, "gate.json")
    require(gate["outputs"] == hashes(evidence, "gate.json")
            and gate["manifest_hash"] == MANIFEST and gate["inputs"] == document(src, "freeze.json")
            and gate["resamples"] == DRAWS, "证据签名或抽样次数")
    require(gate["protocol"] == digest((HERE / "PROTOCOL.md").read_bytes())
            and gate["code"] == digest((HERE / "gate.py").read_bytes()), "方案或生成文件签名")
    checks = {"k6_converged": check_fits(src)}
    panels = samples(src)
    require(gate["sharpe"].keys() == panels.keys(), "夏普样本集合")
    boot, deleted, counts = [], [], {}
    for sample, (names, calendar, x) in panels.items():
        point = sharpe(x)
        scores = gate["sharpe"][sample]
        require(set(scores) == set(names), f"{sample} 方案集合")
        compare(scores, dict(zip(names, point)), sample)
        boot.extend(intervals(sample, names, x, point))
        omitted = list(omit_windows(sample, names, calendar, x))
        deleted.extend(omitted)
        counts[sample] = sum(int(r["delta"] > 0) for r in omitted)
        if sample == "pre":
            checks["early_direction"] = bool(point[0] > point[1])
        else:
            checks[sample + "_winner"] = names[np.argmax(point)] == "k06"
            checks[sample + "_robust"] = 2 * counts[sample] > len(omitted)

    compare_table(evidence, "bootstrap.csv", boot, ("sample", "block", "new", "old"))
    compare_table(evidence, "omit.csv", deleted, ("sample", "first", "last"))
    # 早期的删年沿用预登记的形成年，删六个月始终用实现月。
    _, calendar, x = panels["pre"]
    years = []
    formation_year = np.array([int(m[:4]) - int(m.endswith("-01")) for m in calendar])
    for year in range(2010, 2015):
        selected, financial, legacy = sharpe(x[formation_year != year])
        years.append(dict(omit_formation_year=str(year), vs_financial=selected - financial,
                          vs_legacy=selected - legacy))
    compare_table(evidence, "pre_omit_year.csv", years, ("omit_formation_year",))
    require(gate["wins_omit6"] == counts, "删窗胜数")
    require(gate["checks"].keys() == checks.keys()
            and all(gate["checks"][k] is v for k, v in checks.items()), "分项决定不符")
    eligible = all(checks.values())
    require(gate["eligible"] is eligible, "eligible 与独立复算不符")
    require(eligible, "未达到 K6 升级条件，不能签发升级审计")


def risk_history(src, out, old):
    history = ledger(src, "legs.csv")
    units = index_by((r for r in ledger(src, "standalone.csv") if r["spec"] == "selected"),
                     "month")
    calendar = months("2010-01", 191)
    require(len(history) == len(units) == 190, "风险史或单腿月账长度")
    current, prior = [], []
    for i, r in enumerate(history):
        month = calendar[i + 1]
        require(r["formation_date"][:7] == calendar[i], f"{month} 风险史形成月")
        unit = units[month,]
        compare(unit, dict(formation_date=r["formation_date"], ls_net=r["selected"]), month, atol=0)
        account(unit, 10)
        prior.append(dict(month=month, **{k: r[k] for k in LEGS}))
        current.append(dict(prior[-1], ipca=unit["ls_net"]))
    compare_table(old, "risk_history.csv", prior)
    compare_table(out, "risk_history.csv", current, atol=0)
    # 首个实现月 2015-02 使用 2012-02 至 2015-01，此后每半年重算。
    pnl = np.array([[r[k] for k in LEGS] for r in current])
    budgets = {}
    for i in range(60, len(current)):
        if (i - 60) % 6 == 0:
            vol = pnl[i - 36:i].std(axis=0, ddof=1)
            require(np.all(vol > 0) and np.isfinite(vol).all(), "风险预算波动率")
            inverse = 1 / vol
            weights = dict(zip(WEIGHTS, inverse / inverse.sum()))
        month = current[i]["month"]
        unit = units[month,]
        budgets[month] = dict(**weights, formation_date=unit["formation_date"],
                              rf=unit["rf"], mkt=unit["mkt"])
    return budgets


def performance(records, returns, scale):
    def growth(x):
        return math.expm1(math.fsum(math.log1p(v) for v in x) * 12 / len(x))

    rf = np.array([r["rf"] for r in records])
    market = np.array([r["mkt"] for r in records])
    excess, active = returns - rf, returns - market
    nav = np.cumprod(np.r_[1., 1 + returns])
    cagr, cash, benchmark = map(growth, (returns, rf, market))
    te = math.sqrt(12) * active.std(ddof=1)
    require(te > 0 and excess.std(ddof=1) > 0, "超额或主动风险为零")
    return dict(
        n=len(returns), sharpe=math.sqrt(12) * excess.mean() / excess.std(ddof=1),
        cagr=cagr, vol=math.sqrt(12) * returns.std(ddof=1),
        mdd=np.min(nav / np.maximum.accumulate(nav) - 1),
        rf_cagr=cash, market_cagr=benchmark, geo_rf=cagr - cash, geo_market=cagr - benchmark,
        excess_ann=12 * excess.mean(), te=te, ir=12 * active.mean() / te,
        **{key: scale * np.mean([r[key] for r in records])
           for key in ("turnover", "trade_cost", "borrow_fee")},
    )


def extract(monthly, arm, mode):
    table = []
    for r in monthly:
        if r["spec"] == arm and r["mode"] == mode:
            row = r.copy()
            require(row.pop("weight_wq40Q") == 0, "源月账 WQ40 预算非零")
            if arm == "selected":
                row["spec"] = SPEC
            table.append(row)
    return table


def check_release(src, evidence, out):
    info = document(out, "decision.json")
    expected = dict(
        date="2026-12-15", spec=SPEC, previous="four_iv", primary="v10", mode="fixed",
        cost_bp=10, stress_bp=20, sources=list(LEGS), ipca_k=6, features=18, ols_months=65,
        annual_inputs="DATA01_local_partial_S2", source_arm="selected", manifest_hash=MANIFEST,
        source_audit=SOURCE_AUDIT, gate_sha256=digest(evidence["gate.json"]),
        source_run="results/ipca_channels_20261215/run.py", outputs=hashes(out, "decision.json"),
    )
    for key, value in expected.items():
        require(info[key] == value, f"decision.json {key} 不符")
    require(info["s2_reproduction_verified"] is False
            and document(src, "financial.json")["s2_reproduction_verified"] is False,
            "财报修订范围不符")

    old = snapshot(LEGACY)
    prior = document(old, "decision.json")
    require(prior["spec"] == "four_iv" and prior["outputs"] == hashes(old, "decision.json"),
            "旧基准签名")
    monthly = ledger(src, "monthly.csv")
    compare_table(old, "current_monthly.csv", extract(monthly, "four_iv", "fixed"))
    budgets = risk_history(src, out, old)
    summary = index_by(ledger(src, "summary.csv"), "spec", "mode", "period", "portfolio")
    published = []
    for mode, name, bp in (("fixed", "current_monthly.csv", 10),
                           ("stress", "stress_monthly.csv", 20)):
        compare_table(out, name, extract(monthly, "selected", mode), atol=0)
        records = ledger(out, name)
        require([r["month"] for r in records] == list(budgets), f"{name} 实现月不连续")
        rebuilt = []
        for r in records:
            month = r["month"]
            compare(r, budgets[month], f"{name} {month}")
            require(abs(sum(r[key] for key in WEIGHTS) - 1) <= ABS_TOL, f"{month} 预算合计")
            rebuilt.append(account(r, bp))
        for portfolio, values, scale in zip(("v0", "v10"), np.array(rebuilt).T, (1., .9),
                                             strict=True):
            saved = summary["selected", mode, "full", portfolio]
            metrics = performance(records, values, scale)
            compare(saved, metrics, f"{mode} {portfolio} 全期汇总")
            if mode == "fixed":
                published.append(dict(saved, spec=SPEC, portfolio=portfolio.upper()))
    compare_table(out, "current_summary.csv", published, ("portfolio",), atol=0)


def verify():
    src = source_files()
    evidence = snapshot(HERE / "evidence")
    check_evidence(src, evidence)
    out = snapshot(HERE / "out")
    check_release(src, evidence, out)
    # 发布的是实际核对过的字节的摘要。复核期间替换文件也应拒绝。
    for folder, files in (("evidence", evidence), ("out", out)):
        require(snapshot(HERE / folder) == files, f"复核期间 {folder} 已变更")
    return dict(status="PASS", outputs=hashes(out), evidence=hashes(evidence))


def check_existing(target, report):
    require(target.is_file() and not target.is_symlink(), f"无效审计文件 {target}")
    archived = document({target.name: target.read_bytes()}, target.name)
    require(archived == report, "复核结果与已有 audit.json 不一致，拒绝覆盖")


def main():
    target = HERE / "audit.json"
    report = verify()
    if target.exists():
        check_existing(target, report)
        print(f"PASS {target}")
        return
    payload = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    handle = NamedTemporaryFile(dir=HERE, prefix=".audit-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            handle.write(payload)
        # 用同目录已写完的文件原子创建审计记录，避免覆盖并发生成的结果。
        try:
            target.hardlink_to(temporary)
        except FileExistsError:
            check_existing(target, report)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"PASS {target}")


if __name__ == "__main__":
    main()
