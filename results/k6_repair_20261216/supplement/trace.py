"""在 run.py 发布后单独复核 V0 10bp。只写本地逐券表与本目录汇总。"""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT / "results/current_audit_20261216"
OUT = HERE.parent / "out"
LOCAL = ROOT / "output/k6_repair_20261216"
CUT = pd.Timestamp("2025-11-28")
KEY = ["date", "permno"]
WEIGHTS = ["core_weight", "weight_ibes", "weight_wq40Q", "weight_neissQ", "weight_ipca"]
PINS = {
    OLD / "out/manifest.json": "aa8fd391f4ef097a969d66fa396d74e20bf3266f1a186a82a376f98a36e41af0",
    OLD / "gaps.json": "3824cb543f585929f7b2d0754aee54c9dd9e1ef9ef9ef947e67d9278a43a4b1b",
    OLD / "lifecycle.json": "817fbad4547e870dc9b7cfe37d8b34c4b8cfed15e58c0e4b658df1ec1eaf7acf",
    LOCAL / "freeze.json": "f6db01110e49f9dfdcc8f24ee96f7a39fe47ff34ab12f0cc7af17242a30c292a",
    LOCAL / "orders.json": "e44b723da06ddd29e30933f8fce794fc0f50349b80dc0e9c8e743411df0c1c96",
}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    need(sha(path) == expected, f"签名不符 {path.name}")


def doc(path):
    return json.loads(path.read_bytes())


def inputs():
    manifest = OUT / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("请等 run.py 发布完整的 out 归档后再复核")
    digest = sha(manifest)
    run = doc(manifest)
    if (OUT / "audit.json").exists():
        audit = doc(OUT / "audit.json")
        need(audit["status"] == "PASS" and audit["manifest_hash"] == digest, "本轮审计签名")
    for path, expected in PINS.items():
        checked(path, expected)
    old = doc(OLD / "lifecycle.json")
    need(old["manifest"] == PINS[OLD / "out/manifest.json"], "旧版归档")
    checked(OLD / "supplement/gaps.py", old["script"])
    checked(ROOT / "ipca_portfolio.py", doc(OLD / "out/manifest.json")["sources"]["ipca_portfolio.py"])
    for path in (OLD / "out/manifest.json", LOCAL / "freeze.json", LOCAL / "orders.json",
                 HERE.parent / "run.py"):
        checked(path, run["sources"][path.relative_to(ROOT).as_posix()])
    for name in ("monthly.csv", "lifecycle.json"):
        checked(OUT / name, run["outputs"][name])
    life = doc(OUT / "lifecycle.json")
    orders = doc(LOCAL / "orders.json")
    need(orders["freeze"] == PINS[LOCAL / "freeze.json"]
         and orders["target"] == run["local_cache_sha256"], "订单版本")
    frozen = doc(LOCAL / "freeze.json")["outputs"]
    hashes = {name: frozen[name] for name in ("event_keys.parquet", "axes.npz", "ordinary.npy", "valid.npy")}
    hashes.update({"orders.npz": orders["target"], "missing.parquet": life["missing_hash"],
                   "held_events.parquet": life["events_hash"]})
    for name, expected in hashes.items():
        checked(LOCAL / name, expected)
    return life, dict(manifest=digest, old_manifest=old["manifest"], gaps_script=old["script"],
                      freeze=orders["freeze"], local=hashes, script=sha(Path(__file__)))


def old_positions():
    # gaps.main 在回调前已验证两份缓存、日行情、月账、桥表和冻结缺口汇总。
    # 用专属异常结束调用，永远不进入其打印和创建 lifecycle.json 的分支。
    from results.current_audit_20261216.supplement import gaps

    class Captured(Exception):
        pass

    def capture(cols, held, x, days, end):
        need(held.sum() == 25 and (end[held] >= 0).all(), "旧版期末持仓")
        need(days[days < "2025-12-01"][-1] == CUT, "旧版截止日")
        frame = pd.DataFrame(dict(permno=cols[held], old_amount=x[held],
                                  last_return=days[end[held]])).set_index("permno", verify_integrity=True)
        raise Captured(frame)

    need(Path(gaps.__file__).resolve() == OLD / "supplement/gaps.py", "旧版程序路径")
    with patch.object(gaps, "lifecycle", capture):
        try:
            gaps.main()
        except Captured as result:
            return result.args[0].sort_index()
    raise RuntimeError("未取得旧版持仓")


def evidence(life):
    def read(name):
        frame = pd.read_parquet(LOCAL / (name + ".parquet"))
        frame["date"] = pd.to_datetime(frame.date).astype("datetime64[ns]")
        need(frame[KEY].notna().all().all(), name)
        return frame.set_index(KEY, verify_integrity=True).sort_index()

    events, missing, held = map(read, ("event_keys", "missing", "held_events"))
    need(len(missing) == life["missing"] and len(held) == life["events"]
         and missing.index.get_level_values("permno").nunique() == life["securities"]
         and held.source.value_counts().to_dict() == life["sources"], "本轮证券日汇总")
    for frame in (missing, held):
        dates = frame.index.get_level_values("date")
        need((dates > "2015-02-02").all() and (dates <= CUT).all()
             and np.isfinite(frame.amount).all() and frame.amount.ne(0).all(), "本轮持仓记录")
    need(events.source.notna().all() and not np.isinf(events.value).any()
         and missing.index.intersection(events.index).empty, "事件与缺收益重叠或事件字段异常")
    pd.testing.assert_frame_equal(held[events.columns], events.loc[held.index],
                                  check_dtype=False, check_exact=True)
    monthly = pd.read_csv(OUT / "monthly.csv", float_precision="round_trip")
    book = monthly[(monthly.spec == "four_iv_k6_r1") & (monthly["mode"] == "fixed")]
    need(book.month.tolist() == pd.period_range("2015-02", "2025-11", freq="M").astype(str).tolist()
         and book.v0.gt(-1).all() and np.isfinite(book[WEIGHTS + ["v0"]]).all().all(), "本轮月账")
    tail = missing.loc[missing.index.get_level_values("date") == CUT]
    amounts = tail.amount / (1 + book.v0.iloc[-1])
    need(len(tail) == life["end"] and tail.age.ge(252).sum() == life["over252"], "期末缺价数量")
    np.testing.assert_allclose([amounts.clip(lower=0).sum(), -amounts.clip(upper=0).sum()],
                               [life["long"], life["short"]], rtol=0, atol=1e-12)
    return events, missing, held, book


def inventory(ids, book, events, missing, held):
    """重建旧 25 券的新版库存，核对逐日交集，识别回放中的调仓平仓日。"""
    with np.load(LOCAL / "axes.npz", allow_pickle=False) as axes:
        calendar = pd.DatetimeIndex(axes["days"]).as_unit("ns")
        cols = pd.Index(axes["cols"])
        formed = pd.DatetimeIndex(axes["dates"][-132:-2])
    ix = cols.get_indexer(ids)
    need((ix >= 0).all() and calendar.is_unique and calendar.is_monotonic_increasing
         and (formed == pd.DatetimeIndex(book.formation_date)).all(), "日期或证券轴")
    fills = calendar.get_indexer(formed) + 1
    need((fills > 0).all() and calendar[fills[0]] == pd.Timestamp("2015-02-02")
         and (calendar[fills].to_period("M") == formed.to_period("M") + 1).all(), "成交日")
    span = slice(fills[0], calendar.get_loc(CUT) + 1)
    days = calendar[span]
    shape = len(days), len(ids)

    def subset(name):
        tape = np.load(LOCAL / name, mmap_mode="r", allow_pickle=False)
        need(tape.shape == (len(calendar), len(cols)), name)
        return tape[span, ix]

    valid, ordinary = subset("valid.npy"), subset("ordinary.npy")
    with np.load(LOCAL / "orders.npz", allow_pickle=False) as bundle:
        panel = bundle["panel"]
        need(panel.shape == (190, 5, len(cols) + 1), "订单轴")
        targets = np.stack([(w @ p)[ix] for w, p in zip(book[WEIGHTS].to_numpy(float),
                                                        panel[60:], strict=True)])
    hit = np.zeros(shape, bool)
    dates, names = events.index.get_level_values("date"), events.index.get_level_values("permno")
    use = names.isin(ids) & (dates >= days[0]) & (dates <= CUT)
    rows = days.get_indexer(dates[use])
    need((rows >= 0).all(), "事件不在交易日历内")
    hit[rows, ids.get_indexer(names[use])] = True
    need(not (hit & valid).any(), "事件当日可成交")

    # 月初首日旧持仓按上月 V0 归一后记录当日名义，再计收益及收盘交易。事件日退出，
    # 即使金额未知也不再是普通缺价日。普通收益为 -1 也会令名义归零。
    before = np.zeros(shape)
    closed = np.zeros(shape, bool)
    pos = np.zeros(len(ids))
    nav = 1 + book.v0.to_numpy(float)
    rebalance = {k: i for i, k in enumerate(fills - fills[0])}
    growth = 1 + np.nan_to_num(ordinary)
    for k in range(len(days)):
        if k in rebalance and rebalance[k]:
            pos /= nav[rebalance[k] - 1]
        before[k] = pos
        pos *= growth[k]
        pos[hit[k]] = 0
        if k in rebalance:
            i = rebalance[k]
            closed[k] = valid[k] & (pos != 0) & (targets[i] == 0)
            pos = np.where(valid[k], targets[i], pos)

    gap = np.isnan(ordinary) & ~hit & (before != 0)
    vanished = (before[:-1] != 0) & (before[1:] == 0)
    need((closed | hit | (ordinary == -1))[:-1][vanished].all(), "存在无法解释的库存退出")
    for mask, actual in ((gap, missing), (hit & (before != 0), held)):
        r, c = np.nonzero(mask)
        keys = pd.MultiIndex.from_arrays([days[r], ids[c]], names=KEY)
        actual = actual.loc[actual.index.get_level_values("permno").isin(ids)]
        need(len(actual) == len(keys) and keys.isin(actual.index).all(), "逐券持仓日期交集")
        np.testing.assert_allclose(before[r, c], actual.reindex(keys).amount, rtol=0, atol=1e-12)
    return days, before, closed, hit, pos / nav[-1]


def trace(old, events, missing, held, book):
    days, before, closed, hit, end = inventory(old.index, book, events, missing, held)
    records = []
    for j, (permno, row) in enumerate(old.iterrows()):
        def by_id(frame):
            return frame.loc[frame.index.get_level_values("permno") == permno].droplevel("permno")

        all_keys, gaps, exits = map(by_id, (events, missing, held))
        # 沿用旧 lifecycle 的闭区间。更早的同券事件不能解释末段缺口。
        earlier = all_keys.index < row.last_return
        relevant = all_keys.loc[(~earlier) & (all_keys.index <= CUT)]
        history = []
        for day, event in relevant.iterrows():
            k = days.get_loc(day)
            prior = np.flatnonzero(before[:k, j])
            last = int(prior[-1]) if len(prior) else None
            if day in exits.index:
                state = "持仓遇事件"
            elif last is None:
                state = "此前未持仓"
            elif closed[last, j]:
                state = "退市前已平"
            elif hit[last, j]:
                state = "此前事件退出"
            else:
                state = "普通收益为负100%后名义归零"
            price = ("未定价" if pd.isna(event.value) else
                     "估算" if event.source == "same_day_reference_imputation" else "有收益值")
            history.append(dict(date=str(day.date()), source=event.source, pricing=price,
                                value=None if pd.isna(event.value) else float(event.value),
                                state=state, amount=float(before[k, j]),
                                prior_exit=str(days[last].date()) if last is not None and day not in exits.index else None))

        first = history[0] if history else {}
        on_book = relevant.index.isin(exits.index)
        still = CUT in gaps.index
        records.append(dict(
            permno=permno, old_amount=row.old_amount, old_last_return=row.last_return,
            prior_keys=int(earlier.sum()), event_count=len(relevant),
            first_event=first.get("date"), first_source=first.get("source"),
            first_pricing=first.get("pricing"), first_state=first.get("state", "区间无事件"),
            first_prior_exit=first.get("prior_exit"), held_events=int(on_book.sum()),
            unpriced_events=int(relevant.value.isna().sum()),
            held_unpriced=int(relevant.value[on_book].isna().sum()),
            held_imputed=int(relevant.source[on_book].eq("same_day_reference_imputation").sum()),
            prior_held_events=int((exits.index < row.last_return).sum()),
            missing_days=len(gaps), missing_after_last=int((gaps.index > row.last_return).sum()),
            first_missing=gaps.index.min(), last_missing=gaps.index.max(),
            still_missing=still, age_at_cut=int(gaps.at[CUT, "age"]) if still else 0,
            new_end_amount=end[j], events=json.dumps(history, ensure_ascii=False, allow_nan=False)))
    return pd.DataFrame(records)


def summary(detail, life):
    d = detail
    event = d.event_count.gt(0)
    held = d.held_events.gt(0)
    still = d.still_missing

    def exposure(mask):
        amount = d.old_amount[mask]
        return dict(n=len(amount), old_long=float(amount.clip(lower=0).sum()),
                    old_short=float(-amount.clip(upper=0).sum()), old_gross=float(amount.abs().sum()))

    groups = {
        "旧版期末缺价": d.permno.notna(),
        "截至期末有事件键": event | d.prior_keys.gt(0),
        "新版全窗有持仓事件": held | d.prior_held_events.gt(0),
        "区间有事件": event,
        "区间有未定价事件": d.unpriced_events.gt(0),
        "持仓遇事件": held,
        "持仓遇未定价事件": d.held_unpriced.gt(0),
        "持仓遇估算事件": d.held_imputed.gt(0),
        "首个事件前已平": d.first_state.eq("退市前已平"),
        "区间无事件": ~event,
        "截至期末从无事件键": ~event & d.prior_keys.eq(0),
        "仅有早期事件": ~event & d.prior_keys.gt(0),
        "新版曾缺收益": d.missing_days.gt(0),
        "新版期末仍缺价": still,
        "区间无事件且仍缺价": ~event & still,
        "区间有事件且仍缺价": event & still,
    }
    return dict(
        scope="V0 单边10bp，区间从旧版最后有限收益日到2025-11-28，含首尾。交集可重叠，事件退出不证明已交割。",
        first_event_states=d.first_state.value_counts().to_dict(),
        first_event_pricing=d.first_pricing.value_counts().to_dict(),
        first_event_sources=d.first_source.value_counts().to_dict(),
        intersections={name: exposure(mask) for name, mask in groups.items()},
        counts=dict(event_rows=int(d.event_count.sum()), held_event_rows=int(d.held_events.sum()),
                    earlier_held_event_rows=int(d.prior_held_events.sum()),
                    missing_days=int(d.missing_days.sum()), missing_after_last=int(d.missing_after_last.sum()),
                    new_end_total=life["end"], new_end_outside_old=life["end"] - int(still.sum()),
                    new_end_overlap_gross=float(d.new_end_amount[still].abs().sum())))


def save(path, payload):
    if path.exists():
        need(path.read_bytes() == payload, f"已有文件不同，保留原件 {path.name}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def main():
    life, signatures = inputs()
    tables = evidence(life)
    detail = trace(old_positions(), *tables)
    report = summary(detail, life)
    csv = detail.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n").encode("utf-8-sig")
    report.update(sha256=signatures, detail_sha256=hashlib.sha256(csv).hexdigest())
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    checked(OUT / "manifest.json", signatures["manifest"])
    save(LOCAL / "trace.csv", csv)
    save(HERE / "trace.json", payload.encode("utf8"))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    main()
