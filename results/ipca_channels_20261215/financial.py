"""重建 DATA01 年报输入和有据可查的 D04 S2 修正，返回插补前的特征。

研究依据为 origin/main 的 research/task01_task02。历史代码见下方版本与
CODE_MAP.csv。所有选择都以实际决策日为准，特征生成以后才由调用方插补。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import characteristics as ch


ROOT = Path(__file__).resolve().parents[2]
REVISION = "7de3c74ac2e12447b10511548fa6b6ee7f210808"
# Data 中的两份文件与 _legacy/_legacy/V1/Compustat 的副本逐字节相同。
# 时钟取自 V2 raw，哈希见其 _manifest.json。V1 raw 没有这两个日期列。
CLEAN = "Data/Compustat/clean/comp_funda.parquet"
LINK = "Data/Compustat/link.parquet"
TIMING = "_legacy/_legacy/V2/Compustat/raw/comp_funda.parquet"
INPUTS = {
    CLEAN: "62001667f636f72c49cb801aa2104b18d2998fe0dcd5cce53f84a6abc3645789",
    LINK: "34e2a45797a092b510516e10fc955763738d1a9491ff4a9ee68fbbcc78880d76",
    TIMING: "bf4d75937ed84d3f021b8ef73c81081fd1366be3cd82a3d4b909bc568b126eba",
}
# summaries/execution.json 的 historical 和 summaries/fact_test.json 的 sha256。
D04_MANIFEST = "0dd915907e4370b437c7fc0259ab9f792bc0233f71680bb063b597799c945c97"
FACT_SHA = "282e262d0f8a3dca8a1a1c41a64a54656ada38516a9a7ff3ac6baec64d9037bf"
KEY = ["gvkey", "datadate"]
FIELDS = ch.FUND_COLS[2:] + ch.EXT_FUND_COLS
LAG = "at ceq act che lct dlc txp csho ajex".split()
DAY = pd.Timedelta(days=1)
APPLE = ("001690", pd.Timestamp("2005-09-30"))
# ALPHA-D04-PUBLIC-PIT/facts.py 的 apple() 和 approved/d04b_events.py。
# 申报日、首个可用交易日、SEC accession、at 和 ni（百万美元）。
APPLE_EVENTS = (
    ("2005-12-01", "2005-12-02", "0001104659-05-058421", 11551, 1335),
    ("2006-08-04", "2006-08-07", "0001104659-06-051302", None, None),
    ("2006-12-29", "2007-01-03", "0001104659-06-084288", 11516, 1328),
)


def _checked(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path.name} 与冻结版本不符，实际 SHA-256 为 {actual}")
    return actual


def _key(frame):
    if frame[KEY].isna().any().any():
        raise ValueError("年报键缺失")
    frame["gvkey"] = frame["gvkey"].astype(str).str.zfill(6)
    frame["datadate"] = pd.to_datetime(frame.datadate).astype("datetime64[ns]")


def _clock(reports, timing):
    """annual_k9.reports_with_clock。先去相同记录，隔离冲突键的全部版本。"""
    _key(reports)
    _key(timing)
    reports[FIELDS] = reports[FIELDS].astype("float32")
    reports = reports.drop_duplicates()
    conflict = reports.duplicated(KEY, keep=False)
    reports = reports.loc[~conflict].sort_values(KEY).reset_index(drop=True)
    for name in ("pdate", "fdate"):
        date = pd.to_datetime(timing[name]).astype("datetime64[ns]")
        timing[name] = date.where(date.ge(timing.datadate))
    stamps = timing.groupby(KEY)[["pdate", "fdate"]].max()
    reports = reports.join(stamps, on=KEY, validate="1:1")
    floor = reports.datadate + pd.DateOffset(months=6)
    reports["avail"] = pd.concat([floor, reports.pdate, reports.fdate], axis=1).max(axis=1) + DAY
    return reports, {
        "annual_reports": len(reports),
        "conflicting_rows": int(conflict.sum()),
        "dates_after_six_month_proxy": int((reports.avail > floor + DAY).sum()),
        "no_pdate_or_fdate": int(reports[["pdate", "fdate"]].isna().all(axis=1).sum()),
    }


def _filings(reports, directory, sources):
    """只有原清单签认的逐键映射可扩展 F0。重新计算 F1 并核对两层时钟。"""
    manifest = directory / "D04_MANIFEST.json"
    path = directory / "D04_FILING_LINKS.parquet"
    if not (manifest.is_file() and path.is_file()):
        return {"applied": False, "missing": [p.name for p in (manifest, path) if not p.is_file()]}
    sources[manifest.name] = _checked(manifest, D04_MANIFEST)
    doc = json.loads(manifest.read_text(encoding="utf-8-sig"))
    sources[path.name] = _checked(path, doc["files"][path.name])
    if not set(INPUTS.values()).issubset(doc["inputs"].values()):
        raise ValueError("D04 与当前年报、链接或日期源不一致")
    rows = pd.read_parquet(path, columns=KEY + ["eligible", "filing", "avail", "F1"])
    _key(rows)
    if len(rows) != len(reports) or rows.eligible.isna().any():
        raise ValueError("D04 逐键申报时钟不完整")
    rows = reports[KEY].merge(rows, on=KEY, how="left", validate="1:1")
    filing = pd.to_datetime(rows.filing).where(rows.eligible.eq(True))
    if not (filing.notna().eq(rows.eligible).all() and reports.avail.eq(rows.avail).all()):
        raise ValueError("D04 申报键或 DATA01 时钟不一致")
    gate = pd.concat([reports.avail, filing + DAY], axis=1).max(axis=1)
    if not gate.eq(rows.F1).all():
        raise ValueError("重建的 F1 与冻结时钟不一致")
    later = int(gate.gt(reports.avail).sum())
    reports["avail"] = gate
    return {"applied": True, "eligible_reports": int(filing.notna().sum()), "later_reports": later}


def _annual_inputs(directory, sources):
    reports = pd.read_parquet(ROOT / CLEAN, columns=KEY + ["fyear"] + FIELDS)
    # 在 float32 转换前核对冻结金额。财年实际截止日为 9 月 24 日，
    # Compustat 的键是 9 月 30 日。禁止用股票代码或行号识别公司。
    original = reports.loc[
        reports.gvkey.astype(str).str.zfill(6).eq(APPLE[0])
        & pd.to_datetime(reports.datadate).eq(APPLE[1]), ["at", "ni"]
    ].drop_duplicates()
    if len(original) != 1 or not np.allclose(
        original.to_numpy(float)[0], APPLE_EVENTS[0][3:], rtol=0, atol=1e-9
    ):
        raise ValueError("苹果 2005 财年原始资产或净利润与核准的百万美元金额不符")
    timing = pd.read_parquet(ROOT / TIMING, columns=KEY + ["pdate", "fdate"])
    reports, stats = _clock(reports, timing)
    filing = _filings(reports, directory, sources)
    apple = reports.index[reports.gvkey.eq(APPLE[0]) & reports.datadate.eq(APPLE[1])].item()
    # 原始申报在六个月下限之前。作废和更正只改变字段，不能改变选报。
    if reports.at[apple, "avail"] <= pd.Timestamp(APPLE_EVENTS[0][0]):
        raise ValueError("苹果年报可用日早于原始申报的次日")
    reports["rid"] = reports.index
    prev = reports.groupby("gvkey", sort=False)
    reports["consecutive"] = reports.fyear.sub(prev.fyear.shift()).eq(1).fillna(False)
    reports["prior_avail"] = prev.avail.shift()
    reports["prior"] = prev.rid.shift().fillna(-1).astype("int64")

    link = pd.read_parquet(ROOT / LINK, columns=["gvkey", "permno", "linkdt", "linkenddt"])
    link["gvkey"] = link.gvkey.astype(str).str.zfill(6)
    for name in ("linkdt", "linkenddt"):
        link[name] = pd.to_datetime(link[name])
    mapped = reports[KEY + ["rid", "avail", "prior", "consecutive", "prior_avail"]].merge(
        link.drop_duplicates(), on="gvkey"
    )
    valid = ((mapped.linkdt.isna() | mapped.linkdt.le(mapped.datadate))
             & (mapped.linkenddt.isna() | mapped.linkenddt.ge(mapped.datadate)))
    mapped = mapped.loc[valid].sort_values("datadate")
    return reports[FIELDS], mapped, apple, stats, filing


def _select(mapped, market, date, counts):
    """链接区间描述报告期。末次报告日不能当作调仓日可知的终止日。"""
    live = mapped.loc[
        mapped.avail.le(date) & mapped.datadate.ge(date - 549 * DAY)
    ]
    live = live.loc[live.permno.isin(market.index)]
    multi = live.groupby("permno").gvkey.transform("nunique").gt(1)
    counts["ambiguous_security_months"] += int(live.loc[multi, "permno"].nunique())
    chosen = live.loc[~multi].drop_duplicates("permno", keep="last").set_index("permno")
    strict = live[live.linkenddt.isna() | live.linkenddt.ge(date)]
    unique = strict.groupby("permno").gvkey.transform("nunique").eq(1)
    other = strict[unique].drop_duplicates("permno",keep="last").set_index("permno").rid
    left,right = chosen.rid.align(other,join="outer",fill_value=-1)
    counts["decision_link_differences"] += int(left.ne(right).sum())
    valid_lag = chosen.consecutive & chosen.prior_avail.le(date)
    counts["current"] += len(chosen)
    counts["prior"] += int(valid_lag.sum())
    counts["prior_late"] += int((chosen.consecutive & chosen.prior_avail.gt(date)).sum())
    counts["prior_gap"] += int((chosen.prior.ge(0) & ~chosen.consecutive).sum())
    return chosen.rid, chosen.prior.where(valid_lag, -1)


def _features(m, lag, me):
    """复用 characteristics.py 的运算顺序和精度，含 DATA01 的权益修正。"""
    # 原版先改写 seq 并将 pstk 列设成整型 0，再执行原特征表达式。
    # 保留最后的类型提升，避免 bm 除以市值时提前舍入。
    fallback = m["seq"] - m["pstk"].fillna(0)
    be = (m["ceq"].fillna(fallback) + m["txditc"].fillna(0)).astype("float64")
    assets = m["at"].where(m["at"] > 0)
    prior = lag["at"].where(lag["at"] > 0)
    shares = m["csho"] * m["ajex"]
    prior_shares = lag["csho"] * lag["ajex"]
    delta = m[["act", "che", "lct", "dlc", "txp"]] - lag[["act", "che", "lct", "dlc", "txp"]]
    accr_bs = (delta.act - delta.che) - (delta.lct - delta.dlc - delta.txp) - m["dp"]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "bm": be.where(be > 0) / me.where(me > 0),
            "gp": (m["sale"] - m["cogs"]) / assets,
            "ag": assets / prior - 1.0,
            "accr": (m["ni"] - m["oancf"]) / assets,
            "lev": m["lt"] / assets,
            "ep": m["ib"] / me,
            "roe": m["ib"] / lag["ceq"].where(lag["ceq"] > 0),
            "roa": m["ib"] / prior,
            "cfo_at": m["oancf"] / assets,
            "ato": m["sale"] / assets,
            "pm": m["ib"] / m["sale"].where(m["sale"] > 0),
            "capx_at": m["capx"] / assets,
            "issuance": shares / prior_shares.where(prior_shares > 0) - 1.0,
            "accr_bs": accr_bs / prior,
            "rd_at": m["xrd"].fillna(0.0) / assets,
        }


def _overlay(current, prior, rid, lag, apple, date, me, universe, receipts):
    """S2 只对已入选的年报按决策日替换字段。有效期按下一个交易日开始。"""
    now, before = rid.eq(apple), lag.eq(apple)
    affected = now | before
    if not affected.any():
        return
    event = next((e for e in reversed(APPLE_EVENTS) if date >= pd.Timestamp(e[1])), None)
    if event is None or event == APPLE_EVENTS[0]:
        return
    # 局部重算用于记录本次事件实际改变了哪些原始单元，保留插补前的缺失。
    baseline = _features(current.loc[affected], prior.loc[affected], me.loc[affected])
    assets = np.float32(np.nan if event[3] is None else event[3])
    income = np.float32(np.nan if event[4] is None else event[4])
    current.loc[now, "at"] = assets
    current.loc[now, "ni"] = income
    prior.loc[before, "at"] = assets
    changed = _features(current.loc[affected], prior.loc[affected], me.loc[affected])
    diff = pd.DataFrame({
        name: old.isna().ne(changed[name].isna()) | (old - changed[name]).abs().gt(1e-12)
        for name, old in baseline.items()
    })
    candidates = diff.loc[universe.loc[date, diff.index].to_numpy(dtype=bool)]
    receipts.append({
        "date": date.date().isoformat(), "event": "void" if event[3] is None else "updated",
        "current": int(now.sum()), "prior": int(before.sum()),
        "raw_cells": int(diff.to_numpy().sum()), "features": diff.columns[diff.any()].tolist(),
        "universe_changed_rows": int(candidates.any(axis=1).sum()),
        "universe_changed_cells": int(candidates.to_numpy().sum()),
    })


def _events(directory, sources):
    """若有历史原件，再核对六个事件。缺件时只取两份源码共同限定的子集。"""
    path = directory / "D04_FACT_VINTAGES.parquet"
    if not path.is_file():
        return False
    sources[path.name] = _checked(path, FACT_SHA)
    rows = pd.read_parquet(path, columns=KEY + [
        "field", "event", "available", "filing", "accession", "currency", "usd_m", "D"
    ])
    _key(rows)
    apple = rows.loc[
        rows.gvkey.eq(APPLE[0]) & rows.datadate.eq(APPLE[1]) & rows.field.isin(["at", "ni"])
    ].set_index(["accession", "field"], verify_integrity=True)
    if len(apple) != 6:
        raise ValueError("苹果事件记录不完整")
    for event, kind in zip(APPLE_EVENTS, ("A", "void", "C")):
        filed, available, accession, *values = event
        for field, value, frozen in zip(("at", "ni"), values, APPLE_EVENTS[0][3:]):
            row = apple.loc[(accession, field), :]
            if not (row.event == kind and row.currency == "USD" and row.D == frozen
                    and pd.Timestamp(row.filing) == pd.Timestamp(filed)
                    and pd.Timestamp(row.available) == pd.Timestamp(available)
                    and (pd.isna(row.usd_m) if value is None else row.usd_m == value)):
                raise ValueError(f"苹果事件与冻结证据不符 {accession} {field}")
    return True


def _scope(filing, facts):
    scope = (
        "按 DATA01 重建年报特征。取报告期末加六个月、有效的 pdate 和 fdate 中最晚的一天，"
        "再等一个自然日。检查报告日的证券链接，排除超过 549 天和归属有歧义的报告。"
        "本地链接截止日是最后匹配的报告日，故不套用同事的决策日截止条件。"
        "上期分母须财年连续且已可用。仅用股东权益总额替代普通股权益时扣优先股。"
    )
    if filing["applied"]:
        scope += "已校验 D04 逐条映射，对核准申报再加申报次日限制。"
    else:
        scope += "缺少可核验的 D04 逐条申报映射，未执行全表 F1 迟报筛选，属于 S2 部分重建。"
    scope += (
        "苹果 2005 财年总资产和净利润自 2006 年 8 月 7 日起置缺，"
        "自 2007 年 1 月 3 日起采用更正值。上期总资产同步处理，ib 保留原值。"
    )
    if not facts:
        scope += "事件依据同事源码重建，未取得原始事件表。"
    return scope + "重述数据仍有前视风险，未验证与同事 S2 全面板逐值一致。"


def corrected(d, chars):
    """返回同序的 18 个原始月度矩阵和可直接写入 JSON 的证据及限制。"""
    dates, ids = d.rebal, d.close.columns
    if (not dates.is_unique or not dates.is_monotonic_increasing or not ids.is_unique
            or not dates.isin(d.close.index).all()
            or set(chars) != set(ch.PRICE_CHARS + ch.ALL_FUND_CHARS)
            or any(not x.index.equals(dates) or not x.columns.equals(ids)
                   for x in [d.univ, *chars.values()])):
        raise ValueError("特征或股票池与决策日、证券索引不一致")

    sources = {name: _checked(ROOT / name, digest) for name, digest in INPUTS.items()}
    directory = Path(os.environ.get("ALPHA_LOCAL", ROOT / ".local")) / "research/ALPHA-D04-PUBLIC-PIT"
    reports, mapped, apple, stats, filing = _annual_inputs(directory, sources)
    facts = _events(directory, sources)
    # 与 all_chars_ext 共用同一个入口，允许调用方复用已缓存的月末切片。
    # d.mcap 是滞后一日的 mvel1，不能充当报告选择和估值使用的当日 ME。
    equity = ch.crsp_monthend_me(decisions=dates)
    equity = equity.loc[equity.permno.isin(ids) & equity.date.isin(dates) & equity.ME.notna(),
                        ["date", "permno", "ME"]].sort_values(["date", "permno"])
    if equity.duplicated(["date", "permno"]).any() or not dates.isin(equity.date).all():
        raise ValueError("决策日市值键重复或整月缺失")
    # 校验实际使用的月度输入，避免为哈希再扫描全量日表。
    me_hash = hashlib.sha256(pd.util.hash_pandas_object(equity, index=False).to_numpy(
        dtype="<u8").tobytes()).hexdigest()
    counts = dict(ambiguous_security_months=0, current=0, prior=0, prior_late=0, prior_gap=0,
                  decision_link_differences=0)
    receipts = []
    arrays = {name: np.full((len(dates), len(ids)), np.nan,
                            dtype="float64" if name == "bm" else "float32")
              for name in ch.ALL_FUND_CHARS}
    lag_fields = reports[LAG]
    for date, group in equity.groupby("date", sort=False):
        me = group.set_index("permno")["ME"]
        rid, lag = _select(mapped, me, date, counts)
        if rid.empty:
            continue
        # 同一报告可映射到多类股票。行使用证券索引，避免按报告号错配各自市值。
        current = reports.reindex(rid.to_numpy()).set_axis(rid.index)
        prior = lag_fields.reindex(lag.to_numpy()).set_axis(rid.index)
        me = me.reindex(rid.index)
        _overlay(current, prior, rid, lag, apple, date, me, d.univ, receipts)
        row, cols = dates.get_loc(date), ids.get_indexer(rid.index)
        for name, series in _features(current, prior, me).items():
            arrays[name][row, cols] = series.to_numpy()

    result = {}
    changes = {}
    universe = d.univ.to_numpy(dtype=bool)
    for name, frame in chars.items():
        if name in ch.PRICE_CHARS:
            result[name] = frame.copy(deep=True)
            continue
        values = arrays[name]
        result[name] = pd.DataFrame(values, index=frame.index, columns=frame.columns, copy=False)
        old, new = frame.to_numpy()[universe], values[universe]
        lost = np.isnan(new) & ~np.isnan(old)
        gained = np.isnan(old) & ~np.isnan(new)
        changes[name] = dict(to_missing=int(lost.sum()), from_missing=int(gained.sum()),
                             changed_value=int((np.abs(old - new) > 1e-12).sum()))
    # 这是插补前股票池的统计。训练有效行还受价格特征、收益标签和结算日期约束。
    early = [r for r in receipts if "2001-07" <= r["date"] <= "2006-11-30"]
    limits = ["V1 年报含事后重述，缺少供应商历史快照和真实接收时刻。",
              "本地日期取自 V2 原始年报。未逐值核验同事的 GA03 全面板和训练输入。"]
    if not filing["applied"]:
        limits.append("缺少经原清单核验的 F1，不能从同事汇总的 83 个训练股票月反推迟报键。")
    if not facts:
        limits.append("苹果两字段由 facts.py 和核准事件脚本重建，原始 93 行事件表未核验。")
    return result, {
        "scope": _scope(filing, facts), "limitations": limits, "s2_reproduction_verified": False,
        "reference": {
            "commit": REVISION, "path": "research/task01_task02/history_src/.local/research",
            "code": ["ALPHA-DATA-01/annual_k9.py", "ALPHA-D04-PUBLIC-PIT/local.py",
                     "ALPHA-D04-PUBLIC-PIT/timing.py", "ALPHA-D04-PUBLIC-PIT/facts.py",
                     "ALPHA-D04-SHADOW-REFIT/inputs.py",
                     "ALPHA-D04-SHADOW-REFIT/approved/d04b_events.py"],
            "expected_manifest_sha256": D04_MANIFEST, "expected_facts_sha256": FACT_SHA,
        },
        "sources": sources, "source_hash_algorithm": "SHA-256",
        "d04_location": "ALPHA_LOCAL/research/ALPHA-D04-PUBLIC-PIT (default .local/research/ALPHA-D04-PUBLIC-PIT)",
        "market": {"source": "data_loader.crsp_monthend_me, Data/crsp_clean_daily.parquet",
                   "fields": ["date", "permno", "ME"], "rows": len(equity),
                   "sorted_pandas_row_hashes_sha256": me_hash, "pandas": pd.__version__},
        "clock": stats, "filing": filing, "selection_all_columns": counts,
        "apple": {"gvkey": APPLE[0], "datadate": APPLE[1].date().isoformat(),
                  "facts_file_verified": facts, "events": [
                      dict(filing=f, available=a, accession=k, at=at, ni=ni)
                      for f, a, k, at, ni in APPLE_EVENTS],
                  "training_window_universe_before_imputation": {
                      "changed_rows": sum(r["universe_changed_rows"] for r in early),
                      "changed_cells": sum(r["universe_changed_cells"] for r in early),
                  },
                  "overlay_all_columns": receipts},
        "raw_universe_changes_vs_original": changes,
    }
