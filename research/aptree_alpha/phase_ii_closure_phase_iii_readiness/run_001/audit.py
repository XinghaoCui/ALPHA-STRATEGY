"""Frozen P03 attribution and prospective planning from saved research evidence."""
import hashlib
from io import StringIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "ALPHA-STRATEGY"
P03 = ROOT / "results/fiveleg_improvement_20261201"
APROOT = ROOT / "results/aptree_alpha_20261204"
AP = APROOT / "phase_04_10_l10/run_002"
FRENCH = APROOT / "phase_01_04/run_001"
R = SOURCE / "results/portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
RS = SOURCE / "research/portfolio_ipca_alpha/phase6_2_replay"
AR = "stage1_attribution/"
BR = "phase3_readiness/"
LEGS = ["core", "small", "wq40Q", "neissQ", "ipca"]
TOL = 1e-10

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def output(name, table):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        buffer = StringIO()
        table.to_csv(buffer, index=False, lineterminator="\n")
        if buffer.getvalue() != path.read_text(encoding="utf-8"):
            raise ValueError(f"Previously written result differs: {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as f:
        table.to_csv(f, index=False)

def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0)

def period(s):
    return pd.to_datetime(s, format="mixed").dt.to_period("M")

def dated(p, key="formation_date"):
    t = pd.read_csv(p).rename(columns={"Unnamed: 0":key})
    t[key] = pd.to_datetime(t[key], format="mixed")
    return t.set_index(key, verify_integrity=True).sort_index()

def sources():
    replay = json.loads((R/"reproducibility_manifest.json").read_text(encoding="utf-8"))
    pinned = {R/x["path"]: x["sha256"] for x in replay["outputs"]}
    pinned.update({RS/name: h for name, h in replay["scripts"].items()})
    stage = ROOT/"research/aptree_alpha/phase_ii_inference/stage2_alpha_stability/run_001"
    for x in pd.read_csv(stage/"00_input_audit/INPUT_HASH_AUDIT.csv").itertuples():
        pinned[Path(x.path)] = x.sha256
    pinned[AP/"BENCHMARK_FREEZE_MANIFEST.json"] = "42d175e7dc770757a8b438bfe18b740fe5bb4612e0fc75352a110e9bbab44107"
    metadata = []
    def add(p, role, date="", keys=(), notes=""):
        actual = sha(p)
        if p in pinned and actual != pinned[p]:
            raise ValueError(f"Fingerprint mismatch: {p}")
        row = dict(path=str(p), sha256=actual, bytes=p.stat().st_size, role=role,
                   historical_hash_match=actual == pinned[p] if p in pinned else None,
                   keys="|".join(keys), notes=notes)
        if p.suffix == ".csv" or (p.suffix == ".parquet" and p.name != "marked_positions_component_books.parquet"):
            table = pd.read_csv(p) if p.suffix == ".csv" else pd.read_parquet(p)
            if p.name == "core_scaling_and_hedge.csv":
                table = table.rename(columns={"Unnamed: 0":"formation_date"})
            row.update(rows=len(table), schema="|".join(f"{k}:{v}" for k,v in table.dtypes.items()),
                       missing_cells=int(table.isna().sum().sum()), missing_by_field=json.dumps(table.isna().sum().to_dict()),
                       duplicate_key_rows=int(table.duplicated(list(keys),keep=False).sum()) if keys else None)
            for col in date.split("|"):
                if col:
                    d = pd.to_datetime(table[col], format="mixed", errors="coerce")
                    row.update({col+"_first":str(d.min()), col+"_last":str(d.max())})
        elif p.suffix == ".parquet":
            file = pq.ParquetFile(p)
            row.update(rows=file.metadata.num_rows, schema="|".join(f"{x.name}:{x.type}" for x in file.schema_arrow),
                       notes=notes+" Particular last-session groups audited by security in order reconstruction. Large full-file key/null scan outside required calculation.")
            for col in date.split("|"):
                j = file.schema_arrow.names.index(col)
                stats = [file.metadata.row_group(i).column(j).statistics for i in range(file.num_row_groups)]
                row.update({col+"_first":str(min(s.min for s in stats if s.has_min_max)),
                            col+"_last":str(max(s.max for s in stats if s.has_min_max))})
        metadata.append(row)
    for cap in ("pb", "regt"):
        add(P03/f"p03_{cap}/p03_ledger_monthly.csv", "frozen capital", "formation_date|realized_month", ("realized_month",))
        add(P03/f"p03_{cap}/p03_config.json", "frozen capital parameters")
        for name in ("p03_ledger_monthly.csv","p03_config.json"):
            p = SOURCE/"results"/P03.name/f"p03_{cap}"/name
            ap = P03/f"p03_{cap}"/name
            pinned[p] = pinned[ap]
            add(p, "source project duplicate", "formation_date|realized_month" if p.suffix==".csv" else "",
                ("realized_month",) if p.suffix==".csv" else ())
    profiles = {
        "04_executed_positions.parquet": ("book_formation_date|execution_date", ("leg","book_formation_date","execution_date","permno"), "simulated sleeve instruction changes and marks"),
        "05_daily_portfolio_ledger.parquet": ("book_formation_date|value_date", ("book_formation_date","value_date","leg","component"), "sleeve daily stock P&L"),
        "combined_session_orders.parquet": ("formation_date|execution_date", ("formation_date","execution_date","clock","security_id"), "modeled parent orders"),
        "executed_leg_opening_capital_weights.parquet": ("formation_date|execution_date", ("formation_date","leg","clock","security_id"), "opening funded sleeve positions"),
        "marked_positions_component_books.parquet": ("book_formation_date|session_start|session_end", (), "modeled daily position path"),
        "daily_trading_nav_bridge.parquet": ("value_date", ("value_date",), "daily independent control for market hedge, carry and trading cost"),
        "replayed_capital_weights.csv": ("formation_date", ("formation_date",), "frozen dynamic weights replay"),
        "core_scaling_and_hedge.csv": ("formation_date", ("formation_date",), "Core leverage and hedge"),
        "daily_capture_monthly_gross_validation.csv": ("formation_date", ("formation_date","leg"), "standalone gross control"),
        "monthly_replayed_capital.csv": ("formation_date|realized_month", ("formation_date",), "replayed capital controls"),
        "mapping_coverage.csv": ("formation_date", ("formation_date","leg","side"), "external Panel A mapping summary"),
        "06_monthly_reconciliation.csv": ("formation_date", ("formation_date","source","metric","affected_leg"), "prior replay checks"),
    }
    for name, (date, keys, role) in profiles.items():
        add(R/name, role, date, keys)
    for root in (ROOT,SOURCE):
        add(root/"results/ipca_full_ols_holdings_20100101.csv","published frozen IPCA sleeve formation targets",
            "date",("date","permno"),"historical target_weight used; end_weight ignored")
    data_manifest = APROOT/"phase_04_06b/run_001/DATA_SOURCE_MANIFEST_V2.json"
    pinned[data_manifest] = json.loads((AP/"BENCHMARK_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))["sources_manifest_sha256"]
    add(data_manifest,"frozen AP vendor path and fingerprints")
    add(P03/"reconciliation.csv","P01 standalone and combined controls","date",("level","leg","date"))
    for name in ("exp_combo_methods.py","holdings_ledger.py","cost_model.py", "overnight_smallcap_leg.py"):
        add(ROOT/name, "historical source")
        add(SOURCE/name, "source project implementation")
    for name in ("p03_capital_ledger.py","p01_baseline.py"):
        add(P03/name,"historical capital/bridge source")
        add(SOURCE/"results"/P03.name/name,"source project capital/bridge code")
    for name in ("derive.py","session_orders.py","trading_bridge.py","replay.py"):
        add(RS/name,"saved replay lineage")
    for name in ("reproducibility_manifest.json","replay_input.json","09_mapping_coverage_report.md","PHASE6_2_FINAL_REPORT.md"):
        add(R/name,"replay provenance")
    add(AP/"BENCHMARK_FREEZE_MANIFEST.json","Canonical L10 locked inputs")
    add(AP/"FROZEN_AP_TEST_SERIES.csv","frozen AP series","realized_month",("realized_month",))
    add(FRENCH/"ff6_monthly.csv","frozen official factors","realized_month",("realized_month",))
    for name in ("FORMAL_ALPHA.csv","FORMAL_BETAS.csv","CANONICAL_L10_METHOD.md","HELD_OUT_SCORING_MANIFEST.json","CROSS_SECTION_MANIFEST.json"):
        add(AP/name,"historical benchmark/inference evidence")
    add(FRENCH/"official_ff6_provenance.json","historical official vintage")
    for name, digest in json.loads((AP/"BENCHMARK_FREEZE_MANIFEST.json").read_text(encoding="utf-8"))["code_sha256"].items():
        p = ROOT/"research/aptree_alpha"/name
        pinned[p] = digest
        add(p, "frozen AP scorer lineage")
    for name in ("pilot.py","daily_production_pilot.py","canonical_real_validation.py"):
        add(ROOT/"research/aptree_alpha"/name, "AP extension dependencies")
    for name in ("01_bootstrap/BOOTSTRAP_ALPHA_DISTRIBUTIONS.csv","02_rolling_alpha/ROLLING_60M_ALPHA.csv","reports/PHASE_REPORT.md"):
        add(stage/name, "preserved Stage 2 output")
    return pd.DataFrame(metadata)

def reconstruct_orders(pb, weights, core):
    opening = pd.read_parquet(R/"executed_leg_opening_capital_weights.parquet")
    keys = ["formation_date","execution_date","clock","security_id"]
    groupkeys = ["leg","clock","security_id"]
    assert not opening.duplicated(["formation_date",*groupkeys]).any()
    ends = {}
    f = pq.ParquetFile(R/"marked_positions_component_books.parquet")
    ix = {c:f.schema_arrow.names.index(c) for c in ("book_formation_date","leg","session_start")}
    last = {}
    for i in range(f.num_row_groups):
        rg = f.metadata.row_group(i)
        t, leg, date = [rg.column(ix[c]).statistics.min for c in ix]
        if t in pb.index:
            last[t,leg] = max(last.get((t,leg),(date,i)),(date,i))
    assert len(last) == len(pb)*len(LEGS)
    for (t,leg), (_,i) in last.items():
        e = f.read_row_group(i, columns=["permno","clock","end_mark_dollars"]).to_pandas()
        assert e.permno.is_unique and e.clock.nunique() == 1
        value = e.end_mark_dollars.to_numpy()*weights.loc[t,leg]
        names = e.permno.astype(str).tolist()
        if leg == "core":
            value *= core.loc[t,"leverage"]
            value = np.r_[value,-weights.loc[t,leg]*core.loc[t,"leverage"]*core.loc[t,"beta"]*(1+core.loc[t,"market"])]
            names.append("index_future")
        ends.setdefault(t,[]).append(pd.Series(value,index=pd.MultiIndex.from_product(
            [[leg],[e.clock.iloc[0]],names],names=groupkeys)))
    prev = pd.Series(dtype=float,index=pd.MultiIndex.from_arrays([[],[],[]],names=groupkeys))
    children = []
    for t,o in opening.groupby("formation_date"):
        now = o.set_index(groupkeys).capital_share
        delta = now.subtract(prev,fill_value=0).rename("delta").reset_index()
        d = o.groupby("clock").execution_date.first()
        assert o.groupby("clock").execution_date.nunique().max() == 1
        delta["formation_date"] = t
        delta["execution_date"] = delta.clock.map(d)
        assert delta.execution_date.notna().all()
        children.append(delta[delta.delta.ne(0)])
        prev = pd.concat(ends[t])/(1+pb.loc[t,"ls_net"])
    child = pd.concat(children,ignore_index=True)
    g = child.groupby(keys)
    parent = g.delta.agg(net="sum", child_count="count")
    parent["child_gross"] = g.delta.agg(lambda s: float(s.abs().sum()))
    saved = pd.read_parquet(R/"combined_session_orders.parquet").set_index(keys,verify_integrity=True)
    aligned = saved.join(parent,how="outer")
    assert aligned.modeled_order_cost.notna().all()
    close(aligned.net.fillna(0),aligned.net_order_capital_weight)
    close(aligned.modeled_order_cost, .001*aligned.net_order_capital_weight.abs())
    aligned["child_count"] = aligned.child_count.fillna(0).astype(int)
    aligned["internal_cross_notional"] = (aligned.child_gross.fillna(0)-aligned.net_order_capital_weight.abs()).clip(lower=0)/2
    aligned["counterfactual_no_netting_cost"] = .001*aligned.child_gross.fillna(0)
    aligned["netting_benefit"] = aligned.counterfactual_no_netting_cost-aligned.modeled_order_cost
    one = child.merge(aligned[["child_count","modeled_order_cost"]].reset_index(),on=keys,validate="many_to_one")
    direct = one[one.child_count.eq(1)].groupby(["formation_date","leg"]).modeled_order_cost.sum()
    aligned["direct_cost"] = aligned.modeled_order_cost.where(aligned.child_count.eq(1),0.)
    aligned["shared_cost"] = aligned.modeled_order_cost.where(aligned.child_count.gt(1),0.)
    assert aligned.loc[aligned.child_count.eq(0),"modeled_order_cost"].abs().max() < TOL
    aligned["shared_parent"] = aligned.child_count.gt(1)
    aligned["direct_parent"] = aligned.child_count.eq(1)
    fields = ["direct_cost","shared_cost","modeled_order_cost","counterfactual_no_netting_cost",
              "internal_cross_notional","netting_benefit","shared_parent","direct_parent"]
    orders = aligned[fields].groupby(level=["formation_date","execution_date","clock"]).sum().reset_index()
    control = pd.read_csv(R/"session_cost_reconciliation.csv").set_index("formation_date")
    close(orders.groupby("formation_date").modeled_order_cost.sum(),control.frozen_P01_order_and_internal_cost)
    return opening, direct, orders, child

def attribution():
    ledger = {c:dated(P03/f"p03_{c}/p03_ledger_monthly.csv") for c in ("pb","regt")}
    pb = ledger["pb"]
    realized = period(pb.realized_month).astype(str)
    assert list(realized) == list(pd.period_range("2015-02","2025-12",freq="M").astype(str))
    for v in ledger.values():
        assert v.index.equals(pb.index) and period(v.realized_month).astype(str).equals(realized)
    weights = dated(R/"replayed_capital_weights.csv")
    core = dated(R/"core_scaling_and_hedge.csv")
    opening, direct, orders, child = reconstruct_orders(pb,weights,core)
    orders["realized_month"] = period(orders.execution_date).astype(str)
    output(AR+"04_SHARED_ORDER_RECONCILIATION.csv",orders)

    f = pd.read_parquet(R/"05_daily_portfolio_ledger.parquet")
    bridge = pd.read_parquet(R/"daily_trading_nav_bridge.parquet").set_index("value_date",verify_integrity=True)
    f["realized_month"] = period(f.value_date).astype(str)
    carry = period(f.value_date) > period(f.book_formation_date)+1
    denom = (1+f.book_formation_date.map(pb.ls_net)).where(carry,1.)
    assert denom.notna().all()
    f["stock_pnl"] = f.raw_stock_pnl/denom
    f["stock_carry"] = f.stock_pnl.where(carry,0.)
    close(f.groupby("value_date").stock_pnl.sum().reindex(bridge.index),bridge.stock_pnl)
    close(f.groupby("value_date").stock_carry.sum().reindex(bridge.index),bridge.carry_after_end)
    daily = f.groupby(["value_date","leg"])[["stock_pnl","stock_carry","source_return_missing","position_rows"]].sum()
    # Core is the sole holder of the modeled market future in the opening books.
    assert set(opening.loc[opening.security_id.eq("index_future"),"leg"]) == {"core"}
    daily["hedge_pnl"] = daily.index.get_level_values("value_date").map(bridge.hedge_pnl)
    daily["hedge_carry"] = daily.index.get_level_values("value_date").map(bridge.hedge_carry)
    daily.loc[daily.index.get_level_values("leg")!="core",["hedge_pnl","hedge_carry"]] = 0.
    close(daily.groupby("value_date").hedge_pnl.sum().reindex(bridge.index),bridge.hedge_pnl)
    daily["gross_pnl"] = daily.stock_pnl+daily.hedge_pnl
    daily["carry_pnl_in_gross"] = daily.stock_carry+daily.hedge_carry
    dates = daily.index.get_level_values("value_date")
    pnl = daily.groupby([dates.to_period("M").astype(str).rename("realized_month"),"leg"]).sum()
    assert len(pnl)==655
    output(AR+"10_LEG_DAILY_PNL.csv",daily.reset_index())
    d = direct.reindex(pd.MultiIndex.from_product([pb.index,LEGS],names=["formation_date","leg"]),fill_value=0).rename("direct_cost").reset_index()
    d["realized_month"] = d.formation_date.map(realized)
    d["status"] = "identified single-origin simulated parent, 10 bp on external modeled order"
    output(AR+"03_DIRECT_TRADING_COSTS.csv",d)
    pnl = pnl.join(d.set_index(["realized_month","leg"]).direct_cost)
    assert pnl.direct_cost.notna().all()
    pnl["trade_net_before_shared_costs"] = pnl.gross_pnl-pnl.direct_cost
    standalone = pd.read_csv(P03/"reconciliation.csv").query("level=='leg'").copy()
    standalone["realized_month"] = pd.to_datetime(standalone.date).map(realized)
    standalone = standalone.dropna(subset=["realized_month"]).set_index(["realized_month","leg"],verify_integrity=True)
    pnl = pnl.join(standalone.natural_net.rename("standalone_trade_net_control"))
    assert pnl.standalone_trade_net_control.notna().all()
    output(AR+"02_LEG_MONTHLY_PNL.csv",pnl.reset_index())
    equity = opening[opening.security_id.ne("index_future")].copy()
    usage = equity.assign(long_open=equity.capital_share.clip(lower=0),short_open=-equity.capital_share.clip(upper=0)).groupby(["formation_date","leg"])[["long_open","short_open"]].sum()
    usage["gross_equity_open"] = usage.long_open+usage.short_open
    usage["futures_open_abs"] = opening[opening.security_id.eq("index_future")].groupby(["formation_date","leg"]).capital_share.sum().abs().reindex(usage.index,fill_value=0.)
    usage["allocation_weight"] = weights.stack().reindex(usage.index)
    usage["gross_to_sleeve_budget"] = (usage.gross_equity_open+usage.futures_open_abs)/usage.allocation_weight.where(usage.allocation_weight.ne(0))
    usage = usage.reset_index()
    usage["realized_month"] = usage.formation_date.map(realized)
    usage["capital_usage"] = "modeled pre-net opening exposure; portfolio equity/collateral not allocated"
    output(AR+"06_CAPITAL_USAGE_BY_LEG.csv",usage)
    opening_net = opening.groupby(["formation_date","clock","security_id"]).capital_share.sum()
    net = opening_net.reset_index()
    stock = net[net.security_id.ne("index_future")].groupby("formation_date").capital_share
    exposures = pd.DataFrame({"long_notional":stock.agg(lambda s:s.clip(lower=0).sum()),
                              "short_notional":stock.agg(lambda s:-s.clip(upper=0).sum()),
                              "futures_notional":net[net.security_id.eq("index_future")].groupby("formation_date").capital_share.agg(lambda s:s.abs().sum())})
    o = orders.groupby("formation_date")[["direct_cost","shared_cost","modeled_order_cost","netting_benefit"]].sum()
    close(o.direct_cost,d.groupby("formation_date").direct_cost.sum())
    close(o.direct_cost+o.shared_cost,o.modeled_order_cost)
    close(orders.groupby("execution_date").modeled_order_cost.sum().reindex(bridge.index,fill_value=0),bridge.transaction_cost)
    gross = pnl.groupby("realized_month").gross_pnl.sum().reindex(realized).to_numpy()
    trade = gross-o.direct_cost-o.shared_cost
    close(trade,pb.ls_net)
    costs, reconciliations = [], []
    for cap, actual in ledger.items():
        cfg = json.loads((P03/f"p03_{cap}/p03_config.json").read_text(encoding="utf-8"))["capital_config"]
        rf = actual.rf
        L,S,F = [exposures[k] for k in ("long_notional","short_notional","futures_notional")]
        for k in exposures:
            close(exposures[k],actual[k])
        mL,mS,mF = (cfg["margin_"+x] for x in ("long","short","futures"))
        B = (L+mS*S+mF*F-1).clip(lower=0)
        violated = B.gt((1-mL)*L+1e-12)
        assert not violated.any() and not actual.margin_violation.any()
        C = 1-L-mS*S-mF*F+B
        margin = (L-B)+mS*S+mF*F
        close(margin,actual.margin_actual)
        close(mL*L+mS*S+mF*F,actual.margin_required)
        close(B,actual.borrowing)
        close(C,actual.free_cash)
        spread = cfg["financing_spread_bp"]/120000
        u = cfg["unborrowable_frac"]
        components = pd.DataFrame(dict(cash_interest=rf*C, proceeds_interest=rf*S*cfg["proceeds_earns_rf"],
            short_margin_interest=rf*mS*S*cfg["short_margin_earns_rf"], futures_margin_interest=rf*mF*F*cfg["futures_margin_earns_rf"],
            financing_cost=(rf+spread)*B, violation_spread_cost=spread*(-C).clip(lower=0),
            borrow_fee=S*(1-u)*sum(cfg["short_mix"][k]*cfg["borrow_tiers_bp"][k] for k in cfg["short_mix"])/120000,
            unborrowable_cost=cfg["unborrowable_penalty_bp"]*S*u/120000,
            futures_basis_roll_cost=cfg["futures_basis_roll_bp"]*F/120000))
        income = components.iloc[:,:4].sum(axis=1)
        expense = components.iloc[:,4:].sum(axis=1)
        for k in components:
            close(components[k],actual[k] if k in actual else np.zeros(len(actual)))
        total = trade+income-expense
        excess = total-rf
        nav = (1+total).cumprod()
        close(total,actual.total_net)
        close(excess,actual.excess_total)
        close(nav,actual.nav_total)
        c = components.assign(capital=cap,realized_month=realized, identified_core_modeled_basis_roll=-components.futures_basis_roll_cost,
                              unallocated_capital_net=income-expense+components.futures_basis_roll_cost)
        costs.append(c.reset_index())
        reconciliations.append(pd.DataFrame(dict(capital=cap,realized_month=realized,gross_pnl=gross,
                direct_cost=o.direct_cost, shared_modeled_cost=o.shared_cost, income=income, expense=expense,
                net_trading_rebuilt=trade, net_trading_frozen=actual.ls_net,
                total_rebuilt=total,total_frozen=actual.total_net,total_abs_error=(total-actual.total_net).abs(),
                rf=rf,excess_rebuilt=excess,excess_frozen=actual.excess_total,excess_abs_error=(excess-actual.excess_total).abs(),
                nav_rebuilt=nav,nav_frozen=actual.nav_total,nav_abs_error=(nav-actual.nav_total).abs())).reset_index())
    output(AR+"05_PORTFOLIO_COST_ATTRIBUTION.csv",pd.concat(costs))
    output(AR+"07_PB_REGT_RECONCILIATION.csv",pd.concat(reconciliations))
    residual = pd.concat(costs)[["formation_date","realized_month","capital","unallocated_capital_net"]]
    residual["shared_modeled_trade_cost"] = residual.formation_date.map(o.shared_cost)
    residual["netting_benefit_vs_gross_child_cost"] = residual.formation_date.map(o.netting_benefit)
    residual["unexplained_accounting_gap"] = pd.concat(reconciliations).eval("total_rebuilt-total_frozen").to_numpy()
    residual["unresolved_evidence"] = "broker executions/fill IDs, account cash and collateral by sleeve, external execution and actual borrow"
    output(AR+"08_UNALLOCATED_RESIDUAL_REGISTER.csv",residual)
    # Quantify prior characteristic-panel mismatch without reading any IPCA model or price data.
    mapping = pd.read_csv(R/"mapping_coverage.csv")
    mi = mapping[mapping.leg.eq("ipca")]
    coverage = mi.matched_abs.sum()/mi.abs_weight.sum()
    print("MONTHLY RECON",pd.concat(reconciliations).groupby("capital")[["total_abs_error","excess_abs_error","nav_abs_error"]].max())
    print("END NAV", pd.concat(reconciliations).groupby("capital").nav_rebuilt.last().to_dict())
    print("LEG MEANS",pnl.groupby("leg")[["gross_pnl","direct_cost","trade_net_before_shared_costs"]].mean()*12)
    print("ORDER",len(child),o.mean()*12, orders[["shared_parent","direct_parent"]].sum())
    print("IPCA mapping",coverage)
    return ledger

def readiness(ledger):
    factors = pd.read_csv(FRENCH/"ff6_monthly.csv").set_index("realized_month",verify_integrity=True)
    factors["AP_MVE"] = pd.read_csv(AP/"FROZEN_AP_TEST_SERIES.csv").set_index("realized_month",verify_integrity=True).AP10_B
    old = pd.read_csv(AP/"FORMAL_BETAS.csv")
    a = pd.read_csv(AP/"FORMAL_ALPHA.csv").query("capital=='PB' and benchmark=='AP10_B' and model=='FF6_plus_AP' and lag==4").iloc[0]
    b = old.query("capital=='PB' and benchmark=='AP10_B' and model=='FF6_plus_AP' and lag==4").set_index("factor").beta
    pb = ledger["pb"]
    x = factors.loc[period(pb.realized_month).astype(str),b.index].to_numpy()
    residual = pb.excess_total.to_numpy()-a.alpha_monthly-x@b.to_numpy()
    close(np.mean(residual),0)
    # Score for the archived intercept. This algebra does not fit a new outcome regression.
    X = np.column_stack((np.ones(len(x)),x))
    score = (X @ np.linalg.solve(X.T@X/len(X),np.eye(X.shape[1])[:,0]))*residual*12
    sd = {}
    for lag in (4,6,12,18):
        lrv = score@score
        for j in range(1,lag+1):
            lrv += 2*(1-j/(lag+1))*(score[j:]@score[:-j])
        sd[lag] = np.sqrt(lrv/len(score))
    close(sd[4]/np.sqrt(len(score)),a.nw_se_annual)
    results = []
    for lag,k in sd.items():
        for n in (36,60,72,96,120,131,144,180,240):
            se=k/np.sqrt(n)
            power = lambda effect: norm.cdf(effect/se-norm.ppf(.95))
            results.append(dict(hac_lag_planning=lag,months=n,annual_intercept_score_lrv_sqrt=k,
                 projected_annual_se=se,normal_95_half_width=norm.ppf(.975)*se,
                 power_true_1pct_over_zero=power(.01),power_true_2pct_over_zero=power(.02),
                 power_true_historical_over_zero=power(a.alpha_annual),
                 power_true_historical_over_1pct=power(a.alpha_annual-.01),
                 months_80pct_power_true_1pct_over_zero=int(np.ceil(((norm.ppf(.95)+norm.ppf(.8))*k/.01)**2)),
                 months_80pct_power_true_2pct_over_zero=int(np.ceil(((norm.ppf(.95)+norm.ppf(.8))*k/.02)**2)),
                 months_80pct_power_true_historical_over_1pct=int(np.ceil(((norm.ppf(.95)+norm.ppf(.8))*k/(a.alpha_annual-.01))**2)),
                 months_two_sided_95_halfwidth_1pct=int(np.ceil((norm.ppf(.975)*k/.01)**2))))
    output(BR+"08_POWER_AND_PRECISION.csv",pd.DataFrame(results))
    print("PLANNING",sd, "residual autocorr",[np.corrcoef(residual[j:],residual[:-j])[0,1] for j in (1,2,3,4,6,12,18)])

if __name__ == "__main__":
    s = sources()
    output(AR+"01_SOURCE_INVENTORY.csv",s)
    output("reports/05_SOURCE_HASH_MANIFEST.csv",s[["role","path","bytes","sha256","historical_hash_match"]])
    readiness(attribution())
