"""Produce target instructions and a monthly comparison at the frozen V10 budget."""
from run_data01 import *
from fiveleg_variant_utils import decile_target
from portfolio_multifactor import zscore_frame
from research_ibes_small_replacement_h8 import fixed_allocations

LAYER = STRATEGY / "results/window_layer_20261204"
OPT = ROOT / ".local/research/ALPHA-OPT-03/evidence_first"
QUARTERS = {"Modified_WQ40Q", "NEISSQ"}
LEGS = {"Core": "core", "IBES6": "ibes", "Modified_WQ40Q": "wq40Q",
        "NEISSQ": "neissQ", "K9": "ipca"}


def read_layer(name, selector, value):
    v = pd.read_csv(LAYER / f"window_layer_{name}.csv", parse_dates=["formation_date"],
                    float_precision="round_trip")
    return v[v[selector].eq(value)].set_index("formation_date")


def core(days, ids, out):
    archive = archived("core")
    forms = pd.read_csv(OPT / "CORE_INNER_36_RECONSTRUCTION.csv", parse_dates=["formation_date"],
                        float_precision="round_trip").set_index("formation_date")
    weights = forms[["reconstructed_m", "reconstructed_i", "reconstructed_h"]].dropna()
    price, close, high, open_, cap = map(array, ("prc", "adjclose", "adjhigh", "adjopen", "mvel1"))
    scores, targets = {}, {}
    for date, w in weights.iterrows():
        i = days.get_indexer([date])[0]
        if i < 252 or date > archive.date.max():
            continue
        eligible = pd.Series(cap[i], index=ids).where((abs(price[i]) >= 5) & np.isfinite(close[i]))
        eligible = eligible.rank(method="first", ascending=False).le(3000)
        ind = np.flatnonzero(eligible)
        with np.errstate(divide="ignore", invalid="ignore"):
            mom = close[i-21, ind] / close[i-252, ind] - 1
            op = open_[i-125:i-20, ind].astype(float)
            intraday = close[i-125:i-20, ind].astype(float) / np.where(op > 0, op, np.nan) - 1
            intra = np.nansum(intraday, axis=0)
            intra[np.isfinite(intraday).sum(0) < 60] = np.nan
            high52 = close[i, ind] / np.nanmax(high[i-251:i+1, ind], axis=0)
            high52[~np.isfinite(high52)] = np.nan
        mask = pd.DataFrame(True, index=[date], columns=ids[ind])
        components = [zscore_frame(pd.DataFrame([v], index=mask.index, columns=mask.columns),
                                   mask).iloc[0] for v in (mom, intra, high52)]
        score = components[0]*w.iloc[0] + components[1].fillna(0)*w.iloc[1] + components[2].fillna(0)*w.iloc[2]
        scores[date] = score.dropna()
        targets[date] = decile_target(score, eligible, ids)
    new = frame(targets, "weight")
    diff = compare(archive, new[new.date.isin(archive.date)], ["weight"])
    diff.to_parquet(out / "Core_TARGETS.parquet", index=False)
    frame(scores, "score").to_parquet(out / "Core_SCORES.parquet", index=False)
    new.to_parquet(out / "Core_REBUILT_TARGETS.parquet", index=False)
    info = dict(full_reconstruction_months=new.date.nunique(), archive_months=archive.date.nunique(),
                changed_target_rows=int(diff.weight_changed.sum()), first=str(new.date.min().date()),
                archive_absent="window_layer_core_signal_panel.parquet")
    (out / "CORE_TESTS.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    assert not diff.weight_changed.any(), info


def assemble(days, ids, out):
    w = read_layer("outer_weights", "spec_id", "inner36_outer36_reest6")
    h8 = fixed_allocations(w.loc[:, ["core", "small", "wq40Q", "neissQ", "ipca"]])["replace_small_ibes6"]
    dates = h8.loc["2015-01":"2025-10"].index
    np.testing.assert_array_equal((dates.to_period("M")+1).astype(str), pd.period_range("2015-02", "2025-11", freq="M").astype(str))
    historic_budget = pd.read_csv(GA / "old_w5.csv", index_col=0, parse_dates=True,
                                  float_precision="round_trip")
    np.testing.assert_allclose(h8.loc[dates, ["core", "ibes", "wq40Q", "neissQ", "ipca"]],
                               historic_budget.loc[dates], rtol=0, atol=1e-12)
    risk_history = read_layer("core_risk", "inner_window", 36)
    risk_history.loc[:dates[-1]].to_csv(out / "CORE_FROZEN_RISK.csv")
    risk = risk_history.loc[dates]
    hedge = -h8.loc[dates, "core"] * risk.leverage * risk.beta
    with np.load(BASE / "d02/keys.npz", allow_pickle=False) as keys:
        np.testing.assert_allclose(hedge, keys["hedge"], atol=1e-12, rtol=0)
    h8.loc[dates].assign(core_leverage=risk.leverage, core_beta=risk.beta,
                         v0_core_hedge=hedge, v10_core_hedge=.9*hedge,
                         v10_market=.1).to_csv(out / "V10_FROZEN_BUDGET.csv")

    price, split, delist = map(array, ("prc", "cfacshr", "delret"))
    rows, instructions = [], []
    first_date = dates[0]
    for leg, budget in LEGS.items():
        target = pd.read_parquet(out / f"{leg}_TARGETS.parquet")
        if leg == "K9":
            old = target[["date", "permno", "weight_old"]].dropna()
            new = pd.read_parquet(out / "K9_REBUILT_TARGETS.parquet").rename(columns={"weight": "weight_new"})
            target = old.merge(new, how="outer", on=["date", "permno"], validate="1:1")
            target["weight_changed"] = (target.weight_old.fillna(0)-target.weight_new.fillna(0)).abs().gt(1e-12)
        score = pd.read_parquet(out / f"{leg}_SCORES.parquet")
        is_quarter = leg in QUARTERS
        groups = dict(tuple(target.groupby("date")))
        score_diff = (score.loc[score.score_changed].groupby("date").permno.agg(["size", "min"])
                      if "score_changed" in score else None)
        for t in dates:
            formation = t
            if is_quarter:
                formation = max(d for d in groups if d <= t)
            original = groups[formation].copy()
            old, new = original.weight_old.fillna(0), original.weight_new.fillna(0)
            delta = (old - new).abs()
            action = "target"
            if is_quarter and formation != t:
                action = "warm_start_shares" if t == first_date else "carry_no_order"
            scale = .9 * h8.loc[t, budget] * (risk.loc[t, "leverage"] if leg == "Core" else 1.)
            scaled_l1 = np.nan
            if action != "carry_no_order":
                old_instr, new_instr = old, new
                if action == "warm_start_shares":
                    earlier, later = days.get_indexer([formation, t])
                    pos = ids.get_indexer(original.permno)
                    active = ~np.isfinite(delist[earlier:later+1, pos]).any(axis=0)
                    last = split[later, pos].copy()
                    mark_at_start = abs(price[earlier, pos]).astype(float)
                    for j in np.flatnonzero(active & ~(last > 0)):
                        valid = np.flatnonzero((split[earlier:later+1, pos[j]] > 0)
                                               & (abs(price[earlier:later+1, pos[j]]) > 0))
                        if len(valid):
                            last[j] = split[earlier+valid[-1], pos[j]]
                    use = active & (old.ne(0) | new.ne(0)).to_numpy()
                    assert np.all((last[use] > 0) & (mark_at_start[use] > 0))
                    def initial_shares(weight):
                        values = np.zeros(len(pos))
                        values[use] = (weight.to_numpy()[use] / mark_at_start[use]
                                       * split[earlier, pos[use]] / last[use])
                        return pd.Series(values, index=weight.index)

                    old_instr, new_instr = initial_shares(old), initial_shares(new)
                scaled_l1 = float((new_instr - old_instr).abs().sum() * scale)
                instructions.append(pd.DataFrame(dict(date=t, formation=formation, leg=leg,
                    action=action, permno=original.permno, old=old_instr*scale, new=new_instr*scale)))
            reason = {"Core":"same specification", "IBES6":"forecast snapshot/valid link",
                      "Modified_WQ40Q":"daily eligible ranks", "NEISSQ":"252-session lag",
                      "K9":"annual availability and common equity -> fixed-spec refit"}[leg]
            rows.append(dict(realization_month=str(t.to_period("M")+1), leg=leg,
                             decision_date=t, signal_date=formation, action=action,
                             score_changed=(None if score_diff is None else
                                            int(score_diff.loc[formation, "size"]) if formation in score_diff.index else 0),
                             first_score_permno=(int(score_diff.loc[formation, "min"])
                                                 if score_diff is not None and formation in score_diff.index else None),
                             first_target_permno=(int(original.loc[delta.gt(1e-12), "permno"].min())
                                                  if delta.gt(1e-12).any() else None),
                             old_names=int(old.ne(0).sum()), new_names=int(new.ne(0).sum()),
                             entered=int((old.eq(0)&new.ne(0)).sum()),
                             exited=int((new.eq(0)&old.ne(0)).sum()), flips=int((old*new<0).sum()),
                             changed_weights=int(delta.gt(1e-12).sum()), signal_target_l1=float(delta.sum()),
                             v10_instruction_l1=scaled_l1, earliest_dependency=reason))
    monthly = pd.DataFrame(rows).sort_values(["realization_month", "leg"])
    assert len(monthly) == 650
    monthly.to_csv(out.parent / "DATA01_SIGNAL_DIFF.csv", index=False, encoding="utf-8-sig")
    instructions = pd.concat(instructions, ignore_index=True)
    baseline = np.load(BASE / "d02/params.npy", mmap_mode="r", allow_pickle=False)
    with np.load(BASE / "d02/keys.npz", allow_pickle=False) as keys:
        securities = pd.Index(keys["sec"])
    lanes = instructions.assign(lane=np.where(instructions.leg.isin(QUARTERS), 2, 1))
    net = lanes.groupby(["date", "lane", "action", "permno"], as_index=False)[["old", "new"]].sum()
    for date, group in net.groupby("date"):
        j = dates.get_loc(date)
        for lane in [1, 2]:
            stock = group[group.lane.eq(lane)].set_index("permno").old
            assert not stock.loc[~stock.index.isin(securities)].ne(0).any()
            np.testing.assert_allclose(stock.reindex(securities, fill_value=0), .9*baseline[j, :, lane],
                                       atol=1e-12, rtol=0, err_msg=f"{date} lane {lane}")
    instructions.to_parquet(out / "V10_TARGET_INSTRUCTIONS.parquet", index=False)
    net.to_parquet(out / "V10_NET_TARGET_INSTRUCTIONS.parquet", index=False)
    print(monthly.groupby("leg")[["entered", "exited", "flips", "changed_weights"]].sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("section", choices=["core", "assemble"])
    args = parser.parse_args()
    out = args.out.resolve()
    out.relative_to(HERE)
    with np.load(CACHE / "keys.npz", allow_pickle=False) as keys:
        days, ids = pd.DatetimeIndex(keys["days"]), pd.Index(keys["ids"])
    globals()[args.section](days, ids, out)
