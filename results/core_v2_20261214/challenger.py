"""Core V2 研究入口。只读原登记和已审计月账，不训练、不写入生产配置。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from results.core_ablation_20261214 import design, metrics

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "core_ablation_20261214" / "out"
CARD = json.loads((HERE / "core_v2.json").read_text(encoding="utf8"))


def _manifest():
    path = OUT / "manifest.json"
    design.require(design.digest(path) == CARD["source_manifest_sha256"], "研究清单已变更")
    return json.loads(path.read_text(encoding="utf8"))


def _table(name, **kwargs):
    path = OUT / name
    design.require(design.digest(path) == _manifest()["outputs"][name], f"{name} 已变更")
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def specs():
    """按生产、挑战者顺序返回原研究的两行参数；不读任何评价期收益。"""
    path = OUT / "lock.json"
    design.require(design.digest(path) == _manifest()["lock_sha256"], "训练锁已变更")
    lock = json.loads(path.read_text(encoding="utf8"))
    ids = [CARD["production_spec"], CARD["challenger_spec"]]
    design.require(lock["through"] == CARD["selection_through"] == "2009-12"
                   and CARD["selection_channel"] == "signal"
                   and ids == [lock["choices"]["primary"], lock["choices"]["signal"]]
                   and ids == [design.BASE, "ih_12_15"]
                   and CARD["status"] == "formal_challenger" and CARD["auto_promote"] is False,
                   "Core V2 登记与原锁定规则不一致")
    reg = _table("registry.csv").set_index("spec")
    design.require(reg.index.is_unique, "规格编号重复")
    return reg.loc[ids].reset_index()


def historical_pair():
    """返回按实现月配齐的两条固定预算 V10 净收益，以及同月现金和市场收益。"""
    ids = specs().spec.tolist()
    design.require(CARD["primary_comparison"] == dict(mode="fixed", portfolio="V10", period="full"),
                   "主对照口径已变更")
    shared = ["formation_date", "rf", "mkt", "core_weight", "weight_ibes",
              "weight_wq40Q", "weight_neissQ", "weight_ipca"]
    x = _table("monthly.csv", usecols=["mode", "spec", "month", "v10", *shared])
    x = x.loc[x["mode"].eq("fixed") & x.spec.isin(ids)]
    r = x.pivot(index="month", columns="spec", values="v10").loc[:, ids]
    common = x[["month", *shared]].drop_duplicates().set_index("month")
    design.require(common.index.is_unique, "两版形成日、基准收益或预算不一致")
    design.require(r.index.equals(design.TEST) and np.isfinite(r.values).all()
                   and [r.index[0], r.index[-1]] == CARD["development_months"], "配对月份不完整")
    return r.join(common[["rf", "mkt"]]).rename_axis(columns=None)


def main():
    pair = historical_pair()
    names = pair.columns[:2]
    r, rf = pair[names].to_numpy().T, pair.rf.to_numpy()
    # 仅复核这一对的差值及逐项区间；家族校正保留原 132 项比较结果。
    delta = metrics._pairs("fixed", names, "V10", r, rf, metrics._counts(len(pair))).iloc[0]
    pairs = _table("pairs.csv").set_index(["mode", "spec", "portfolio", "period"])
    design.require(pairs.index.is_unique, "配对表键重复")
    saved = pairs.loc[("fixed", names[1], "V10", "full")]
    cols = ["ds", "ds_lo", "ds_hi", "dc", "dc_lo", "dc_hi"]
    np.testing.assert_allclose(delta[cols].to_numpy(float), saved[cols].to_numpy(float),
                               rtol=0, atol=1e-12, equal_nan=False)
    print(f"固定预算 V10，开发历史 {pair.index[0]} 至 {pair.index[-1]}，{len(pair)} 个实现月")
    for label, spec, s, c, d in zip(["生产", "Core V2（正式挑战者）"], names,
                                    metrics._sharpe(r - rf), metrics._cagr(r), metrics._mdd(r)):
        print(f"{label} {spec}：超额夏普 {s:.4f}，净年化 {c:.3%}，最大回撤 {d:.3%}")
    print(f"超额夏普差 {delta.ds:+.4f}，配对 95% 区间 [{delta.ds_lo:+.4f}, {delta.ds_hi:+.4f}]")
    print(f"净年化差 {delta.dc*100:+.3f} 个百分点，配对 95% 区间 "
          f"[{delta.dc_lo*100:+.3f}, {delta.dc_hi*100:+.3f}] 个百分点")


if __name__ == "__main__":
    main()
