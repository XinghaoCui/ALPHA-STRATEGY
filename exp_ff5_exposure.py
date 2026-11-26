"""FF5 暴露升级（新数据 ff_fivefactors 含 rmw/cma 盈利/投资因子）。

验证我们的 alpha 是否经得起 FF5（mktrf/smb/hml/rmw/cma）控制——比 FF4 更严格。
复用 exp_ff_exposure.build_all_ls（若 exp_factor_ls.csv 已存则直接读，避免重算）。
用法：py exp_ff5_exposure.py
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd
from exp_ff_exposure import build_all_ls, regress, ff_monthly, R, ROOT

FF5 = ["mktrf", "smb", "hml", "rmw", "cma"]
FF5_PATH = ROOT / "DAta.updated" / "Compustat" / "raw" / "ff_fivefactors.parquet"


def main():
    ls_csv = R / "exp_factor_ls.csv"
    if ls_csv.exists():
        print("读已存 exp_factor_ls.csv ...", flush=True)
        ls_dict = {c: pd.read_csv(ls_csv, index_col=0, parse_dates=True)[c] for c in pd.read_csv(ls_csv, index_col=0).columns}
    else:
        print("重建因子 LS ...", flush=True)
        ls_dict = build_all_ls()
        pd.DataFrame(ls_dict).to_csv(ls_csv)
    ffm = ff_monthly(path=FF5_PATH, cols=FF5)
    rows = [r for nm, ls in ls_dict.items() if (r := regress(nm, ls, ffm, FF5))]
    tbl = pd.DataFrame(rows)
    tbl.to_csv(R / "exp_ff5_exposure.csv", index=False)
    print(tbl[["因子", "月数", "年化alpha", "alpha_t", "R2", "beta_mktrf", "beta_smb", "beta_hml", "beta_rmw", "beta_cma"]].round(3).to_string(index=False))
    print("已存 exp_ff5_exposure.csv")


if __name__ == "__main__":
    main()