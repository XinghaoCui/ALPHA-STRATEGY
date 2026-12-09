"""E1 模型 (iii)：小型前馈网络（Gu-Kelly-Xiu 2020 的 NN3：32-16-8，ReLU + BatchNorm，
Adam，L1 权重惩罚，早停），10 个随机种子取平均。运行于 envs/alpha_class_gpu（RTX 5090）。

  --phase val     训练 1963-01..1989-11，早停与超参数选择用 1990–1999，写 out/val/selection_nn.json
  --phase pseudo  1990–1999 逐年扩展重训演练（固定 epoch 数）
  --phase test    2000–2025 逐年扩展重训（固定 epoch 数），读检验期标签前校验哈希
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from e1_common import (OUT, X_COLS, FEATS, load_features, load_labels_all, month_groups,
                       monthly_rank_ic, permutation_importance, partial_dependence,
                       perm_groups_feature, perm_groups_family, split_masks)

DEV = torch.device("cuda")
SEEDS = list(range(10))
GRID = [dict(lr=lr, l1=l1) for lr in (1e-3, 1e-2) for l1 in (1e-5, 1e-4, 1e-3)]
BATCH = 10000
MAX_EPOCHS = 100
PATIENCE = 5


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class NN3(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        layers, prev = [], d_in
        for h in (32, 16, 8):
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def l1(self):
        return sum(m.weight.abs().sum() for m in self.net if isinstance(m, nn.Linear))


def train_one(Xtr, ytr, cfg, seed, n_epochs, Xva=None, yva=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NN3(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    n = Xtr.shape[0]
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEV, generator=g)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = ((model(Xtr[idx]) - ytr[idx]) ** 2).mean() + cfg["l1"] * model.l1()
            loss.backward()
            opt.step()
        if Xva is not None:
            model.eval()
            with torch.no_grad():
                v = float(((model(Xva) - yva) ** 2).mean())
            if v < best - 1e-7:
                best, best_ep, bad = v, ep, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if Xva is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best


def ens_predict(models, X: np.ndarray) -> np.ndarray:
    xt = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=DEV)
    with torch.no_grad():
        out = torch.stack([m(xt) for m in models]).mean(0)
    return out.cpu().numpy()


def load(phase):
    X = load_features()[["t", "permno"] + X_COLS]
    lab = load_labels_all(phase)[["t", "permno", "y"]]
    return X.merge(lab, on=["t", "permno"], how="left").sort_values(["t", "permno"]).reset_index(drop=True)


def interpret(year, predict, D, rows_imp, rows_pd):
    D = D[D["y"].notna()].reset_index(drop=True)
    g = month_groups(D["t"].values)
    Xd = D[X_COLS]
    y = D["y"].to_numpy()
    base, imp_f = permutation_importance(predict, Xd, y, g, perm_groups_feature(), seed=year)
    _, imp_fam = permutation_importance(predict, Xd, y, g, perm_groups_family(), seed=year + 7)
    for k, v in imp_f.items():
        rows_imp.append(dict(model="nn", year=year, kind="feature", group=k, drop_ic=v, base_ic=base))
    for k, v in imp_fam.items():
        rows_imp.append(dict(model="nn", year=year, kind="family", group=k, drop_ic=v, base_ic=base))
    grid, pdv = partial_dependence(predict, Xd, FEATS, seed=year)
    for f, vals in pdv.items():
        for gx, v in zip(grid, vals):
            rows_pd.append(dict(model="nn", year=year, feature=f, x=float(gx), pd=v))


def T(a):
    return torch.as_tensor(np.ascontiguousarray(a, dtype=np.float32), device=DEV)


def run_val(df):
    out = OUT / "val"
    out.mkdir(parents=True, exist_ok=True)
    tr, va = split_masks(df["t"], "val")
    trn = df[tr & df["y"].notna()]
    vad = df[va].reset_index(drop=True)
    vay = vad[vad["y"].notna()]
    Xtr, ytr = T(trn[X_COLS].to_numpy()), T(trn["y"].to_numpy())
    Xva, yva = T(vay[X_COLS].to_numpy()), T(vay["y"].to_numpy())
    g = month_groups(vad["t"].values)
    res, best = [], None
    for cfg in GRID:
        t0 = time.time()
        models, eps, vls = [], [], []
        for s in SEEDS:
            m, be, bl = train_one(Xtr, ytr, cfg, s, MAX_EPOCHS, Xva, yva)
            models.append(m); eps.append(be); vls.append(bl)
        p = ens_predict(models, vad[X_COLS].to_numpy())
        ic = float(np.nanmean(monthly_rank_ic(p, vad["y"].to_numpy(), g)))
        single = [float(np.nanmean(monthly_rank_ic(ens_predict([m], vad[X_COLS].to_numpy()),
                                                   vad["y"].to_numpy(), g))) for m in models]
        r = dict(**cfg, best_epochs=eps, val_mse=vls, ens_val_rank_ic=ic, seed_val_rank_ic=single)
        res.append(r)
        log("nn", cfg, "epochs", eps, "ens ic", round(ic, 5), f"{time.time() - t0:.0f}s")
        if best is None or ic > best[0]:
            best = (ic, cfg, eps, models, p)
    ic, cfg, eps, models, p = best
    choice = dict(nn_params=cfg, nn_epochs=int(np.median(eps)), nn_val_ic=ic, seeds=SEEDS)
    (out / "selection_nn.json").write_text(json.dumps(dict(grid=res, choice=choice), indent=1))
    log("choice", choice)
    preds = vad[["t", "permno"]].copy()
    preds["nn"] = p
    preds.to_parquet(out / "preds_nn.parquet", index=False)
    rows_imp, rows_pd = [], []
    interpret(1990, lambda S: ens_predict(models, S[X_COLS].to_numpy()), vad, rows_imp, rows_pd)
    pd.DataFrame(rows_imp).to_csv(out / "importance_nn.csv", index=False)
    pd.DataFrame(rows_pd).to_csv(out / "pd_nn.csv", index=False)


def run_rolling(df, phase):
    out = OUT / phase
    out.mkdir(parents=True, exist_ok=True)
    ch = json.loads((OUT / "val" / "selection_nn.json").read_text())["choice"]
    years = range(2000, 2026) if phase == "test" else range(1990, 2000)
    preds, rows_imp, rows_pd = [], [], []
    for Y in years:
        t0 = time.time()
        tr, pr = split_masks(df["t"], phase, Y)
        trn = df[tr & df["y"].notna()]
        prd = df[pr].reset_index(drop=True)
        Xtr, ytr = T(trn[X_COLS].to_numpy()), T(trn["y"].to_numpy())
        models = [train_one(Xtr, ytr, ch["nn_params"], s, ch["nn_epochs"])[0] for s in ch["seeds"]]
        p = prd[["t", "permno"]].copy()
        p["nn"] = ens_predict(models, prd[X_COLS].to_numpy())
        preds.append(p)
        interpret(Y, lambda S: ens_predict(models, S[X_COLS].to_numpy()), prd, rows_imp, rows_pd)
        del Xtr, ytr
        torch.cuda.empty_cache()
        log(phase, Y, "train rows", len(trn), f"{time.time() - t0:.0f}s")
    pd.concat(preds).to_parquet(out / "preds_nn.parquet", index=False)
    pd.DataFrame(rows_imp).to_csv(out / "importance_nn.csv", index=False)
    pd.DataFrame(rows_pd).to_csv(out / "pd_nn.csv", index=False)
    (out / "DONE_nn").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["val", "pseudo", "test"])
    a = ap.parse_args()
    assert torch.cuda.is_available()
    df = load(a.phase)
    if a.phase == "val":
        run_val(df)
    else:
        run_rolling(df, a.phase)


if __name__ == "__main__":
    main()
