"""在演练之后、检验期运行之前，记下 E2 协议、全部脚本、输入数据与外部依赖的 sha256。"""
import json
import time

from e2_common import HERE, E1, CAPDIR, CAPC, FF5, COMP, sha256

FILES = ["PROTOCOL_E2.md", "PROTOCOL_E2.sha256", "e2_common.py", "build_labels3.py", "check_costs.py",
         "portfolio_e2.py", "fit_e2.py", "evaluate_e2.py", "run_e2.sh", "make_freeze_e2.py", "data/extra.parquet"]
EXT = [E1 / "FREEZE.json", E1 / "e1_common.py", E1 / "fit_linear_gbm.py", E1 / "data/features.parquet",
       E1 / "data/labels_dev.parquet", E1 / "data/labels_test.parquet", E1 / "out/val/selection_cpu.json",
       E1 / "out/test/preds_cpu.parquet", E1 / "out/test/ls_lgbm.csv", E1 / "out/test/ls_ridge.csv",
       CAPDIR / "costs.py", CAPDIR / "borrow.py", CAPDIR / "common_cap.py", CAPC / "attrs.pkl",
       FF5, COMP, HERE.parent / "ff6_alpha.py",
       HERE.parent.parent / "work_full/factors.py", HERE.parent.parent / "work_full/factor_eval.py"]
fz = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
      "file_sha256": {f: sha256(HERE / f) for f in FILES},
      "external_sha256": {str(p): sha256(p) for p in EXT}}
(HERE / "FREEZE_E2.json").write_text(json.dumps(fz, indent=1, ensure_ascii=False))
print(json.dumps(fz, indent=1, ensure_ascii=False))
