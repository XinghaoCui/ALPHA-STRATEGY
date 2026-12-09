"""验证期结束、演练通过后运行：把选定超参数与全部脚本/数据/选择文件的 sha256 写入 FREEZE.json。
检验期一旦启动（out/test/STARTED 存在）就拒绝重新冻结。"""
import json
import time
from pathlib import Path

from e1_common import HERE, OUT, sha256

FILES = ["PROTOCOL.md", "PROTOCOL.sha256", "PROTOCOL_AMENDMENTS.md", "build_features.py", "e1_common.py",
         "fit_linear_gbm.py", "fit_nn.py", "evaluate.py", "crosscheck.py", "run_test.sh",
         "out/val/selection_cpu.json", "out/val/selection_nn.json",
         "data/features.parquet", "data/labels_dev.parquet", "data/labels_test.parquet"]
# 外部依赖：只记录，不校验（不归本实验管，但便于事后核对）
EXTERNAL = ["/path/to/quant_lab/class/analysis/ff6_alpha.py",
            "/path/to/quant_lab/class/work_full/factor_eval.py",
            "/path/to/quant_lab/class/work_full/factors.py",
            "/path/to/quant_lab/class/work_full/characteristics.py",
            "/path/to/quant_lab/class/work_full/data_loader.py",
            "/path/to/quant_lab/class/work_legacy/results/new_baseline_components.csv",
            "/path/to/quant_lab/class/work_full/Data/Compustat/raw/ff_fivefactors.parquet",
            "/path/to/quant_lab/envs/alpha_class/uv.lock",
            "/path/to/quant_lab/envs/alpha_class_gpu/uv.lock"]
if (OUT / "test" / "STARTED").exists():
    raise SystemExit("检验期已启动，不得重新冻结")
cpu = json.loads((OUT / "val/selection_cpu.json").read_text())["choice"]
nn = json.loads((OUT / "val/selection_nn.json").read_text())["choice"]
rec = dict(frozen_at=time.strftime("%Y-%m-%d %H:%M:%S %Z"), choice=dict(cpu=cpu, nn=nn),
           file_sha256={f: sha256(HERE / f) for f in FILES},
           external_sha256_record_only={f: sha256(Path(f)) for f in EXTERNAL})
(HERE / "FREEZE.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
print(json.dumps(rec, indent=1, ensure_ascii=False))
