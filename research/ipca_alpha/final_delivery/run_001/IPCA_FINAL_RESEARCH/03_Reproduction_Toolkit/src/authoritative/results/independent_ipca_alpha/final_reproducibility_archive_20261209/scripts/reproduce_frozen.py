"""Explicit future-run adapter. Historical dependency paths stay pinned."""
import argparse
import importlib
import os
from pathlib import Path
import sys

ARCHIVE = Path(__file__).resolve().parents[1]
ROOT = ARCHIVE.parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("phase3_5", "phase7_2_3", "phase7_4_6"))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--execute-historical-models", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.plan:
        print({"phase3_5": "Phase 3 (24 starts), 4.1 (4000), 4.2 (12000), 5 (18000 new accepted draws)",
               "phase7_2_3": "Phase 7.2 K5/K6 refits and Phase 7.3 reproduction including 50-draw pilot",
               "phase7_4_6": "Phase 7.4 formal 6000 draws, followed by attribution, stability and final checks"}[args.group])
        return
    if not args.execute_historical_models or args.output is None:
        parser.error("Explicit future execution and an archive-contained output path are required")
    out = args.output.resolve()
    assert out.parent == ARCHIVE / "reruns" and sys.dont_write_bytecode
    assert Path.cwd().resolve() == ROOT and Path(sys.prefix).resolve() == ROOT / ".venv_ipca"
    out.parent.mkdir(exist_ok=True)
    out.mkdir()
    cache = out / "cache"
    cache.mkdir()
    for name in ("MPLCONFIGDIR", "NUMBA_CACHE_DIR", "JOBLIB_TEMP_FOLDER", "TEMP", "TMP"):
        p = cache / name.lower()
        p.mkdir()
        os.environ[name] = str(p)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if args.group == "phase3_5":
            sys.path.insert(0, str(ROOT / "research/ipca_alpha"))
            runner = importlib.import_module("run_independent_replication")
            runner.RESULTS = out
            stage = out / "phase3_replication_archive"
            sys.argv = [runner.__file__, "--output", str(stage)]
            runner.main()
            for name in ("diagnose_independent_replication", "report_independent_replication"):
                mod = importlib.import_module(name)
                mod.RESULTS = out
                mod.main(stage)
            for runner_name, report_name, name, workers in (
                ("run_phase41_kps", "report_phase41_kps", "phase4_1_kps_archive", 12),
                ("run_phase42_block", "report_phase42_block", "phase4_2_block_archive", 12),
                ("run_phase5_robustness", "report_phase5_robustness", "phase5_archive", 16),
            ):
                runner = importlib.import_module(runner_name)
                runner.BASE = out
                runner.main(out / name, workers)
                report = importlib.import_module(report_name)
                report.BASE = out
                report.main(out / name)
        elif args.group == "phase7_2_3":
            for phase in ("7_2", "7_3"):
                name = f"portfolio_alpha_phase{phase}"
                sys.path.insert(0, str(ROOT / "research" / name))
                runner = importlib.import_module("run")
                run_root = out / name
                runner.RUNS = run_root
                runner.main()
                finalize = importlib.import_module("finalize")
                finalize.RUNS = run_root
                finalize.main(run_root / "run_001")
                for generic in ("run", "finalize"):
                    del sys.modules[generic]
                sys.path.pop(0)
        else:
            sys.path.insert(0, str(ROOT / "research/ipca_alpha/phase7_4_to_7_6"))
            common = importlib.import_module("common")
            common.OUT = out
            common.initialize()
            run = out / "run_001"
            for name in ("bootstrap", "attribution", "stability", "validate", "finalize"):
                importlib.import_module(name).main(run)

if __name__ == "__main__":
    main()
