from pathlib import Path
import json
import os
import runpy
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
R = ROOT / "results"
STATE = HERE / "final_reports.json"
STEPS = ["make_ipca_improve_report", "make_ic_daily_report", "make_report",
         "make_dashboard", "verify_rerun_consistency", "make_morning_report",
         "make_pdf", "make_ppt", "make_stage_ppt"]


def records():
    return [json.loads(line) for line in (HERE / "jobs.jsonl").read_text("utf-8").splitlines() if line]


def check_k():
    import pandas as pd
    for tag in ["20100101", "20150101"]:
        k = pd.read_csv(R / f"ipca_full_grid_{tag}.csv", index_col=0)
        if set(k.index.astype(int)) != set(range(1, 19)):
            raise ValueError(f"Invalid full K grid for {tag}")
        ret = pd.read_csv(R / f"ipca_full_returns_{tag}.csv", nrows=0)
        to = pd.read_csv(R / f"ipca_full_turnover_{tag}.csv", nrows=0)
        if set(ret) != set(to):
            raise ValueError(f"IPCA return and turnover series differ: {tag}")
    for name in ["IPCA_K1", "IPCA_K4", "IPCA_K10", "OLS期望+IPCA协方差"]:
        if name not in pd.read_csv(R / "ipca_full_returns_20100101.csv", nrows=0):
            raise ValueError(f"Missing IPCA robustness input: {name}")


def check_aliases():
    from hashlib import sha256
    for src, dst in [("output/univ3000/factor_summary.csv", "results/t0_factor_summary.csv"),
                     ("output/univ3000/factor_raw_momentum.png", "results/t0_raw_momentum.png"),
                     ("output/ipca/factor_stats.csv", "results/ipca_factor_stats.csv"),
                     ("output/ipca/factor_cumulative.png", "results/ipca_factor_cumulative.png")]:
        if sha256((ROOT/src).read_bytes()).digest() != sha256((ROOT/dst).read_bytes()).digest():
            raise ValueError(f"Source and report alias differ: {src}, {dst}")


def render(name):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    cutoff = min(row["time"] for row in records())
    used = set()
    def watch(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(args[0]))
        mode, flags = args[1:3]
        if path.suffix.lower() not in {".csv", ".png"} or (isinstance(mode, str) and any(c in mode for c in "wax+")):
            return
        if isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            return
        path = path.resolve()
        if not path.is_relative_to(R) or path.is_relative_to(HERE) or not path.is_file():
            return
        if path.stat().st_mtime < cutoff:
            # The two full IPCA jobs finished before the outer driver was launched.
            ok = path.name.startswith("ipca_full_") and any(tag in path.name for tag in ("20100101","20150101"))
            if not (ok and path.stat().st_mtime >= (HERE / "ipca_full.log").stat().st_ctime - 2):
                raise ValueError(f"Stale report input: {path.name}")
        used.add(path.relative_to(ROOT).as_posix())
    sys.addaudithook(watch)
    sys.argv = [name + ".py"]
    try:
        runpy.run_path(str(ROOT / (name + ".py")), run_name="__main__")
    finally:
        (HERE / ("inputs_" + name + ".json")).write_text(json.dumps(sorted(used), ensure_ascii=False, indent=2), "utf-8")


def publish():
    os.chdir(ROOT)
    while True:
        seen = {row["task"]:row["status"] for row in records()}
        if seen.get("PIPELINE") == "complete":
            break
        if (seen.get("exp_rebalance_freq") == "ok" and
                any(seen.get(j)=="failed" for j in STEPS)):
            break
        time.sleep(30)
    outputs = []
    def save(status, detail=""):
        STATE.write_text(json.dumps(dict(status=status, detail=detail, done=outputs, time=time.time()),
                                    ensure_ascii=False, indent=2), "utf-8")
    try:
        save("running", "checking upstream files")
        check_k()
        check_aliases()
        for name in STEPS:
            save("running", name)
            with (HERE / ("final_" + name + ".log")).open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()), "render", name],
                               env={**os.environ, "PYTHONIOENCODING":"utf-8"}, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            outputs.append(name)
        save("complete")
    except Exception as exc:
        save("failed", str(exc))
        raise


if __name__ == "__main__":
    if sys.argv[1:] == ["check-k"]:
        check_k()
    elif len(sys.argv) == 3 and sys.argv[1] == "render":
        render(sys.argv[2])
    else:
        publish()
