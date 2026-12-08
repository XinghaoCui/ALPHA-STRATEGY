"""Bounded local P03 evidence inventory; path naming is discovery, dates classify."""
from pathlib import Path
import hashlib

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path.cwd()
SOURCE = ROOT.parent/"ALPHA-STRATEGY"
REPLAY = SOURCE/"results/portfolio_ipca_alpha/phase6_2_replay_20261208/run_002"
OUT = Path(__file__).resolve().parent/"phase3_readiness"
P = "results/fiveleg_improvement_20261201"
ROWS = []

def profile(path, role, field, note):
    if path.suffix == ".csv":
        data = pd.read_csv(path)
    else:
        schema = pq.ParquetFile(path)
        if field == "session_end":
            i = schema.schema_arrow.names.index(field)
            times = [schema.metadata.row_group(j).column(i).statistics for j in range(schema.num_row_groups)]
            d = [edge for stat in times for edge in (stat.min,stat.max)]
            data = None
        else:
            data = pd.read_parquet(path)
    if data is None:
        start,end,n,missing = min(d),max(d),schema.metadata.num_rows,None
    else:
        ts = pd.to_datetime(data[field],format="mixed",errors="coerce")
        start,end,n,missing = ts.min(),ts.max(),len(ts),int(ts.isna().sum())
    with path.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    ROWS.append(dict(role=role,path=path,date_field=field,first=str(start),last=str(end),rows=n,
                     missing_date_rows=missing,sha256=digest,
                     verified_post2025_actual_rows=0,classification=note))

for root in (ROOT,SOURCE):
    for capital in ("pb","regt"):
        profile(root/P/f"p03_{capital}/p03_ledger_monthly.csv",capital+" monthly account/cash/costs/margin/RF",
                "realized_month","frozen historical backtest")
profile(SOURCE/"results/ipca_portfolio_evaluation/frozen_mapping_20261208/p03_pb_verified_ledger.csv",
        "PB duplicate verified accounting","realized_month","historical derivative")
for name,role,key,note in [
    ("04_executed_positions.parquet","sleeve executions / position changes","execution_date","simulated fills"),
    ("executed_leg_opening_capital_weights.parquet","target position exposures","execution_date","simulated funded openings"),
    ("daily_trading_nav_bridge.parquet","daily trading P&L and capital NAV","value_date","simulated; capital_nav null on every day"),
    ("marked_positions_component_books.parquet","stock holdings, carry and marks","session_end","simulated; end stamps include marks, not account transactions"),
    ("combined_session_orders.parquet","parent trades/net transaction costs","execution_date","simulated"),
    ("monthly_replayed_capital.csv","capital financing/borrow/margin/cash","realized_month","historical modeled accounting"),
]:
    profile(REPLAY/name,role,key,note)
for root in (ROOT,SOURCE):
    discovered = [p.name for p in root.iterdir() if p.is_dir() and any(s in p.name.lower() for s in ("broker","live","prospect","trade_capture","statements"))]
    ROWS.append(dict(role="bounded root-level operational directory check",path=root,
        verified_post2025_actual_rows=0,classification="; ".join(discovered) or "no operational trade-capture directory identified"))
with (OUT/"01_POST2025_DATA_INVENTORY.csv").open("x",encoding="utf-8",newline="") as f:
    pd.DataFrame(ROWS).to_csv(f,index=False)
