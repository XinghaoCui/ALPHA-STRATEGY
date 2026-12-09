import os
from pathlib import Path

ROOT=Path(os.environ["IPCA_EVIDENCE_ROOT"]).resolve()
DATA_ROOT=Path(os.environ["IPCA_DATA_ROOT"]).resolve()
PATHS={"crsp":DATA_ROOT/"CRSP/crsp_clean_daily.parquet",
       "ff":DATA_ROOT/"CRSP/ff_factors_daily.parquet",
       "annual":DATA_ROOT/"Compustat/clean/comp_funda.parquet",
       "quarterly":DATA_ROOT/"Compustat/clean/comp_fundq.parquet",
       "link":DATA_ROOT/"Compustat/link.parquet"}
