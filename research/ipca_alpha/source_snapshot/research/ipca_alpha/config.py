from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(r"E:\Alpha lab data\Data\Data")
OUTPUT = ROOT / "results/independent_ipca_alpha/phase1"
PATHS = {
 "crsp": DATA_ROOT / "CRSP/crsp_clean_daily.parquet",
 "ff": DATA_ROOT / "CRSP/ff_factors_daily.parquet",
 "annual": DATA_ROOT / "Compustat/clean/comp_funda.parquet",
 "quarterly": DATA_ROOT / "Compustat/clean/comp_fundq.parquet",
 "link": DATA_ROOT / "Compustat/link.parquet",
}
PRIMARY_K = 5
SECONDARY_K = 6
SENSITIVITY_K = (4, 8)
