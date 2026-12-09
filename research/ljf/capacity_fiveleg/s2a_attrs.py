"""预先计算 2009-12 至 2025-12 每个月末交易日（CRSP 日历）的逐股属性，缓存到 /tmp/ljf/fiveleg_cache/attrs.pkl。"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import s2_capacity as s2
s2.CACHE.mkdir(parents=True, exist_ok=True)
A = s2.build_attrs()
pd.to_pickle(A, s2.CACHE / "attrs.pkl")
print(len(A), min(A), max(A))
