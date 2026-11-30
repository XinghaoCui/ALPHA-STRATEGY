# -*- coding: utf-8 -*-
"""编排器：一次构建共享面板，串行跑路径 B/C（共享内存面板，防 OOM）。
路径 A 已独立跑完；路径 D 用已有 CSV 轻量另跑。重活串行，轻量可并行。
用法：py -3.14 -B results/market_outperformance_20261127/run_paths.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from research_panel import build
import path_b
import path_c

if __name__ == "__main__":
    panel = build()
    print("\n========== 路径 B：负面信号单边低配 ==========", flush=True)
    path_b.run(panel)
    print("\n========== 路径 C：IndRetBig 领先效应复现 ==========", flush=True)
    path_c.run(panel)
    print("\n========== B/C 完成 ==========", flush=True)