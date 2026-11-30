# -*- coding: utf-8 -*-
"""后续编排：大筛完成后串行跑 跨期稳健性→顶因子精确复核+复合→隔日成交。
重活串行防OOM。用法：py -3.14 -B results/market_outperformance_20261127/run_followups.py
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

if __name__ == "__main__":
    import factor_crossperiod
    print("\n========== 全因子跨期稳健性 ==========", flush=True)
    factor_crossperiod.main()
    import factor_exact_top
    print("\n========== 顶因子精确复核+复合 ==========", flush=True)
    factor_exact_top.main()
    import next_day
    from research_panel import build
    print("\n========== 隔日成交稳健性 ==========", flush=True)
    next_day.run(build())
    print("\n========== 后续全部完成 ==========", flush=True)