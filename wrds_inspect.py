"""WRDS 只读核对脚本：先确认真实库名/表名，再写下载脚本（不凭记忆猜表名）。

用法：
    py wrds_inspect.py <WRDS用户名>            # 列出所有可用库 + 关键词匹配
    py wrds_inspect.py <WRDS用户名> <库名>     # 列出该库下所有表
    py wrds_inspect.py <WRDS用户名> <库名> <表名>  # 查看表字段 + 前几行

密码从本地 pgpass.conf 自动读取（不在命令行/聊天出现）。
"""
from __future__ import annotations

import sys

import wrds

KEYWORDS = ["comp", "ibes", "trace", "crsp", "ff", "liq", "pastor", "patent",
            "total_q", "ratio", "boardex", "audit", "reprisk", "subsidi",
            "factset", "revere", "13f", "insider", "link", "block", "supply"]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    user = sys.argv[1]
    db = wrds.Connection(wrds_username=user)
    try:
        if len(sys.argv) == 2:
            libs = db.list_libraries()
            print(f"=== 可用库 ({len(libs)}) ===")
            print(", ".join(libs))
            print("\n=== 关键词匹配 ===")
            for kw in KEYWORDS:
                m = [l for l in libs if kw in l.lower()]
                if m:
                    print(f"{kw:10s} -> {m}")
        elif len(sys.argv) == 3:
            lib = sys.argv[2]
            tables = db.list_tables(library=lib)
            print(f"=== {lib} 的表 ({len(tables)}) ===")
            print(", ".join(tables))
        else:
            lib, tbl = sys.argv[2], sys.argv[3]
            print(f"=== {lib}.{tbl} 字段 ===")
            print(db.describe_table(library=lib, table=tbl))
            print("\n=== 前 5 行 ===")
            print(db.raw_sql(f'SELECT * FROM {lib}.{tbl} LIMIT 5'))
    finally:
        db.close()


if __name__ == "__main__":
    main()