"""汇编既有逐文件来源审计及本次交付依赖，保留原始字段名。"""
import argparse
import ast
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from inventory import PACKAGE, REPRO, ROOT, AP, BASE, CLOSED, sha

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("data_root",type=Path)
    args=parser.parse_args()
    data=args.data_root.resolve()
    dest=PACKAGE/"data_provenance"
    audit=PACKAGE/"code_audit"
    def csv(name,rows):
        pd.DataFrame(rows).to_csv(name,index=False,encoding="utf-8-sig")

    v2=json.loads((BASE/"phase_04_06b/run_001/DATA_SOURCE_MANIFEST_V2.json").read_text())
    v3=json.loads((BASE/"phase_04_07/run_001/DATA_SOURCE_MANIFEST_V3.json").read_text())
    keys={row["path"]:row for row in v2["key_audit"]}
    primary=["CRSP/crsp_clean_daily.parquet","CRSP/ff_factors_daily.parquet",
        "Compustat/clean/comp_funda.parquet","Compustat/link.parquet","Compustat/raw/crsp_secinfo.parquet",
        "Compustat/clean/comp_fundq.parquet","_legacy/CRSP/ff_factors_daily.parquet"]
    uses=["AP 月板与节点","AP RF 与日度 FF3","AP 年报特征","AP 有效证券链接","AP 形成资格",
          "季度资料历史清单","P03 RF 候选档期逐月对照"]
    rows=[]
    for name,use in zip(primary,uses):
        meta=pq.ParquetFile(data/name).metadata
        key=keys.get(name,{})
        start=end=""
        for dt in ("date","datadate","secinfostartdt","linkdt"):
            if dt not in meta.schema.names:
                continue
            j=meta.schema.names.index(dt)
            stat=[meta.row_group(i).column(j).statistics for i in range(meta.num_row_groups)]
            if all(q is not None and q.has_min_max for q in stat):
                start=min(q.min for q in stat)
                end=max(q.max for q in stat)
            break
        rows.append(dict(来源=str(data/name),文件=name,提供方="WRDS / CRSP 或 Compustat",
          范围开始=start,范围结束=end,行数=meta.num_rows,主键="/".join(key.get("key",[])),
          重复数=key.get("duplicate_excess","无匹配历史审计"),空键数=key.get("null_keys","无匹配历史审计"),
          SHA256=v2["files"].get(name,{}).get("sha256") or sha(data/name),
          哈希依据="历史 V2" if name in v2["files"] else "终版现场指纹",
          版本="v10 依赖" if not name.startswith("_legacy") else "历史归档",
          依赖=use,单位="见字段字典"))
    event="cache/aptree_alpha/phase_04_07/run_001/crsp_daily_raw/_delist.parquet"
    meta=pq.ParquetFile(event).metadata
    rows.append(dict(来源=str(ROOT/event),文件="_delist.parquet",提供方="WRDS / CRSP CIZ",
                     行数=meta.num_rows,主键="permno/delistingdt",SHA256=sha(ROOT/event),
                     哈希依据="历史 V3 及本次独立校验",版本="冻结退市事件摘录",
                     依赖="持有收益的终止证据",单位="delret 为小数收益"))
    for name in ("CRSP_Daily_Manual_v10.pdf","CRSP_Daily_Manual.tex"):
        rows.append(dict(来源=str(data/name),文件=name,提供方="项目数据手册",SHA256=sha(data/name),
                         哈希依据="终版现场指纹",版本="v10",依赖="公式与清洗口径审阅"))
    csv(dest/"01_RAW_SOURCE_INVENTORY.csv",rows)

    prior=pd.read_csv(CLOSED/"stage1_attribution/01_SOURCE_INVENTORY.csv")
    chinese=prior.rename(columns=dict(path="来源",sha256="SHA256",bytes="字节数",role="原档角色",
                        historical_hash_match="历史哈希匹配",keys="主键",rows="行数",
                        schema="字段",missing_cells="缺失数",missing_by_field="逐字段缺失",
                        duplicate_key_rows="重复键数",notes="原档注记"))
    chinese.to_csv(dest/"02_PROCESSED_DATA_INVENTORY.csv",index=False,encoding="utf-8-sig")
    csv(dest/"06_DATA_HASH_MANIFEST.csv",[
        *[dict(路径=r["来源"],SHA256=r["SHA256"],依据=r["哈希依据"]) for r in rows],
        *[dict(路径=r.path,SHA256=r.sha256,依据="历史归因来源") for r in prior.itertuples()],
        *[dict(路径=r.path,SHA256=r.sha256,依据="冻结输入或终版复算对照")
          for r in pd.read_csv(REPRO/"INPUT_DATA_MANIFEST.csv").itertuples()]])
    final=REPRO/"clean_delivery/statistics/FINAL_INPUT_AUDIT.csv"
    pd.read_csv(final).to_csv(dest/"07_SAMPLE_ALIGNMENT_AUDIT.csv",index=False,encoding="utf-8-sig")
    csv(dest/"08_MISSINGNESS_AND_KEY_AUDIT.csv",[
        *[dict(路径=r["来源"],行数=r.get("行数"),主键=r.get("主键"),重复键数=r.get("重复数"),
               缺失键数=r.get("空键数"),证据="历史 V2 全量键审计；终版复算覆盖所需输入") for r in rows],
        *[dict(路径=r.来源,行数=r.行数,主键=r.主键,重复键数=r.重复键数,
               缺失单元格=r.缺失数,证据="历史五腿归因确权及终版源文件哈希校验")
          for r in chinese.itertuples(index=False)]])
    source=pd.read_csv(REPRO/"SOURCE_CODE_MANIFEST.csv")
    collected=[]
    downstream={}
    by_name={Path(row.original_path).stem:row.original_path for row in source.itertuples()}
    for row in source.itertuples():
        path=PACKAGE/row.package_path
        tree=ast.parse(path.read_text(encoding="utf-8-sig"))
        modules=sorted({n.module.split(".")[0] for n in ast.walk(tree)
                        if isinstance(n,ast.ImportFrom) and n.module and n.module.split(".")[0] in by_name}
                       |{alias.name.split(".")[0] for n in ast.walk(tree) if isinstance(n,ast.Import)
                         for alias in n.names if alias.name.split(".")[0] in by_name})
        for name in modules:
            downstream.setdefault(by_name[name],[]).append(row.original_path)
        historical=row.role=="历史原件"
        need=row.original_path.split("/")[-1] not in {"inventory.py","provenance.py","print_paper.py","figures.py"}
        category=("验证" if path.stem in {"stage2","checks","reproduce","inventory","provenance"} else
                    "诊断及复用" if path.stem in {"pilot","daily_production_pilot","canonical_real_validation",
                                            "canonical_features","phase45","phase46b_keys","canonical_nodes"} else
                    "正式生产" if historical or path.stem=="rebuild" else "交付")
        collected.append(dict(路径=row.original_path,SHA256=row.sha256,
             分类=category,输入="模块输入与冻结配置；见数据血缘与公式映射",
             输出="函数计算结果或阶段产物；见数据血缘与公式映射",
             上游=" | ".join(by_name[name] for name in modules),历史代码=historical,
             正式入口调用=need,终版复现需要=need))
    for row in collected:
        row["下游"]=" | ".join(downstream.get(row["路径"],[]))
    for row in prior[prior.path.str.endswith(".py")].itertuples():
        if str(row.path) in {x["路径"] for x in collected}:
            continue
        collected.append(dict(路径=row.path,SHA256=row.sha256,分类="历史生产或验证血缘",
                              输入=row.role,输出="历史生产链或来源",历史代码=True,
                              正式入口调用=False,终版复现需要=False,
                              上游="见历史源档或脚本",下游="冻结账本或基准"))
    for path in [ROOT/"aptree.py",ROOT/AP/"historical_triplet.py",ROOT/"ipca_run.py",ROOT/"ipca_recent.py"]:
        collected.append(dict(路径=str(path),SHA256=sha(path),分类="旧实验或无关入口",
                             历史代码=True,正式入口调用=False,终版复现需要=False))
    csv(audit/"CODE_INVENTORY.csv",collected)

if __name__=="__main__":
    main()

