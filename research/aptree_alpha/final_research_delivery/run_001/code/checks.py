"""从独立夹具运行核心单元测试和异常输入测试。"""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from reproduce import ARCHIVE, same
from rebuild import verify

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    args=p.parse_args()
    import stage2 as stage
    from baseline import MONTHS, blocks, regression
    from canonical_features import check as features
    from canonical_hierarchy import eligible, score, check as hierarchy
    from canonical_production_fit import check as prune
    from daily_production_pilot import holding_returns, node_values, paths
    from pilot import membership

    def require(condition):
        if not condition:
            raise AssertionError("断言失败")

    results=[]
    def case(kind, id_, module, fixture, expected, operation, tolerance="1e-12",
             exception=None, affects="是"):
        try:
            operation()
        except Exception as error:
            passed=exception is not None and isinstance(error,exception)
            actual=type(error).__name__ if passed else repr(error)
        else:
            passed=exception is None
            actual="符合解析值或独立参考" if passed else "未拒绝异常输入"
        results.append(dict(kind=kind,测试编号=id_,目标模块=module,相关代码路径=str(module),
            测试输入=fixture,理论预期=expected,实际结果=actual,数值容差=tolerance,
            状态="PASS" if passed else "FAIL",失败原因="" if passed else actual,
            是否影响最终Alpha=affects,是否已修复="不适用" if passed else "否"))

    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        tmp=Path(tmp)
        sessions=pd.DatetimeIndex(["2020-01-02","2020-01-03"])
        trades=pd.DataFrame(dict(permno=[1,1,2],date=sessions[[0,1,0]],
             tot_ret=[.1,-.2,.1],ret=[.1,-.2,.1],delret=[np.nan,np.nan,-.3],
             delret_imputed=[False,False,False]))
        trades.loc[2,"tot_ret"]=(1+.1)*(1-.3)-1
        trades.loc[2,"date"]=sessions[0]
        pq.write_table(pa.Table.from_pandas(trades),tmp/"daily.parquet")
        events=pd.DataFrame(dict(permno=[2],delistingdt=[sessions[1]],delret=[-.3]))
        def holding():
            result,_=holding_returns(pq.ParquetFile(tmp/"daily.parquet"),
                        pd.Index([1,2]),sessions,[0],events,sessions[-1])
            same(result,[(1+.1)*(1-.2)-1,(1+.1)*(1-.3)-1])
        case("UNIT","U01","daily_production_pilot.py","两日正常复利与单日终止","复合且退市仅计一次",holding)
        case("UNIT","U02","canonical_features.py","十特征的合成量价/财务夹具","原校验通过",features)
        case("UNIT","U03","daily_production_pilot.py","100 与 300 市值，后者收益缺失",
             "缺失权重 0.75，B 0.1，C(-30%) -0.2",
             lambda:same(np.array(node_values(np.array([True,True]),np.array([100.,300.]),
                              np.array([.1,np.nan])))[[0,2,4]],[.75,.1,-.2]))
        case("UNIT","U04","pilot.py","重复特征、中位数并列与 NaN","左子树保留两个并列值",
             lambda:np.testing.assert_array_equal(membership(np.array([[0.],[1.],[2.],[2.],[9.],[10.],[np.nan]]),((0,False),(0,True))),[False,False,True,True,False,False,False]))
        case("UNIT","U05","canonical_hierarchy.py","2 个节点，含一次 RF 调整及深度缩放",
             "按冻结权重计算因子，中心化构造 SDF",
             lambda:same(np.array(score(dict(paths=[[],[[0,True]]],weights=[1.,2.],means=[.01,.02]),
                        np.array([[.02,(.03-.01)/np.sqrt(2)]])))[:,0],
                        [.02+.04/np.sqrt(2),1-(.02-.01)-2*(.02/np.sqrt(2)-.02)]))
        case("UNIT","U06","canonical_production_fit.py","90×14 合成数据",
             "生产优化器对照坐标下降，KKT < 1e-10",prune,"权重 1e-8")
        case("UNIT","U07","canonical_hierarchy.py","两合成子空间；错位负对照",
             "覆盖筛选、全局拼接、SDF、KKT 通过",hierarchy)
        case("UNIT","U08","stage2.py","合成相关因子和非循环区块",
             "OLS/HAC 与空假设重心使用独立 Statsmodels 核查",stage.validate_synthetic)
        case("UNIT","U09","baseline.py","131 月、6/12/18 月等概率区块",
             "同种子可重放且无越界",lambda:require(all(
               np.array_equal(blocks(131,k),blocks(131,k)) and blocks(131,k).max()<131
               and blocks(131,k).shape==(2000,131) for k in (6,12,18))))
        case("UNIT","U10","daily_production_pilot.py","三特征至四阶条件路径",
             "1,507 路径含根节点",lambda:require(len(paths())==1507 and paths()[0]==()))
        for id_,months in [("N01",[*MONTHS[:-1],MONTHS[-2]]),("N02",MONTHS[:-1])]:
            file=tmp/f"{id_}.csv"
            pd.DataFrame({"realized_month":list(map(str,months))}).to_csv(file,index=False)
            case("NEGATIVE",id_,"stage2.py","重复或丢失月份","拒绝",
                 lambda:stage.monthly(file),"精确",ValueError)
        case("NEGATIVE","N03","baseline.py","两列完全相同的设计矩阵","拒绝秩亏设计",
             lambda:regression(np.arange(20.),np.ones((20,2))),"精确",ValueError)
        case("NEGATIVE","N04","rebuild.py","内容变动或错误摘要","拒绝 SHA-256 漂移",
             lambda:verify(tmp/"N01.csv","0"*64),"精确",ValueError)
        case("NEGATIVE","N05","canonical_hierarchy.py","候选矩阵维度不一致","拒绝",
             lambda:eligible(np.ones((2,2)),np.ones((1,2)),np.zeros((2,2))),"精确",ValueError)
        case("NEGATIVE","N06","canonical_hierarchy.py","冻结节点长度与测试矩阵不一致","拒绝",
             lambda:score(dict(paths=[[]],weights=[1.],means=[0.]),np.zeros((1,2))),"精确",ValueError)
        case("NEGATIVE","N07","baseline.py","区块长度超出样本","拒绝",
             lambda:blocks(3,4),"精确",ValueError)
    table=pd.DataFrame(results)
    for name,group in table.groupby("kind"):
        group.drop(columns="kind").to_csv(args.output/f"{name}_TEST_RESULTS.csv",index=False,encoding="utf-8-sig")
    if table.状态.ne("PASS").any():
        raise SystemExit(table.loc[table.状态.ne("PASS")].to_string(index=False))

if __name__=="__main__":
    main()


